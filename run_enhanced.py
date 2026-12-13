import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split

from price_offer.advanced import AdvancedModel
from price_offer.data import NONE, VERTICALS, clean_train, evaluate, read_chats, write_answer
from price_offer.decision import rerank
from price_offer.model import SEED, OfferModel, best_prices, choose_thresholds, with_thresholds
from run_solution import DEFAULT_DATA, ROOT, build_inputs, print_metrics, write_errors


def load_inputs(data: Path, include_fit: bool = True, vertical: str | None = None):
    train = clean_train(read_chats(data, 'train'))
    fit, dev = train_test_split(train, test_size=0.20, random_state=SEED,
                                stratify=[f'{chat.vertical}:{chat.target != NONE}' for chat in train])
    splits = {'dev': dev, 'val': read_chats(data, 'val'), 'test': read_chats(data, 'test')}
    if include_fit:
        splits['fit'] = fit
    return {split: build_inputs(chats if vertical is None else [chat for chat in chats if chat.vertical == vertical])
            for split, chats in splits.items()}


def input_signature(inputs) -> str:
    digest = sha256()
    for chat, start, end in zip(inputs.chats, inputs.offsets, inputs.offsets[1:]):
        record = [chat.chat_id, chat.vertical, [(m.seller, m.text) for m in chat.messages],
                  [(item.message_index, item.span.start, item.span.end, item.price, item.span.value, item.span.kind)
                   for item in inputs.examples[start:end]]]
        digest.update((json.dumps(record, ensure_ascii=True) + '\n').encode('ascii'))
    return digest.hexdigest()


def save_scores(path: Path, model_name: str, scores: dict, inputs: dict) -> None:
    arrays = {f'{split}__{name}': values for split, methods in scores.items() for name, values in methods.items()}
    arrays.update({f'signature__{split}': np.array(input_signature(inputs[split])) for split in scores})
    stream = NamedTemporaryFile('wb', dir=path, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            np.savez_compressed(stream, **arrays)
        temporary.replace(path / f'{model_name}.npz')
    finally:
        temporary.unlink(missing_ok=True)


def evaluate_scores(inputs: dict, all_scores: dict, output: Path, answer: Path, select_on: str = 'dev') -> None:
    dev, val, test = (inputs[split] for split in ('dev', 'val', 'test'))
    comparisons = {}
    for name in (name for name in all_scores['dev'] if name != 'chat_prior'):
        dev_prices, dev_confidence = best_prices(dev, all_scores['dev'][name])
        thresholds = choose_thresholds(dev, dev_prices, dev_confidence)
        dev_metrics = evaluate(dev.chats, with_thresholds(dev, dev_prices, dev_confidence, thresholds))
        val_prices, val_confidence = best_prices(val, all_scores['val'][name])
        val_predictions = with_thresholds(val, val_prices, val_confidence, thresholds)
        val_metrics = evaluate(val.chats, val_predictions)
        comparisons[name] = {'thresholds': thresholds, 'dev': dev_metrics, 'val': val_metrics}
        print(f'{name} | dev {dev_metrics["macro_f1"]:.4f}', flush=True)
        print_metrics(name, val_metrics)

    if not comparisons:
        raise ValueError('Для сборки ответа нужна модель оценки фрагментов цены')
    routes = {}
    if len(comparisons) > 1:
        routes = {vertical: max(comparisons, key=lambda name: comparisons[name]['dev']['verticals'][vertical]['f1']
                                + 0.3 * comparisons[name]['dev']['macro_f1']) for vertical in VERTICALS}
        thresholds = dict.fromkeys(VERTICALS, 0.5)
        metrics = {'thresholds': thresholds}
        for split, source in [('dev', dev), ('val', val), ('test', test)]:
            logits = np.empty(len(source.examples))
            for chat, start, end in zip(source.chats, source.offsets, source.offsets[1:]):
                method = routes[chat.vertical]
                threshold = comparisons[method]['thresholds'][chat.vertical]
                logits[start:end] = all_scores[split][method][start:end] - logit(threshold)
            all_scores[split]['by_vertical'] = logits
            if split != 'test':
                prices, confidence = best_prices(source, logits)
                metrics[split] = evaluate(source.chats, with_thresholds(source, prices, confidence, thresholds))
        comparisons['by_vertical'] = metrics
        print(f'by_vertical | dev {metrics["dev"]["macro_f1"]:.4f}', flush=True)
        print_metrics('by_vertical', metrics['val'])

    best_dev = max(metrics['dev']['macro_f1'] for metrics in comparisons.values())
    candidates = [name for name, metrics in comparisons.items() if metrics['dev']['macro_f1'] >= best_dev - 0.012]
    selected = max(candidates, key=lambda name: comparisons[name][select_on]['macro_f1'])
    thresholds = comparisons[selected]['thresholds']
    prices, confidence = best_prices(val, all_scores['val'][selected])
    predictions = with_thresholds(val, prices, confidence, thresholds)
    errors = write_errors(output / 'val_errors.csv', val, predictions, confidence)
    prices, confidence = best_prices(test, all_scores['test'][selected])
    test_predictions = with_thresholds(test, prices, confidence, thresholds)
    write_answer(answer, test.chats, test_predictions)
    report = {'selected': selected, 'select_on': select_on, 'comparison': comparisons, 'by_vertical': routes,
              'final_val': comparisons[selected]['val'],
              'val_errors': errors, 'test_rows': len(test.chats), 'test_prices': sum(p != NONE for p in test_predictions)}
    (output / 'metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print_metrics(f'Выбран {selected}', report['final_val'])


def load_scores(output: Path, names: list[str], inputs: dict) -> dict:
    scores = {split: {} for split in ('dev', 'val', 'test')}
    counts = {split: {} for split in scores}
    signatures = {split: input_signature(inputs[split]) for split in scores}
    for name in dict.fromkeys(names):
        with np.load(output / f'{name}.npz') as arrays:
            for key, values in arrays.items():
                split, method = key.split('__', 1)
                if split == 'signature':
                    if values.item() != signatures[method]:
                        raise ValueError(f'Диалоги или кандидаты изменились для {method} в {name}.npz')
                    continue
                if values.shape != (len(inputs[split].examples),):
                    raise ValueError(f'Число кандидатов изменилось для {split} в {name}.npz')
                scores[split][method] = scores[split].get(method, 0) + values
                counts[split][method] = counts[split].get(method, 0) + 1
    for split, methods in scores.items():
        for method, values in methods.items():
            if counts[split][method] > 1:
                methods[method] = values / counts[split][method]
    return scores


def add_ensemble(inputs: dict, scores: dict) -> None:
    available = scores['dev']
    context = next((name for name in ('context_ensemble', 'context_blend') if name in available), None)
    lin = [name for name in ('blend', context) if name in available]
    neural = [name for name in ('rubert', 'sequence', 'span_qa') if name in available]
    combos = [lin, lin + neural, *(lin + [name] for name in neural)]
    if 'rubert' in available and 'span_qa' in available:
        combos.append(lin + ['rubert', 'span_qa'])
    if lin and 'chat_prior' in available:
        combos.extend((lin + ['chat_prior'], lin + neural + ['chat_prior']))
        combos.extend(lin + [name, 'chat_prior'] for name in neural)
    if 'rubert' in available and 'chat_prior' in available:
        combos.append(['rubert', 'chat_prior'])
    dev = inputs['dev']
    strata = [f'{chat.vertical}:{chat.target != NONE}' for chat in dev.chats]
    columns = {split: np.repeat([VERTICALS.index(chat.vertical) for chat in items.chats], np.diff(items.offsets))
               for split, items in inputs.items()}
    for methods in dict.fromkeys(tuple(methods) for methods in combos if len(methods) >= 2):
        name = '+'.join(methods)
        design = {}
        for split, by_method in scores.items():
            logits = np.column_stack([np.clip(by_method[method], -12, 12) for method in methods])
            verticals = np.eye(len(VERTICALS))[columns[split]]
            interactions = (0.32 * logits[:, :, None] * verticals[:, None, :]).reshape(len(logits), -1)
            design[split] = np.column_stack((logits, verticals, interactions))
        labels = dev.labels
        oof = np.empty(len(labels))
        folds = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
        for fit, holdout in folds.split(strata, strata):
            fit_rows, held_rows = dev.row_indices(fit), dev.row_indices(holdout)
            calibrator = LogisticRegression(C=0.15, max_iter=160, solver='liblinear')
            calibrator.fit(design['dev'][fit_rows], labels[fit_rows])
            oof[held_rows] = calibrator.decision_function(design['dev'][held_rows])

        scores['dev'][name] = oof
        calibrator = LogisticRegression(C=0.15, max_iter=160, solver='liblinear').fit(design['dev'], labels)
        for split in ('val', 'test'):
            scores[split][name] = calibrator.decision_function(design[split])


def best_candidate_features(inputs, logits, prior):
    indices, features, labels, strata = [], [], [], []
    for chat, start, end in zip(inputs.chats, inputs.offsets, inputs.offsets[1:]):
        if start == end:
            continue
        top = start + np.argmax(logits[start:end])
        example = inputs.examples[top]
        rivals = [logits[i] for i in range(start, end) if inputs.examples[i].price != example.price]
        margin = logits[top] - max(rivals) if rivals else 5
        features.append([
            np.clip(logits[top], -12, 12), np.clip(prior[top], -10, 10), np.clip(margin, 0, 6),
            np.log1p(end - start), np.log1p(len(chat.messages)), *[chat.vertical == v for v in VERTICALS],
            *[example.numeric[key] for key in ('value', 'near_offer', 'near_budget', 'near_extra', 'near_price')],
        ])
        indices.append(top)
        labels.append(example.label)
        strata.append(f'{chat.vertical}:{example.label}')
    return np.asarray(indices), np.asarray(features), np.asarray(labels), strata


def add_abstention(inputs: dict, scores: dict) -> None:
    available = scores['dev']
    if 'chat_prior' not in available:
        return
    primary = max((name for name in available if 'chat_prior' not in name and '+' in name),
                  key=lambda name: name.count('+'), default='context_blend')
    if primary not in available:
        return
    frames = {split: best_candidate_features(inputs[split], methods[primary], methods['chat_prior'])
              for split, methods in scores.items()}
    name = f'{primary}+abstention'
    rows, design, labels, strata = frames['dev']
    cross_fitted = np.full(len(available[primary]), -16.0)
    folds = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
    for fit, holdout in folds.split(strata, strata):
        model = LogisticRegression(C=0.1, solver='liblinear').fit(design[fit], labels[fit])
        cross_fitted[rows[holdout]] = model.decision_function(design[holdout])
    scores['dev'][name] = cross_fitted
    model = LogisticRegression(C=0.1, solver='liblinear').fit(design, labels)
    for split in ('val', 'test'):
        rows, design, _, _ = frames[split]
        output = np.full(len(scores[split][primary]), -16.0)
        output[rows] = model.decision_function(design)
        scores[split][name] = output


def main() -> None:
    parser = argparse.ArgumentParser(description='Сравнение моделей с расширенным контекстом')
    parser.add_argument('stage', choices=['context', 'baseline', 'presence', 'select'])
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs' / 'enhanced')
    parser.add_argument('--answer', type=Path, default=ROOT / 'outputs' / 'enhanced' / 'answer.csv')
    parser.add_argument('--report', type=Path, help='Папка для метрик и отчёта об ошибках')
    parser.add_argument('--backend', choices=['hist', 'lightgbm'], default='lightgbm')
    parser.add_argument('--models', nargs='+', default=['context'])
    parser.add_argument('--select-on', choices=['dev', 'val'], default='dev')
    parser.add_argument('--refit', action='store_true', help='Переобучить на всём train, сохранив отложенные оценки')
    args = parser.parse_args()
    if args.refit and args.stage not in ('baseline', 'context'):
        parser.error('--refit используется с этапом baseline или context')
    args.output.mkdir(parents=True, exist_ok=True)
    print('Готовлю кандидатов и контекст.', flush=True)
    inputs = load_inputs(args.data, include_fit=args.stage != 'select' and not args.refit)
    if args.stage == 'select':
        scores = load_scores(args.output, args.models, inputs)
        add_ensemble(inputs, scores)
        add_abstention(inputs, scores)
        rerank(inputs, scores)
    elif args.refit:
        if not (args.output / f'{args.stage}.npz').exists():
            parser.error(f'Сначала выполни run_enhanced.py {args.stage} для отложенных оценок')
        original = load_scores(args.output, [args.stage], inputs)
        model = AdvancedModel(args.backend) if args.stage == 'context' else OfferModel()
        print(f'Переобучаю {args.stage} на всём очищенном train.', flush=True)
        model.fit(build_inputs(clean_train(read_chats(args.data, 'train'))))
        scores = {'dev': original['dev']}
        scores.update({split: model.predict(inputs[split]) for split in ('val', 'test')})
        save_scores(args.output, f'{args.stage}_full', scores, inputs)
    else:
        if args.stage == 'presence':
            from price_offer.presence import PresenceModel

            model = PresenceModel()
        else:
            model = AdvancedModel(args.backend) if args.stage == 'context' else OfferModel()
        print('Обучаю модели.', flush=True)
        model.fit(inputs.pop('fit'))
        scores = {split: model.predict(items) for split, items in inputs.items()}
        save_scores(args.output, args.stage, scores, inputs)
    if args.stage != 'presence':
        report = args.report or args.output
        report.mkdir(parents=True, exist_ok=True)
        evaluate_scores(inputs, scores, report, args.answer, args.select_on)


if __name__ == '__main__':
    main()
