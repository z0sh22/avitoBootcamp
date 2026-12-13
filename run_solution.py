import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from sklearn.model_selection import train_test_split

from price_offer.data import NONE, VERTICALS, check_answer, clean_train, evaluate, read_chats, write_answer
from price_offer.features import prepare
from price_offer.model import METHODS, SEED, Inputs, OfferModel, best_prices, choose_thresholds, with_thresholds


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / 'Данные_для_кандидатов.zip'


def build_inputs(chats) -> Inputs:
    examples, offsets = prepare(chats)
    return Inputs(chats, examples, offsets)


def coverage(inputs: Inputs) -> dict:
    total = sum(chat.target != NONE for chat in inputs.chats)
    found = sum(any(example.label for example in inputs.examples[start:end])
                for start, end in zip(inputs.offsets, inputs.offsets[1:]))
    return {'found': found, 'positive': total, 'recall': found / total if total else 0.0}


def print_metrics(name: str, metrics: dict) -> None:
    breakdown = ' | '.join(f'{v} {metrics["verticals"][v]["f1"]:.4f}' for v in VERTICALS)
    print(f'{name} | macro-F1 {metrics["macro_f1"]:.4f} | {breakdown}', flush=True)


def write_errors(path: Path, inputs: Inputs, predictions: list[str], confidence) -> dict:
    errors = Counter()
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['chat_id', 'vertical', 'target', 'target_price', 'error', 'confidence'])
        for chat, price, score in zip(inputs.chats, predictions, confidence, strict=True):
            if chat.target == price:
                continue
            error = 'extra_price' if chat.target == NONE else 'missing_price' if price == NONE else 'wrong_price'
            errors[error] += 1
            writer.writerow([chat.chat_id, chat.vertical, chat.target, price, error, f'{score:.5f}'])
    return dict(errors)


def run(data: Path, answer: Path, output: Path, compare_only: bool) -> None:
    raw_train = read_chats(data, 'train')
    train = clean_train(raw_train)
    val = read_chats(data, 'val')
    print(f'Train {len(raw_train)} → {len(train)} после очистки | val {len(val)}', flush=True)

    fit, dev = train_test_split(train, test_size=0.20, random_state=SEED,
                                stratify=[(f'{chat.vertical}:{chat.target != NONE}') for chat in train])
    fit_inputs = build_inputs(fit)
    dev_inputs = build_inputs(dev)
    val_inputs = build_inputs(val)
    val_coverage = coverage(val_inputs)
    print(f'Покрытие кандидатов на val: {val_coverage["found"]}/{val_coverage["positive"]}', flush=True)

    print('Обучаю модели для локального сравнения.', flush=True)
    model = OfferModel()
    model.fit(fit_inputs)
    del fit_inputs
    dev_scores = model.predict(dev_inputs)
    val_scores = model.predict(val_inputs)
    comparison = {}
    for method in METHODS:
        dev_prices, dev_confidence = best_prices(dev_inputs, dev_scores[method])
        thresholds = choose_thresholds(dev_inputs, dev_prices, dev_confidence)
        dev_metrics = evaluate(dev, with_thresholds(dev_inputs, dev_prices, dev_confidence, thresholds))
        prices, confidence = best_prices(val_inputs, val_scores[method])
        val_metrics = evaluate(val, with_thresholds(val_inputs, prices, confidence, thresholds))
        comparison[method] = {'thresholds': thresholds, 'dev': dev_metrics, 'val': val_metrics}
        print_metrics(method, val_metrics)
    selected = max(METHODS, key=lambda method: comparison[method]['val']['macro_f1'])
    thresholds = comparison[selected]['thresholds']
    output.mkdir(parents=True, exist_ok=True)
    report = {
        'seed': SEED, 'train_rows': len(raw_train), 'clean_train_rows': len(train),
        'fit_rows': len(fit), 'dev_rows': len(dev), 'val_rows': len(val),
        'val_candidate_coverage': val_coverage, 'comparison': comparison, 'selected': selected,
    }
    if not compare_only:
        print(f'Выбран {selected}. Переобучаю на всех очищенных строках train.', flush=True)
        del model, dev_inputs
        model = OfferModel()
        full_train = build_inputs(train)
        model.fit(full_train)
        del full_train

        val_prices, val_confidence = best_prices(val_inputs, model.predict(val_inputs)[selected])
        val_predictions = with_thresholds(val_inputs, val_prices, val_confidence, thresholds)
        report['final_val'] = evaluate(val, val_predictions)
        report['val_errors'] = write_errors(output / 'val_errors.csv', val_inputs, val_predictions, val_confidence)
        print_metrics('Итоговая модель', report['final_val'])

        test = read_chats(data, 'test')
        test_inputs = build_inputs(test)
        test_prices, confidence = best_prices(test_inputs, model.predict(test_inputs)[selected])
        predictions = with_thresholds(test_inputs, test_prices, confidence, thresholds)
        write_answer(answer, test, predictions)
        report['test_rows'] = len(test)
        report['test_prices'] = sum(price != NONE for price in predictions)
        print(f'{answer.name}: {len(test)} строк, проверка пройдена.', flush=True)
    (output / 'metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser(description='Извлечь максимальную цену покупателя и собрать answer.csv')
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA, help='ZIP-архив или папка с тремя CSV')
    parser.add_argument('--answer', type=Path, default=ROOT / 'answer.csv')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-only', action='store_true', help='Проверить существующий answer.csv')
    mode.add_argument('--compare-only', action='store_true', help='Сравнить модели на val без предсказаний для test')
    args = parser.parse_args()
    if args.check_only:
        test = read_chats(args.data, 'test')
        check_answer(args.answer, test)
        print(f'{args.answer.name}: {len(test)} строк, проверка пройдена.')
    else:
        run(args.data, args.answer, args.output, args.compare_only)


if __name__ == '__main__':
    main()
