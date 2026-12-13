import argparse
import json
from pathlib import Path

import numpy as np

from price_offer.data import NONE, VERTICALS, evaluate, read_chats, write_answer
from price_offer.model import best_prices, choose_thresholds, nearby_thresholds, with_thresholds
from price_offer.offer_confidence import EXPERTS as CONFIDENCE_EXPERTS, calibrate_service_offers
from price_offer.review import ReviewDecision, apply_decisions, create_review, load_review_decisions, report_reviews, store_review
from price_offer.review_calibration import EXPERTS as REVIEW_EXPERTS, calibrate_review, review_folds
from price_offer.semantics import adjust_predictions, clearly_excluded, only_attributed_quote, only_quote_or_rejection
from price_offer.weighted import run_weight_search
from run_enhanced import DEFAULT_DATA, ROOT, add_ensemble, load_inputs, load_scores, print_metrics


BASE = 'blend+context_ensemble+rubert'
SPAN = 'blend+context_ensemble+span_qa'


def reference_predictions(inputs: dict, scores: dict) -> dict:
    return calibrated_predictions(inputs, scores, BASE)


def calibrated_predictions(inputs: dict, scores: dict, name: str, direction: int = 0) -> dict:
    prices, confidence = best_prices(inputs['dev'], scores['dev'][name])
    thresholds = choose_thresholds(inputs['dev'], prices, confidence)
    if direction:
        thresholds = nearby_thresholds(inputs['dev'], prices, confidence, thresholds, direction)
    predictions = {}
    for split in ('val', 'test'):
        prices, confidence = best_prices(inputs[split], scores[split][name])
        predictions[split] = with_thresholds(inputs[split], prices, confidence, thresholds)
    return predictions


def prepare_routes(inputs: dict, scores: dict, output: Path, tag: str = '', specialist: dict | None = None,
                   weighted: Path | None = None) -> None:
    add_ensemble(inputs, scores)
    approved = (BASE, SPAN, 'blend+context_ensemble+rubert+span_qa',
                'blend+context_ensemble+sequence+chat_prior')
    predictions = {name: calibrated_predictions(inputs, scores, name) for name in approved if name in scores['dev']}
    if specialist is not None:
        name = f'{SPAN}+service_rank'
        for split, methods in scores.items():
            data = inputs[split]
            service_rows = np.repeat([chat.vertical == 'Services' for chat in data.chats], np.diff(data.offsets))
            combined = methods[SPAN].copy()
            combined[service_rows] = 0.82 * combined[service_rows] + 0.18 * np.clip(specialist[split]['service_rank'], -12, 12)
            methods[name] = combined
        for label, direction in [('', 0), ('_precision', 1), ('_recall', -1)]:
            predictions[f'{name}{label}'] = calibrated_predictions(inputs, scores, name, direction)
    if BASE in predictions and not tag:
        predictions['base/structured_drop'] = {
            split: adjust_predictions(inputs[split].chats, prices)
            for split, prices in predictions[BASE].items()
        }
    weighted_path = weighted or (output / 'weighted_predictions.json')
    if weighted is not None or (weighted_path.exists() and not tag):
        results = json.loads(weighted_path.read_text(encoding='utf-8'))
        model_names = results if weighted is not None else ('group_mix',)
        for name in model_names:
            predictions[f'weights/{name}'] = {split: results[name][split] for split in ('val', 'test')}
    path = output / 'route_candidates.json'
    if tag and path.exists():
        existing = json.loads(path.read_text(encoding='utf-8'))
        existing.update({f'{name}/{tag}': values for name, values in predictions.items()})
        predictions = existing
    path.write_text(json.dumps(predictions, ensure_ascii=True), encoding='utf-8')


def drop_non_offers(chats: dict, predictions: dict, before_review: bool) -> dict:
    result = {}
    vertical = 'Goods' if before_review else 'Realty'
    for split, prices in predictions.items():
        filtered = []
        for chat, price in zip(chats[split], prices, strict=True):
            excluded = chat.vertical == vertical and clearly_excluded(chat, price)
            quoted = not before_review and only_quote_or_rejection(chat, price)
            filtered.append(NONE if excluded or quoted else price)
        result[split] = filtered
    return result


def choose_routes(metrics: dict) -> dict:
    return {vertical: max(metrics, key=lambda name: (metrics[name]['reviewed']['verticals'][vertical]['f1'],
                                                     metrics[name]['automatic']['macro_f1']))
            for vertical in VERTICALS}


def combine_routes(chats: dict, predictions: dict, routes: dict) -> dict:
    return {split: [predictions[routes[chat.vertical]][split][i] for i, chat in enumerate(items)]
            for split, items in chats.items()}


def route_validation(chats: list, reviewed: dict, automatic: dict, assemble, routes: dict, prediction: list) -> dict:
    out_of_fold = [NONE] * len(chats)
    fold_routes = []
    cached = {tuple(routes.values()): prediction}
    for fit, hold in review_folds(chats):
        training = [chats[i] for i in fit]
        metrics = {name: {'reviewed': evaluate(training, [values['val'][i] for i in fit]),
                          'automatic': evaluate(training, [automatic[name]['val'][i] for i in fit])}
                   for name, values in reviewed.items()}
        route = choose_routes(metrics)
        key = tuple(route.values())
        if key not in cached:
            result, _, _ = assemble(route)
            cached[key] = result['val']
        for i in hold:
            out_of_fold[i] = cached[key][i]
        fold_routes.append(route)
    report = evaluate(chats, out_of_fold)
    print_metrics('Выбор моделей внутри фолдов', report)
    return {'metrics': report, 'fold_routes': fold_routes}


def evaluate_routes(chats: dict, candidates: dict, decisions: list[ReviewDecision], service_presence_only: bool,
                    semantic_filter: bool = False, automatic_only: bool = False,
                    calibration: tuple[dict, dict] | None = None, check_price_source: bool = False,
                    service_confidence: bool = False, validate_routing: bool = False) -> tuple[dict, dict]:
    reviewed_positions = {(row.split, row.index) for row in decisions if row.price is not None}
    reviewed = {}
    variants = {}
    automatic_predictions = {}
    for name, variant in candidates.items():
        predictions = {split: variant[split] for split in chats}
        if semantic_filter:
            predictions = drop_non_offers(chats, predictions, before_review=True)
        if automatic_only:
            result, counts = predictions, {}
        else:
            result, counts = apply_decisions(chats, predictions, decisions, service_presence_only)
        if semantic_filter:
            result = drop_non_offers(chats, result, before_review=False)
            predictions = drop_non_offers(chats, predictions, before_review=False)
        reviewed[name] = result
        automatic_predictions[name] = predictions
        variants[name] = {'automatic': evaluate(chats['val'], predictions['val']),
                          'reviewed': evaluate(chats['val'], result['val']), 'reviews': counts}
        print_metrics(name, variants[name]['reviewed'])

    def assemble(route):
        result = combine_routes(chats, reviewed, route)
        automatic = combine_routes(chats, automatic_predictions, route)
        details = {}
        if calibration is not None:
            selected = combine_routes(chats, candidates, route)
            if semantic_filter:
                selected = drop_non_offers(chats, selected, before_review=True)
            votes, _ = apply_decisions(chats, selected, decisions)
            initial = result
            before = evaluate(chats['val'], initial['val'])
            result, info = calibrate_review(*calibration, selected, votes, initial)
            if semantic_filter:
                result = drop_non_offers(chats, result, before_review=False)
            details['review_calibration'] = info | {'before': before}
            if service_confidence:
                before = evaluate(chats['val'], result['val'])
                result, info = calibrate_service_offers(*calibration, candidates, selected, votes, initial, result,
                                                        reviewed_positions=reviewed_positions)
                if semantic_filter:
                    result = drop_non_offers(chats, result, before_review=False)
                details['service_confidence'] = info | {'before': before}
        if check_price_source:
            before = evaluate(chats['val'], result['val'])
            changes = {}
            for split, items in chats.items():
                prices = result[split]
                result[split] = [NONE if only_attributed_quote(chat, price) else price
                                 for chat, price in zip(items, prices, strict=True)]
                automatic[split] = [NONE if only_attributed_quote(chat, price) else price
                                    for chat, price in zip(items, automatic[split], strict=True)]
                changes[split] = sum(a != b for a, b in zip(prices, result[split], strict=True))
            details['price_source'] = {'before': before, 'changes': changes}
        return result, automatic, details

    route = choose_routes(variants)
    result, automatic, details = assemble(route)
    counts = {f'{split}_changed': sum(price != raw for price, raw in zip(prices, automatic[split], strict=True))
              for split, prices in result.items()}
    report = {'routes': route, 'reviewed': evaluate(chats['val'], result['val']), 'reviews': counts,
              'automatic': evaluate(chats['val'], automatic['val']), 'variants': variants,
              'service_presence_only': service_presence_only, 'semantic_filter': semantic_filter,
              'automatic_only': automatic_only, 'test_rows': len(chats['test']),
              'test_prices': sum(price != NONE for price in result['test'])}
    report.update(details)
    if validate_routing:
        report['routing_validation'] = route_validation(chats['val'], reviewed, automatic_predictions,
                                                         assemble, route, result['val'])
    print_metrics('По вертикалям', report['reviewed'])
    return result, report


def report_routes(chats: dict, output: Path, service_presence_only: bool, answer: Path | None = None,
                  semantic_filter: bool = False, automatic_only: bool = False,
                  calibration: tuple[dict, dict] | None = None, check_price_source: bool = False,
                  service_confidence: bool = False, validate_routing: bool = False) -> None:
    candidates = json.loads((output / 'route_candidates.json').read_text(encoding='utf-8'))
    decisions = [] if automatic_only else load_review_decisions(chats, output)
    result, report = evaluate_routes(chats, candidates, decisions, service_presence_only, semantic_filter,
                                     automatic_only, calibration, check_price_source,
                                     service_confidence, validate_routing)
    prefix = 'automatic' if automatic_only else 'routed'
    default_answer = output / f'{prefix}_answer.csv'
    write_answer(default_answer, chats['test'], result['test'])
    if answer is not None and answer.resolve() != default_answer.resolve():
        write_answer(answer, chats['test'], result['test'])
    (output / f'{prefix}_metrics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser(description='Веса ансамбля и разбор спорных цен')
    parser.add_argument('stage', choices=['weights', 'queue', 'apply', 'prepare-routes', 'route'])
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--scores', type=Path, default=ROOT / 'outputs' / 'enhanced')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs' / 'target90')
    parser.add_argument('--answer', type=Path, help='Дополнительный путь для CSV из команды route')
    parser.add_argument('--models', nargs='+', default=['baseline', 'context_full', 'rubert', 'sequence', 'presence'])
    parser.add_argument('--variant', default='base')
    parser.add_argument('--service-presence-only', action='store_true')
    parser.add_argument('--automatic', action='store_true', help='Собрать ответ из предсказаний моделей')
    parser.add_argument('--calibrate-reviews', action='store_true', help='Оценить доверие к разбору на пяти фолдах val')
    parser.add_argument('--semantic-filter', action='store_true', help='Отсеять скидки, отдельные платежи и цитаты цен')
    parser.add_argument('--check-price-source', action='store_true', help='Отсеять пересказ чужой цены по репликам диалога')
    parser.add_argument('--service-confidence', action='store_true', help='Проверить уверенность в конкретной цене для услуг')
    parser.add_argument('--validate-routing', action='store_true', help='Проверить выбор моделей на пяти фолдах val')
    parser.add_argument('--specialist', action='store_true', help='Добавить отдельную модель услуг к ансамблю с RuBERT-tiny2')
    parser.add_argument('--weighted', type=Path, help='Добавить предсказания, полученные командой weights')
    parser.add_argument('--tag', default='', help='Сохранить варианты с новым именем рядом с предыдущими')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == 'route':
        if not (args.output / 'route_candidates.json').exists():
            parser.error('Сначала выполни prepare-routes для выбранного набора моделей')
        calibration = None
        if args.calibrate_reviews or args.service_confidence:
            if args.automatic:
                parser.error('Для калибровки нужны решения из разбора')
            inputs = load_inputs(args.data, include_fit=False)
            scores = load_scores(args.scores, args.models, inputs)
            add_ensemble(inputs, scores)
            required = set(REVIEW_EXPERTS)
            if args.service_confidence:
                required.update(CONFIDENCE_EXPERTS)
            if not required.issubset(scores['dev']):
                parser.error('Для калибровки добавь baseline context_full rubert sequence presence span_qa_full в --models')
            calibration = inputs, scores
            chats = {split: inputs[split].chats for split in ('val', 'test')}
        else:
            chats = {split: read_chats(args.data, split) for split in ('val', 'test')}
        report_routes(chats, args.output, args.service_presence_only, args.answer, args.semantic_filter,
                      args.automatic, calibration, args.check_price_source, args.service_confidence, args.validate_routing)
        return

    if args.stage == 'apply':
        filename = 'base_predictions.json' if args.variant == 'base' else 'weighted_predictions.json'
        predictions = json.loads((args.output / filename).read_text(encoding='utf-8'))
        if args.variant != 'base':
            predictions = predictions[args.variant]
        chats = {split: read_chats(args.data, split) for split in ('val', 'test')}
        report = report_reviews(chats, predictions, args.output, args.service_presence_only)
        for name in ('automatic', 'reviewed'):
            print_metrics(name, report[name])
        print(report['reviews'])
        return

    inputs = load_inputs(args.data, include_fit=False)
    scores = load_scores(args.scores, args.models, inputs)
    if args.stage == 'prepare-routes':
        specialist = None
        if args.specialist:
            if 'span_qa' not in scores['dev']:
                parser.error('Для --specialist добавь span_qa или span_qa_full в --models')
            service_inputs = load_inputs(args.data, include_fit=False, vertical='Services')
            specialist = load_scores(args.scores, ['service_specialist'], service_inputs)
        prepare_routes(inputs, scores, args.output, args.tag, specialist, args.weighted)
    elif args.stage == 'queue':
        add_ensemble(inputs, scores)
        store_review(args.output, create_review(inputs, scores, BASE))
        predictions = reference_predictions(inputs, scores)
        (args.output / 'base_predictions.json').write_text(json.dumps(predictions, ensure_ascii=True), encoding='utf-8')
    else:
        predictions, report = run_weight_search(inputs, scores)
        (args.output / 'weighted.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        (args.output / 'weighted_predictions.json').write_text(json.dumps(predictions, ensure_ascii=True), encoding='utf-8')
        for name, result in report['variants'].items():
            print_metrics(name, result['val'])


if __name__ == '__main__':
    main()
