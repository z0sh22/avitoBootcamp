import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from price_offer.data import NONE, evaluate
from price_offer.review import read_reviews
from price_offer.review_calibration import review_folds
from price_offer.semantics import buyer_confirms_price, clearly_excluded, only_quote_or_rejection


EXPERTS = ('blend', 'context_ensemble', 'rubert', 'span_qa', 'span_exact', 'span_offer', 'chat_prior')
FAMILIES = ('blend+context_ensemble+rubert', 'blend+context_ensemble+span_qa+service_rank/refit',
            'weights/convex_weights/refit', 'weights/conditional/refit', 'weights/group_mix/refit',
            'weights/convex_25/refit', 'weights/conditional_precision/refit', 'blend+context_ensemble+rubert+span_qa/refit')
STRUCTURE = ('value', 'value_rank_relative', 'price_chars', 'price_digits', 'left_empty', 'right_question', 'terminal_dot',
             'near_budget', 'near_offer', 'near_deal', 'near_price', 'near_extra', 'near_shipping', 'near_reference',
             'near_accept', 'near_refusal', 'near_too_much', 'near_quantity', 'near_date', 'near_bargain',
             'prev_same', 'next_same', 'before_seller', 'left_range', 'right_range', 'attached_right', 'has_overlapping')
MIN_GAIN = 0.06
REGULARIZATION = 0.18


def offer_rows(inputs: dict, scores: dict, methods: dict, automatic: dict, review: dict,
               initial: dict, reviewed: set, dialogue_scores: dict | None = None, extra_choices: dict | None = None):
    families = [methods[name] for name in FAMILIES if name in methods]
    keys, features, labels, weights = [], [], [], []
    costs = {'Goods': 1.0, 'Transport': 0.8, 'Realty': 1.2, 'Services': 1.6}
    for split in initial:
        data = inputs[split]
        logits = np.column_stack([np.clip(scores[split][name], -12.0, 12.0) for name in EXPERTS])
        combined = logits @ np.array([1.0, 1.0, 0.55, 0.65, 0.0, 0.0, 0.0])
        primary = scores[split]['blend+context_ensemble+span_qa']
        for i, (start, end) in enumerate(zip(data.offsets, data.offsets[1:])):
            chat = data.chats[i]
            a, b, current = automatic[split][i], review[split][i], initial[split][i]
            consensus = Counter(model[split][i] for model in families)
            choices = {a, b, current}
            if extra_choices is not None:
                choices.update(extra_choices[split][i])
            choices.update(price for price, count in consensus.most_common(3) if count >= 2)
            best_rows = {}
            for row in range(start, end):
                price = data.examples[row].price
                if price not in best_rows or combined[row] > combined[best_rows[price]]:
                    best_rows[price] = row
            leaders = sorted(best_rows, key=lambda price: -primary[best_rows[price]])[:2]
            choices.update(price for price in leaders if primary[best_rows[price]] >= -1.6)
            choices.discard(NONE)
            if not choices:
                continue
            best_scores = logits[start:end].max(axis=0) if start < end else np.zeros(len(EXPERTS))
            dialogue = dialogue_scores[split] if dialogue_scores is not None and chat.vertical == 'Services' else None
            if dialogue is not None:
                context_top = max((dialogue[row] for row in best_rows.values()), default=-12.0)
                context_presence = min(1.0, sum(expit(dialogue[row]) for row in best_rows.values()))
            for price in sorted(choices):
                has_review = (split, i) in reviewed
                row = best_rows.get(price)
                f = {f'vertical={chat.vertical}': 1.0, 'current': price == current, 'model': price == a,
                     'review': has_review and price == b, 'has_review': has_review, 'review_none': has_review and b == NONE,
                     'current_none': current == NONE, 'automatic_none': a == NONE, 'different_review': a != b,
                     'length': np.log1p(len(price)), 'digits': np.log1p(sum(char.isdecimal() for char in price)),
                     'amounts': np.log1p(len(best_rows)), 'n_messages': np.log1p(len(chat.messages)),
                     'votes': consensus[price] / max(1, len(families)), 'votes_none': consensus[NONE] / max(1, len(families)),
                     'refuse': only_quote_or_rejection(chat, price), 'exclude': clearly_excluded(chat, price),
                     'without_candidate': row is None}
                if dialogue is not None:
                    f['context_presence'] = context_presence
                    f['context_top'] = context_top / 4
                    if row is not None:
                        f['context_exact'] = dialogue[row] / 4
                        f['context_gap'] = (dialogue[row] - context_top) / 4
                if row is not None:
                    example = data.examples[row]
                    f[f'kind={example.span.kind}'] = 1.0
                    for name in STRUCTURE:
                        value = float(example.numeric.get(name, 0.0))
                        f[name] = np.sign(value) * np.log1p(abs(value))
                    for column, name in enumerate(EXPERTS):
                        f[name] = logits[row, column] / 4
                        f[f'gap_{name}'] = (logits[row, column] - best_scores[column]) / 4
                    f['primary'] = primary[row] / 4
                for name in ('model', 'review', 'votes', 'votes_none', 'current', 'review_none', 'different_review', 'exclude'):
                    f[f'{chat.vertical}_{name}'] = float(f[name])
                keys.append((split, i, price))
                features.append(f)
                labels.append(chat.target == price)
                weights.append(costs[chat.vertical] / len(choices) ** 0.45)
    return keys, features, np.array(labels), np.array(weights)


def calibrate_service_offers(inputs: dict, scores: dict, methods: dict, automatic: dict, review: dict, initial: dict,
                             previous: dict, path: Path | None = None, dialogue_scores: dict | None = None,
                             validation_folds=None, fit_test: bool = True, *,
                             reviewed_positions: set | None = None) -> tuple[dict, dict]:
    if reviewed_positions is None:
        if path is None:
            raise ValueError('Нужны решения ручного разбора для модели услуг')
        source = json.loads((path / 'source.json').read_text(encoding='utf-8'))
        decisions = read_reviews(path / 'votes.txt')
        reviewed_positions = {(source[key]['split'], source[key]['index'])
                              for key, vote in decisions.items() if vote != '?'}
    keys, features, labels, weights = offer_rows(inputs, scores, methods, automatic, review, initial, reviewed_positions,
                                                   dialogue_scores)
    val = inputs['val'].chats
    val_rows = np.array([row for row, (split, _, _) in enumerate(keys) if split == 'val'], dtype=int)
    positions = np.array([i for _, i, _ in keys], dtype=int)
    by_service = {split: np.array([row for row, (s, i, _) in enumerate(keys)
                                    if s == split and inputs[s].chats[i].vertical == 'Services'], dtype=int)
                  for split in initial}
    output = {split: list(prices) for split, prices in previous.items()}

    def apply(split, fit, hold):
        training = val_rows[np.isin(positions[val_rows], fit)]
        if not len(hold) or len(np.unique(labels[training])) < 2:
            return
        vectorizer = DictVectorizer(sparse=True)
        matrix = vectorizer.fit_transform([features[row] for row in training])
        model = LogisticRegression(C=REGULARIZATION, solver='liblinear', max_iter=150)
        with threadpool_limits(limits=3):
            model.fit(matrix, labels[training], sample_weight=weights[training])
        probabilities = model.predict_proba(vectorizer.transform([features[row] for row in hold]))[:, 1]
        by_chat = defaultdict(dict)
        for row, p in zip(hold, probabilities, strict=True):
            _, i, price = keys[row]
            by_chat[i][price] = float(p)
        score = evaluate([val[i] for i in fit], [initial['val'][i] for i in fit])['verticals']['Services']['f1']
        cutoff = score / 2
        for i, options in by_chat.items():
            price, probability = max(options.items(), key=lambda item: item[1])
            current = previous[split][i]
            current_gain = 0.0 if current == NONE else options.get(current, 0.0) - cutoff
            proposed = price if probability > cutoff else NONE
            if proposed == current or max(0.0, probability - cutoff) - current_gain <= MIN_GAIN:
                continue
            if proposed == NONE and buyer_confirms_price(inputs[split].chats[i], current):
                continue
            output[split][i] = proposed

    folds = review_folds(val) if validation_folds is None else validation_folds
    for fit, hold in folds:
        rows = by_service['val']
        apply('val', fit, rows[np.isin(positions[rows], hold)])
    if fit_test:
        apply('test', np.arange(len(val)), by_service['test'])
    return output, {'min_gain': MIN_GAIN, 'regularization': REGULARIZATION,
                    'changes': {split: sum(a != b for a, b in zip(output[split], prices, strict=True))
                                for split, prices in previous.items()}}
