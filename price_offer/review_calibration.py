import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from price_offer.data import NONE, VERTICALS


EXPERTS = ('blend+context_ensemble+rubert', 'blend+context_ensemble+span_qa',
           'blend+context_ensemble+rubert+span_qa', 'context_ensemble', 'rubert', 'span_qa')
FOLDS = 5
REGULARIZATION = 0.30
ACCEPT_REVIEW = 0.39


def review_folds(chats):
    strata = [f'{chat.vertical}:{chat.target != NONE}' for chat in chats]
    return StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=598).split(strata, strata)


def disagreement_features(data, scores: dict, index: int, automatic: str, review: str) -> dict:
    start, end = data.offsets[index:index + 2]
    options = data.examples[start:end]
    chat = data.chats[index]
    left = [j for j, example in enumerate(options) if example.price == automatic]
    right = [j for j, example in enumerate(options) if example.price == review]
    kind = 'both' if automatic != NONE and review != NONE else 'review' if review != NONE else 'model'
    features = {f'vertical_{chat.vertical}': 1, f'kind_{kind}': 1, f'kind_{chat.vertical}_{kind}': 1,
                'spans': np.log1p(len(options)) / 2, 'messages': np.log1p(len(chat.messages)) / 2,
                'length_auto': min(18, len(automatic)) / 10, 'length_review': min(18, len(review)) / 10,
                'same_surface': kind == 'both' and (automatic in review or review in automatic),
                'single_auto': len(left) == 1, 'single_review': len(right) == 1,
                'review_outside': review != NONE and not right}
    features['same_start'] = any(options[a].span.start == options[b].span.start
                                 and options[a].message_index == options[b].message_index for a in left for b in right)
    if left and right:
        a, b = options[left[0]].numeric, options[right[0]].numeric
        features['log_amount_diff'] = np.clip(b['value'] - a['value'], -3, 3)
        features['order_diff'] = b['position_fraction'] - a['position_fraction']
    for expert in EXPERTS:
        logits = np.clip(scores[expert][start:end], -10, 10)
        auto_score = logits[left].max() if left else 0
        review_score = logits[right].max() if right else 0
        features[f'{expert}_max'] = (logits.max() if logits.size else -10) / 4
        features[f'{expert}_delta'] = (review_score - auto_score) / 4
        features[f'{expert}_{kind}'] = (review_score - auto_score if kind == 'both'
                                        else auto_score if kind == 'model' else review_score) / 4
    return features


def calibrate_review(inputs: dict, scores: dict, automatic: dict, review: dict, previous: dict,
                     validation_folds=None, fit_test: bool = True) -> tuple[dict, dict]:
    keys, features, labels, can_train = [], [], [], []
    for split in ('val', 'test'):
        data = inputs[split]
        for i, (chat, a, b) in enumerate(zip(data.chats, automatic[split], review[split], strict=True)):
            if a == b:
                continue
            keys.append((split, i, chat.vertical))
            features.append(disagreement_features(data, scores[split], i, a, b))
            labels.append(chat.target == b)
            can_train.append(split == 'val' and chat.target in (a, b))

    selected = {split: list(prices) for split, prices in previous.items()}
    report = {'folds': FOLDS, 'regularization': REGULARIZATION, 'threshold': ACCEPT_REVIEW}
    if not any(can_train):
        return selected, report
    vectorizer = DictVectorizer(sparse=False)
    matrix = vectorizer.fit_transform(features)
    labels = np.asarray(labels)
    fit_rows = np.flatnonzero(can_train)
    val_rows = np.asarray([i for i, (split, _, _) in enumerate(keys) if split == 'val'])
    test_rows = np.asarray([i for i, (split, _, _) in enumerate(keys) if split == 'test'])
    costs = dict(zip(VERTICALS, (1.0, 0.8, 1.2, 1.3), strict=True))
    weights = np.array([costs[category] for _, _, category in keys])
    val_positions = np.array([i for _, i, _ in keys])

    def judge(fit, hold):
        if not len(hold) or len(np.unique(labels[fit])) < 2:
            return
        model = LogisticRegression(C=REGULARIZATION, solver='liblinear', max_iter=120)
        model.fit(matrix[fit], labels[fit], sample_weight=weights[fit])
        probabilities = model.predict_proba(matrix[hold])[:, 1]
        for row, probability in zip(hold, probabilities, strict=True):
            split, index, vertical = keys[row]
            if vertical != 'Services':
                selected[split][index] = (review if probability >= ACCEPT_REVIEW else automatic)[split][index]

    folds = review_folds(inputs['val'].chats) if validation_folds is None else validation_folds
    for fit, hold in folds:
        judge(fit_rows[np.isin(val_positions[fit_rows], fit)], val_rows[np.isin(val_positions[val_rows], hold)])
    if fit_test:
        judge(fit_rows, test_rows)
    return selected, report
