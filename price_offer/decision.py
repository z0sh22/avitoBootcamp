import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from price_offer.advanced import candidate_weights
from price_offer.data import NONE, VERTICALS
from price_offer.model import SEED, ranking_features


FIELDS = ('value', 'value_rank_relative', 'value_under_max', 'before_seller', 'position_fraction',
          'price_tokens', 'price_digits', 'right_range', 'left_range', 'longer_same_start', 'has_overlapping',
          'near_offer', 'near_budget', 'near_deal', 'near_extra', 'near_shipping')


def model_design(inputs, scores, names):
    raw = np.column_stack([np.clip(scores[name], -14, 14) for name in names])
    structural = np.asarray([[example.numeric[key] for key in FIELDS] for example in inputs.examples])
    encoding = np.repeat([VERTICALS.index(chat.vertical) for chat in inputs.chats], np.diff(inputs.offsets))
    rank_signals = [ranking_features(inputs, raw[:, i]) for i, name in enumerate(names) if name != 'chat_prior']
    return np.column_stack((raw, structural, np.eye(len(VERTICALS))[encoding], *rank_signals))


def rerank(inputs, scores):
    available = scores['dev']
    names = [name for name in ('blend', 'context_ensemble', 'rubert', 'sequence', 'span_qa', 'chat_prior') if name in available]
    if len(names) < 3:
        return
    design = {split: model_design(inputs[split], methods, names) for split, methods in scores.items()}
    dev = inputs['dev']
    targets = dev.labels
    weights = candidate_weights(dev)
    strata = [f'{chat.vertical}:{chat.target != NONE}' for chat in dev.chats]
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
    predictions = np.empty(len(targets))
    options = dict(max_iter=128, max_leaf_nodes=12, min_samples_leaf=26, learning_rate=0.07,
                   l2_regularization=7, early_stopping=False, random_state=SEED)
    with threadpool_limits(limits=4):
        for fit, holdout in cv.split(strata, strata):
            train_rows, held_rows = dev.row_indices(fit), dev.row_indices(holdout)
            reranker = HistGradientBoostingClassifier(**options)
            reranker.fit(design['dev'][train_rows], targets[train_rows], sample_weight=weights[train_rows])
            predictions[held_rows] = reranker.decision_function(design['dev'][held_rows])
        scores['dev']['reranker'] = predictions
        reranker = HistGradientBoostingClassifier(**options).fit(design['dev'], targets, sample_weight=weights)
        for split in ('val', 'test'):
            scores[split]['reranker'] = reranker.decision_function(design[split])

    base = max((name for name in available if '+' in name and not name.endswith('abstention')),
               key=lambda name: name.count('+'), default=None)
    if base:
        for methods in scores.values():
            methods['reranker_blend'] = 0.4 * methods['reranker'] + 0.6 * methods[base]
