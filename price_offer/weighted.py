from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from price_offer.data import NONE, VERTICALS, evaluate
from price_offer.model import SEED, Inputs, nearby_thresholds, with_thresholds
from price_offer.review import distinct_candidates


EXPERTS = ('blend', 'context_ensemble', 'rubert', 'sequence', 'span_qa')
GRID = np.arange(0.08, 0.921, 0.02)
NUMERIC = ('value', 'value_rank_relative', 'value_under_max', 'position_fraction',
           'near_budget', 'near_offer', 'near_deal', 'near_extra', 'near_shipping',
           'attached_left', 'attached_right', 'has_overlapping', 'longer_same_start')


@dataclass
class Dialogues:
    inputs: Inputs
    index: np.ndarray
    starts: np.ndarray
    rows: np.ndarray
    labels: np.ndarray
    categories: np.ndarray
    target: np.ndarray

    def winners(self, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        parts = np.split(scores, self.starts[1:])
        local = np.asarray([np.argmax(part) for part in parts])
        selected = self.starts + local
        return selected, scores[selected]

    def output(self, scores: np.ndarray) -> tuple[list[str], np.ndarray]:
        selected, confidence = self.winners(scores)
        prices = [NONE] * len(self.inputs.chats)
        probabilities = np.zeros(len(prices))
        probabilities[self.index] = expit(confidence)
        for index, row in zip(self.index, self.rows[selected], strict=True):
            prices[index] = self.inputs.examples[row].price
        return prices, probabilities


def build_groups(inputs: Inputs, scores: dict, experts: tuple[str, ...]) -> tuple[Dialogues, np.ndarray, np.ndarray]:
    grouped, conditional = [], []
    indexes, starts, rows, labels, cats, targets = [], [], [], [], [], []
    for i, (start, end) in enumerate(zip(inputs.offsets, inputs.offsets[1:])):
        if start == end:
            continue
        chat = inputs.chats[i]
        examples = inputs.examples[start:end]
        raw = np.column_stack([np.clip(scores[name][start:end], -12, 12) for name in experts])
        typical = raw.mean(axis=1)
        order = distinct_candidates(examples, typical)
        vertical = VERTICALS.index(chat.vertical)
        category = np.eye(len(VERTICALS))[vertical]
        aggregate = {e.price: [] for e in examples}
        for j, example in enumerate(examples):
            aggregate[example.price].append(j)
        indexes.append(i)
        starts.append(len(rows))
        cats.append(vertical)
        targets.append(chat.target not in (NONE, None))
        max_score = np.max(raw, axis=0)
        chat_prior = float(np.clip(scores['chat_prior'][start], -9, 9)) if 'chat_prior' in scores else 0.0
        for representative in order:
            example = examples[representative]
            same = aggregate[example.price]
            human_price = len(example.price)
            independent = np.max(raw[same], axis=0)
            others = [j for j in order if j != representative]
            other_max = max((typical[j] for j in others), default=-9.0)
            relations = [np.clip(typical[representative] - other_max, -6, 6),
                         np.clip(typical[representative] - np.max(typical), -6, 0),
                         np.log1p(len(same)), np.log1p(len(order)), np.log1p(human_price),
                         np.log1p(len(chat.messages)), chat_prior / 3]
            metrics = [np.log1p(example.numeric[name]) for name in NUMERIC]
            grouped.append(independent)
            conditional.append(np.r_[1, category, independent / 3, (max_score - independent) / 4,
                                    (independent[:, None] * category[None, :] / 10).ravel(), relations, metrics,
                                    float(example.price.endswith('.'))])
            rows.append(start + representative)
            labels.append(example.label)
    dialogs = Dialogues(inputs, np.asarray(indexes), np.asarray(starts), np.asarray(rows),
                       np.asarray(labels), np.asarray(cats), np.asarray(targets))
    return dialogs, np.asarray(grouped), np.asarray(conditional)


def find_thresholds(dialogues: Dialogues, scores: np.ndarray, subset: np.ndarray | None = None):
    selected, confidence = dialogues.winners(scores)
    if subset is None:
        subset = np.arange(len(selected))
    probabilities = expit(confidence[subset])
    exact = dialogues.labels[selected[subset]]
    includes = probabilities[:, None] >= GRID[None, :]
    results = []
    for vertical in range(len(VERTICALS)):
        mask = dialogues.categories[subset] == vertical
        expected = dialogues.target[subset][mask].sum()
        count = includes[mask].sum(axis=0)
        matches = (includes[mask] & exact[mask, None]).sum(axis=0)
        results.append(2 * matches / np.maximum(count + expected, 1))
    f1 = np.asarray(results)
    overall = f1.mean(axis=0)
    pooled = np.argmax(overall - 0.001 * abs(GRID - 0.42))
    best = np.argmax(f1 - 0.04 * abs(GRID[pooled] - GRID), axis=1)
    thresholds = (GRID[pooled] + 2 * GRID[best]) / 3
    return thresholds, f1[np.arange(len(VERTICALS)), best]


def threshold_predictions(dialogues: Dialogues, logits: np.ndarray, thresholds: np.ndarray) -> list[str]:
    prices, confidence = dialogues.output(logits)
    return with_thresholds(dialogues.inputs, prices, confidence, dict(zip(VERTICALS, thresholds, strict=True)))


def weight_trials(n_experts: int) -> np.ndarray:
    choices = [np.eye(n_experts), np.full((1, n_experts), 1 / n_experts)]
    rng = np.random.default_rng(SEED)
    general = np.array([3.2, 4.0, 1.4, 0.35, 1.6])[:n_experts]
    choices.append(rng.dirichlet(general, size=120))
    choices.append(rng.dirichlet(general * 2.8, size=80))
    for first in range(n_experts):
        for second in range(first + 1, n_experts):
            for weight in (0.25, 0.5, 0.75):
                mixture = np.zeros(n_experts)
                mixture[first], mixture[second] = weight, 1 - weight
                choices.append(mixture[None, :])
    return np.vstack(choices)


def choose_weights(dev: Dialogues, logits: np.ndarray) -> tuple[np.ndarray, dict]:
    attempts = weight_trials(logits.shape[1])
    trial_scores = logits @ attempts.T
    qualities = []
    for scores in trial_scores.T:
        _, f1 = find_thresholds(dev, scores)
        qualities.append(f1)
    qualities = np.asarray(qualities)
    macro = qualities.mean(axis=1)
    selected = attempts[np.argmax(macro)]
    separate = np.argmax(qualities + 0.45 * macro[:, None], axis=0)
    per_vertical = 0.58 * attempts[separate] + 0.42 * selected
    return per_vertical, {'global': selected.tolist(), 'vertical': per_vertical.tolist(), 'combinations': len(attempts)}


def blend(logits: np.ndarray, dialogues: Dialogues, weights: np.ndarray) -> np.ndarray:
    group_sizes = np.diff(np.r_[dialogues.starts, len(logits)])
    vertical = np.repeat(dialogues.categories, group_sizes)
    return np.sum(logits * weights[vertical], axis=1)


def fit_conditional(dialogues: Dialogues, design: np.ndarray, subset: np.ndarray) -> np.ndarray:
    end = np.r_[dialogues.starts[1:], len(design)]
    sizes = end[subset] - dialogues.starts[subset]
    mask = np.concatenate([np.arange(dialogues.starts[i], end[i]) for i in subset])
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    row_groups = np.repeat(np.arange(len(sizes)), sizes)
    x, y = design[mask], dialogues.labels[mask]
    vertical_weights = np.array([1.0, 0.95, 1.12, 1.35])[dialogues.categories[subset]]
    row_weights = np.repeat(vertical_weights, sizes)
    total = vertical_weights.sum()

    def objective(weights):
        logits = x @ weights
        top = np.maximum(0, np.maximum.reduceat(logits, starts))
        exponent = np.exp(logits - top[row_groups])
        sums = np.add.reduceat(exponent, starts) + np.exp(-top)
        loss = (vertical_weights @ (top + np.log(sums)) - row_weights @ (y * logits)) / total
        gradient = x.T @ ((exponent / sums[row_groups] - y) * row_weights) / total
        penalty = 0.018
        return loss + 0.5 * penalty * (weights[1:] @ weights[1:]), gradient + penalty * np.r_[0, weights[1:]]

    result = minimize(objective, np.zeros(design.shape[1]), method='L-BFGS-B', jac=True, options={'maxiter': 90})
    return result.x


def conditional_scores(dialogues: Dialogues, design: np.ndarray, weights: np.ndarray) -> np.ndarray:
    logits = design @ weights
    sizes = np.diff(np.r_[dialogues.starts, len(logits)])
    maxima = np.maximum(0, np.maximum.reduceat(logits, dialogues.starts))
    top = np.repeat(maxima, sizes)
    mass = np.add.reduceat(np.exp(logits - top), dialogues.starts) + np.exp(-maxima)
    prob = np.exp(logits - top) / np.repeat(mass, sizes)
    return logit(np.clip(prob, 1e-6, 1 - 1e-6))


def run_weight_search(inputs: dict, scores: dict):
    experts = tuple(name for name in EXPERTS if name in scores['dev'])
    frames = {split: build_groups(inputs[split], methods, experts) for split, methods in scores.items()}
    dev, dev_logits, dev_design = frames['dev']
    strata = [f'{vertical}:{positive}' for vertical, positive in zip(dev.categories, dev.target, strict=True)]
    folds = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
    dev_blend = np.empty(len(dev_logits))
    dev_conditional = np.empty_like(dev_blend)
    ends = np.r_[dev.starts[1:], len(dev_logits)]
    with threadpool_limits(limits=3):
        weights, chosen = choose_weights(dev, dev_logits)
        trials = weight_trials(len(experts))
        options = dev_logits @ trials.T
        for fit, hold in folds.split(strata, strata):
            model = fit_conditional(dev, dev_design, fit)
            conditional = conditional_scores(dev, dev_design, model)
            reports = np.asarray([find_thresholds(dev, candidate, fit)[1] for candidate in options.T])
            global_f1 = reports.mean(axis=1)
            best = trials[np.argmax(global_f1)]
            per_vertical = trials[np.argmax(reports + 0.45 * global_f1[:, None], axis=0)]
            votes = blend(dev_logits, dev, 0.58 * per_vertical + 0.42 * best)
            rows = np.concatenate([np.arange(dev.starts[i], ends[i]) for i in hold])
            dev_blend[rows] = votes[rows]
            dev_conditional[rows] = conditional[rows]
        final = fit_conditional(dev, dev_design, np.arange(len(dev.starts)))
        arrays = {'dev': (dev_blend, dev_conditional)}
        for split in ('val', 'test'):
            group, raw, design = frames[split]
            arrays[split] = (blend(raw, group, weights), conditional_scores(group, design, final))

    predictions = {}
    reports = {}
    mixtures = [('convex_weights', 1.0), ('conditional', 0.0), ('group_mix', 0.42),
                ('convex_25', 0.25), ('convex_60', 0.60), ('convex_80', 0.80)]
    for name, a in mixtures:
        calibrated = {split: a * values[0] + (1 - a) * values[1] for split, values in arrays.items()}
        thresholds, _ = find_thresholds(dev, calibrated['dev'])
        predictions[name] = {split: threshold_predictions(frames[split][0], logits, thresholds)
                             for split, logits in calibrated.items()}
        reports[name] = {split: evaluate(inputs[split].chats, predictions[name][split]) for split in ('dev', 'val')}
        reports[name]['thresholds'] = dict(zip(VERTICALS, thresholds.tolist(), strict=True))
        if name in ('convex_weights', 'convex_25', 'conditional'):
            prices, confidence = dev.output(calibrated['dev'])
            for label, direction in [('precision', 1), ('recall', -1)]:
                key = f'{name}_{label}'
                cuts = nearby_thresholds(inputs['dev'], prices, confidence, reports[name]['thresholds'], direction)
                predictions[key] = {split: threshold_predictions(frames[split][0], logits, np.array(list(cuts.values())))
                                    for split, logits in calibrated.items()}
                reports[key] = {split: evaluate(inputs[split].chats, predictions[key][split]) for split in ('dev', 'val')}
                reports[key]['thresholds'] = cuts
    return predictions, {'experts': experts, 'weights': chosen, 'variants': reports}
