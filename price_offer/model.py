from dataclasses import dataclass

import numpy as np
from scipy.special import expit
from scipy.sparse import hstack
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from price_offer.data import Chat, NONE, VERTICALS, evaluate
from price_offer.features import Example


SEED = 42
METHODS = ('text', 'features', 'stack', 'blend')


@dataclass
class Inputs:
    chats: list[Chat]
    examples: list[Example]
    offsets: np.ndarray

    @property
    def labels(self) -> np.ndarray:
        return np.fromiter((item.label for item in self.examples), dtype=bool)

    def row_indices(self, chat_indices: np.ndarray) -> np.ndarray:
        return np.concatenate([np.arange(self.offsets[i], self.offsets[i + 1]) for i in chat_indices])


class TextModel:
    def __init__(self):
        self.chars = TfidfVectorizer(analyzer='char', ngram_range=(2, 5), min_df=3, max_features=90_000,
                                    lowercase=False, sublinear_tf=True, dtype=np.float32)
        self.words = TfidfVectorizer(tokenizer=str.split, token_pattern=None, min_df=2, max_features=130_000,
                                    lowercase=False, sublinear_tf=True, dtype=np.float32)

    def matrix(self, examples: list[Example], fit: bool = False):
        char_transform = self.chars.fit_transform if fit else self.chars.transform
        word_transform = self.words.fit_transform if fit else self.words.transform
        chars = char_transform(item.local for item in examples)
        words = word_transform(item.words for item in examples)
        return hstack((chars, words), dtype=np.float32, format='csr')

    @staticmethod
    def fit_linear(matrix, labels: np.ndarray) -> LogisticRegression:
        return LogisticRegression(C=12, solver='liblinear', max_iter=160, random_state=SEED).fit(matrix, labels)

    def fit(self, inputs: Inputs) -> np.ndarray:
        matrix = self.matrix(inputs.examples, fit=True)
        labels = inputs.labels
        strata = [f'{chat.vertical}:{chat.target != NONE}' for chat in inputs.chats]
        folds = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
        out_of_fold = np.empty(len(labels))
        for train_chats, validation_chats in folds.split(strata, strata):
            train_rows = inputs.row_indices(train_chats)
            validation_rows = inputs.row_indices(validation_chats)
            linear = self.fit_linear(matrix[train_rows], labels[train_rows])
            out_of_fold[validation_rows] = linear.decision_function(matrix[validation_rows])
        self.linear = self.fit_linear(matrix, labels)
        return out_of_fold

    def predict(self, inputs: Inputs) -> np.ndarray:
        return self.linear.decision_function(self.matrix(inputs.examples))


def ranking_features(inputs: Inputs, scores: np.ndarray) -> np.ndarray:
    output = np.empty((len(scores), 14), dtype=np.float32)
    for start, end in zip(inputs.offsets, inputs.offsets[1:]):
        if start == end:
            continue
        group = scores[start:end]
        examples = inputs.examples[start:end]
        order = np.argsort(-group)
        ranks = np.argsort(order)
        for j, example in enumerate(examples):
            score = group[j]
            competing_price = group[[k for k in order if examples[k].price != example.price][:1]]
            other_message = group[[k for k in order if examples[k].message_index != example.message_index][:1]]
            same_start = group[[k for k in order if k != j and examples[k].message_index == example.message_index
                                and examples[k].span.start == example.span.start][:1]]
            same_end = group[[k for k in order if k != j and examples[k].message_index == example.message_index
                              and examples[k].span.end == example.span.end][:1]]
            scores_to_compare = [c[0] if c.size else -14.0 for c in (competing_price, other_message, same_start, same_end)]
            output[start + j] = (
                score, group[order[0]], group.mean(), ranks[j], score - group[order[0]],
                (group > 0).sum(), (group > -1).sum(), float(expit(group).sum()),
                *scores_to_compare, score - scores_to_compare[0], score - scores_to_compare[2],
            )
    return output


class OfferModel:
    def __init__(self):
        self.text = TextModel()
        self.vectorizer = DictVectorizer(sparse=False, dtype=np.float32)
        self.features = self.new_tree()
        self.stack = self.new_tree()

    @staticmethod
    def new_tree() -> HistGradientBoostingClassifier:
        return HistGradientBoostingClassifier(max_iter=320, learning_rate=0.075, max_leaf_nodes=31,
                                              min_samples_leaf=18, l2_regularization=2.0,
                                              early_stopping=False, random_state=SEED)

    def fit(self, inputs: Inputs) -> None:
        with threadpool_limits(limits=4):
            logits = self.text.fit(inputs)
            numeric = self.vectorizer.fit_transform(item.numeric for item in inputs.examples)
            labels = inputs.labels
            self.features.fit(numeric, labels)
            self.stack.fit(np.column_stack((numeric, ranking_features(inputs, logits))), labels)

    def predict(self, inputs: Inputs) -> dict[str, np.ndarray]:
        with threadpool_limits(limits=4):
            text = self.text.predict(inputs)
            numeric = self.vectorizer.transform(item.numeric for item in inputs.examples)
            features = self.features.decision_function(numeric)
            stack = self.stack.decision_function(np.column_stack((numeric, ranking_features(inputs, text))))
        return {'text': text, 'features': features, 'stack': stack, 'blend': 0.2 * text + 0.2 * features + 0.6 * stack}


def best_prices(inputs: Inputs, scores: np.ndarray) -> tuple[list[str], np.ndarray]:
    prices = []
    confidence = []
    for start, end in zip(inputs.offsets, inputs.offsets[1:]):
        if start == end:
            prices.append(NONE)
            confidence.append(0.0)
            continue
        best = start + np.argmax(scores[start:end])
        prices.append(inputs.examples[best].price)
        confidence.append(float(expit(scores[best])))
    return prices, np.asarray(confidence)


def choose_thresholds(inputs: Inputs, prices: list[str], confidence: np.ndarray) -> dict[str, float]:
    grid = np.round(np.arange(0.06, 0.901, 0.02), 2)
    results = []
    for threshold in grid:
        predictions = [price if score >= threshold else NONE for price, score in zip(prices, confidence, strict=True)]
        results.append(evaluate(inputs.chats, predictions))
    best = max(range(len(grid)), key=lambda i: (results[i]['macro_f1'], -abs(grid[i] - 0.4)))
    thresholds = {}
    for vertical in VERTICALS:
        f1 = np.array([result['verticals'][vertical]['f1'] for result in results])
        best_vertical = np.argmax(f1 - 0.035 * np.abs(grid - grid[best]))
        thresholds[vertical] = float(round((grid[best_vertical] + grid[best]) / 2, 2))
    return thresholds


def with_thresholds(inputs: Inputs, prices: list[str], confidence: np.ndarray, thresholds: dict[str, float]) -> list[str]:
    return [price if score >= thresholds[chat.vertical] else NONE
            for chat, price, score in zip(inputs.chats, prices, confidence, strict=True)]


def nearby_thresholds(inputs: Inputs, prices: list[str], confidence: np.ndarray,
                      thresholds: dict[str, float], direction: int) -> dict[str, float]:
    reference = evaluate(inputs.chats, with_thresholds(inputs, prices, confidence, thresholds))['verticals']
    selected = thresholds.copy()
    for delta in (0.02, 0.04, 0.06, 0.08):
        candidate = {vertical: min(0.95, max(0.02, cutoff + direction * delta))
                     for vertical, cutoff in thresholds.items()}
        quality = evaluate(inputs.chats, with_thresholds(inputs, prices, confidence, candidate))['verticals']
        for vertical in VERTICALS:
            tolerance = min(0.008, 1.5 / max(1, reference[vertical]['T']))
            if quality[vertical]['f1'] + tolerance >= reference[vertical]['f1']:
                selected[vertical] = candidate[vertical]
    return selected
