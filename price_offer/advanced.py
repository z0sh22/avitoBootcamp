from collections import defaultdict
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from price_offer.data import NONE, VERTICALS
from price_offer.features import CUES, cue_flags, tokens
from price_offer.model import SEED, Inputs, OfferModel, TextModel, ranking_features


def previous_and_next(chat, index: int, seller: bool) -> tuple[str, str]:
    before = next((message.text for message in reversed(chat.messages[:index]) if message.seller == seller), '')
    after = next((message.text for message in chat.messages[index + 1:] if message.seller == seller), '')
    return before[-240:], after[:240]


def morphology(text: str, prefix: str) -> list[str]:
    words = tokens(text)
    stems = [word[:5] for word in words]
    terms = [f'{prefix}w:{word}' for word in words]
    terms.extend(f'{prefix}s:{stem}' for stem in stems)
    terms.extend(f'{prefix}b:{a}_{b}' for a, b in zip(stems, stems[1:]))
    return terms


def enriched_features(inputs: Inputs) -> tuple[list[dict], list[str], np.ndarray]:
    features, contexts, intents = [], [], []
    for chat, start, end in zip(inputs.chats, inputs.offsets, inputs.offsets[1:]):
        group = inputs.examples[start:end]
        by_message = defaultdict(list)
        for example in group:
            by_message[example.message_index].append(example)
        for index, siblings in by_message.items():
            before, after = previous_and_next(chat, index, True)
            buyer_before, _ = previous_and_next(chat, index, False)
            text = chat.messages[index].text
            terms = morphology(before, 'seller_before') + morphology(after, 'seller_after')
            terms += morphology(buyer_before, 'buyer_before')
            other_cues = {f'{role}_{cue}': found for role, message in [('buyer_before', buyer_before),
                          ('entire_buyer', text)] for cue, found in cue_flags(message).items()}
            targets = [example.span for example in siblings if example.label]
            for example in siblings:
                span = example.span
                left, right = text[:span.start], text[span.end:]
                local_terms = morphology(left[-120:], 'left') + morphology(right[:120], 'right')
                local_terms += morphology(example.price, 'amount')
                metrics = other_cues | {
                    'digits_before': bool(left[-1:].isdigit()), 'digits_after': bool(right[:1].isdigit()),
                    'unit_present': any(char.isalpha() for char in example.price),
                    'amount_in_previous_reply': example.price in before,
                    'amount_in_next_reply': example.price in after,
                    'amount_in_previous_buyer': example.price in buyer_before,
                }
                for name, cue in CUES.items():
                    for side, part in [('left', left[-96:]), ('right', right[:96])]:
                        matches = list(cue.finditer(part))
                        metrics[f'{side}_{name}_distance'] = (
                            len(part) - matches[-1].end() if side == 'left' else matches[0].start()
                        ) if matches else 100

                features.append(example.numeric | metrics)
                contexts.append(' '.join(local_terms + terms))
                intents.append(any(span.start < target.end and span.end > target.start for target in targets))
    return features, contexts, np.asarray(intents)


class ContextModel(TextModel):
    def __init__(self):
        super().__init__()
        self.expanded = TfidfVectorizer(tokenizer=str.split, token_pattern=None, min_df=3, max_features=105_000,
                                        lowercase=False, sublinear_tf=True, dtype=np.float32)

    def design(self, inputs: Inputs, contexts: list[str], fit: bool):
        transform = self.expanded.fit_transform if fit else self.expanded.transform
        return hstack((self.matrix(inputs.examples, fit=fit), 0.8 * transform(contexts)), format='csr')

    def fit_heads(self, inputs: Inputs, contexts: list[str], intents: np.ndarray) -> np.ndarray:
        design = self.design(inputs, contexts, fit=True)
        labels = (inputs.labels, intents)
        scores = np.empty((len(inputs.examples), len(labels)), dtype=np.float32)
        strata = [f'{chat.vertical}:{chat.target != NONE}' for chat in inputs.chats]
        cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
        self.heads = []
        for column, target in enumerate(labels):
            for train_chat, dev_chat in cv.split(strata, strata):
                train_rows, dev_rows = inputs.row_indices(train_chat), inputs.row_indices(dev_chat)
                model = self.fit_linear(design[train_rows], target[train_rows])
                scores[dev_rows, column] = model.decision_function(design[dev_rows])
            self.heads.append(self.fit_linear(design, target))
        return scores

    def predict_heads(self, inputs: Inputs, contexts: list[str]) -> np.ndarray:
        design = self.design(inputs, contexts, fit=False)
        return np.column_stack([head.decision_function(design) for head in self.heads])


def stacked_features(inputs: Inputs, numeric: np.ndarray, scores: np.ndarray) -> np.ndarray:
    return np.column_stack((numeric, *(ranking_features(inputs, scores[:, i]) for i in range(scores.shape[1]))))


VERTICAL_WEIGHTS = {'Goods': 1.0, 'Transport': 0.9, 'Realty': 1.15, 'Services': 1.6}


def candidate_weights(inputs: Inputs) -> np.ndarray:
    weights = np.empty(len(inputs.examples), dtype=np.float32)
    for chat, start, end in zip(inputs.chats, inputs.offsets, inputs.offsets[1:]):
        weights[start:end] = VERTICAL_WEIGHTS[chat.vertical] / (1 + 0.07 * max(0, end - start - 8)) ** 0.5
    return weights


def include_none(inputs: Inputs, design: np.ndarray, scores: np.ndarray):
    counts = np.diff(inputs.offsets)
    groups = np.flatnonzero(counts)
    group_sizes = counts[groups] + 1
    group_offsets = np.r_[0, np.cumsum(group_sizes)]
    candidate_rows = np.ones(group_offsets[-1], dtype=bool)
    candidate_rows[group_offsets[1:] - 1] = False
    matrix = np.zeros((len(candidate_rows), design.shape[1] + 5), dtype=np.float32)
    matrix[candidate_rows, :design.shape[1]] = design
    for i, index in enumerate(groups):
        start, end = inputs.offsets[index:index + 2]
        row_start, row_end = group_offsets[i:i + 2]
        top = start + np.argmax(scores[start:end, 0])
        matrix[row_end - 1, :design.shape[1]] = design[top]
        matrix[row_start:row_end, design.shape[1] + 1 + VERTICALS.index(inputs.chats[index].vertical)] = 1
        matrix[row_end - 1, design.shape[1]] = 1
    return matrix, group_sizes, candidate_rows


def rank_training_targets(inputs: Inputs, candidate_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    groups = [(chat, start, end) for chat, start, end in zip(inputs.chats, inputs.offsets, inputs.offsets[1:])
              if end > start]
    labels = np.zeros(len(candidate_rows), dtype=int)
    labels[candidate_rows] = inputs.labels
    labels[~candidate_rows] = [not any(row.label for row in inputs.examples[start:end]) for _, start, end in groups]
    weights = np.repeat([VERTICAL_WEIGHTS[chat.vertical] for chat, _, _ in groups],
                        [end - start + 1 for _, start, end in groups]).astype(np.float32)
    return labels, weights


class AdvancedModel:
    def __init__(self, backend='lightgbm'):
        self.context = ContextModel()
        self.vectorizer = DictVectorizer(sparse=False, dtype=np.float32)
        self.hist = OfferModel.new_tree()
        self.backend = backend

    def fit(self, inputs: Inputs) -> None:
        features, contexts, intents = enriched_features(inputs)
        with threadpool_limits(limits=4):
            logits = self.context.fit_heads(inputs, contexts, intents)
            numeric = self.vectorizer.fit_transform(features)
            stacked = stacked_features(inputs, numeric, logits)
            self.hist.fit(stacked, inputs.labels, sample_weight=candidate_weights(inputs))
        if self.backend == 'lightgbm':
            from lightgbm import LGBMClassifier, LGBMRanker

            options = dict(n_estimators=550, num_leaves=31, learning_rate=0.045, reg_lambda=2.5, min_child_samples=20,
                           colsample_bytree=0.8, n_jobs=4, random_state=SEED, verbosity=-1)
            self.classifier = LGBMClassifier(**options)
            self.classifier.fit(stacked, inputs.labels, sample_weight=candidate_weights(inputs))
            matrix, group_sizes, candidate_rows = include_none(inputs, stacked, logits)
            labels, weights = rank_training_targets(inputs, candidate_rows)
            self.ranker = LGBMRanker(objective='lambdarank', lambdarank_truncation_level=4, **options)
            self.ranker.fit(matrix, labels, group=group_sizes, sample_weight=weights)

    def predict(self, inputs: Inputs) -> dict[str, np.ndarray]:
        features, contexts, _ = enriched_features(inputs)
        with threadpool_limits(limits=4):
            logits = self.context.predict_heads(inputs, contexts)
            numeric = self.vectorizer.transform(features)
            stacked = stacked_features(inputs, numeric, logits)
            hist = self.hist.decision_function(stacked)

        scores = {'context_hist': hist, 'context_blend': 0.8 * hist + 0.2 * logits[:, 0]}
        if self.backend == 'lightgbm':
            matrix, group_sizes, candidate_rows = include_none(inputs, stacked, logits)
            classifier = self.classifier.predict(stacked, raw_score=True, validate_features=False)
            raw = self.ranker.predict(matrix, validate_features=False)
            rank = raw[candidate_rows] - np.repeat(raw[~candidate_rows], group_sizes - 1)
            scores['context_boost'] = classifier
            scores['context_rank'] = rank
            scores['context_ensemble'] = 0.33 * hist + 0.34 * classifier + 0.33 * rank
        return scores
