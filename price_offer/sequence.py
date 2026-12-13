import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import numpy as np

from price_offer.advanced import VERTICAL_WEIGHTS, previous_and_next
from price_offer.data import VERTICALS, evaluate
from price_offer.features import normalized
from price_offer.model import SEED, Inputs, best_prices, choose_thresholds, with_thresholds


TOKEN = re.compile(r'[а-яёa-z]+|[0-9]+|[^\w\s]', re.I)
KINDS = ('digits', 'grouped', 'decimal', 'words', 'currency', 'scale', 'abbreviation', 'rate', 'range', 'compound')
NUMERIC = ('value', 'value_rank_relative', 'value_under_max', 'value_over_min', 'position_fraction',
           'price_chars', 'price_digits', 'price_spaces', 'longer_same_start', 'longer_same_end',
           'has_overlapping', 'attached_left', 'attached_right', 'left_range', 'right_range',
           'all_seller_scale_distance', 'at_first_buyer', 'right_question', 'left_empty', 'right_empty')
FEATURES = len(NUMERIC) + len(VERTICALS) + len(KINDS) + 2


@dataclass(slots=True)
class Window:
    text: str
    context: str
    spans: list[tuple[int, int, int]]


@dataclass(slots=True)
class EncodedWindow:
    ids: list[int]
    segments: list[int]
    rows: list[int]
    starts: list[int]
    ends: list[int]


def windows(inputs: Inputs) -> tuple[list[Window], np.ndarray, np.ndarray]:
    result = []
    features = np.zeros((len(inputs.examples), FEATURES), dtype=np.float32)
    targets = np.zeros((len(inputs.examples), 3), dtype=np.float32)
    for chat, start, end in zip(inputs.chats, inputs.offsets, inputs.offsets[1:]):
        groups = defaultdict(list)
        vertical = VERTICALS.index(chat.vertical)
        for row in range(start, end):
            example = inputs.examples[row]
            span = example.span
            features[row, :len(NUMERIC)] = [example.numeric[key] for key in NUMERIC]
            features[row, len(NUMERIC) + vertical] = 1
            features[row, len(NUMERIC) + len(VERTICALS) + KINDS.index(span.kind)] = 1
            features[row, -2:] = [span.start == 0, span.end == len(chat.messages[example.message_index].text)]
            targets[row, 0] = example.label
            targets[row, 2] = VERTICAL_WEIGHTS[chat.vertical]
            groups[example.message_index].append(row)

        for index, rows in groups.items():
            text = chat.messages[index].text
            seller_before, seller_after = previous_and_next(chat, index, True)
            buyer_before, _ = previous_and_next(chat, index, False)
            context = f'продавец ранее {normalized(seller_before)[-88:]} продавец отвечает {normalized(seller_after)[:106]}'
            context += f' покупатель ранее {normalized(buyer_before)[-72:]}'
            positives = [inputs.examples[row].span for row in rows if inputs.examples[row].label]
            buckets = defaultdict(list)
            for row in rows:
                span = inputs.examples[row].span
                bucket = span.start // 80 if len(text) > 200 else 0
                buckets[bucket].append((row, span.start, span.end))
                targets[row, 1] = any(span.start < p.end and span.end > p.start for p in positives)
            for group in buckets.values():
                left = max(0, min(lo for _, lo, _ in group) - 74)
                right = min(len(text), max(hi for _, _, hi in group) + 74)
                result.append(Window(text[left:right], context, [(row, lo - left, hi - left) for row, lo, hi in group]))
    features[:, :len(NUMERIC)] = np.sign(features[:, :len(NUMERIC)]) * np.log1p(np.abs(features[:, :len(NUMERIC)]))
    return result, features, targets


def token_key(word: str) -> str:
    if word.isdigit():
        return f'#{min(len(word), 7)}'
    return word.lower().replace('ё', 'е')[:6]


class LocalTokenizer:
    def __init__(self, windows: list[Window]):
        frequencies = Counter(token_key(match[0]) for window in windows for text in (window.text, window.context)
                              for match in TOKEN.finditer(text))
        self.vocab = {word: i + 4 for i, (word, count) in enumerate(frequencies.most_common(24_000)) if count > 1}

    def encode(self, window: Window) -> tuple[list[int], list[int], list[tuple[int, int]]]:
        local = list(TOKEN.finditer(window.text))
        context = TOKEN.findall(window.context)[:50]
        ids = [2, *(self.vocab.get(token_key(token[0]), 1) for token in local), 3,
               *(self.vocab.get(token_key(word), 1) for word in context), 3]
        segments = [0] * (len(local) + 2) + [1] * (len(context) + 1)
        offsets = [(0, 0), *(token.span() for token in local), *((0, 0) for _ in range(len(context) + 2))]
        return ids, segments, offsets


def encode(windows: list[Window], tokenizer) -> list[EncodedWindow]:
    output = []
    for start in range(0, len(windows), 512):
        batch = windows[start:start + 512]
        if isinstance(tokenizer, LocalTokenizer):
            encodings = [tokenizer.encode(window) for window in batch]
        else:
            encoded = tokenizer([window.text for window in batch], [window.context for window in batch],
                                truncation=True, max_length=144, return_offsets_mapping=True)
            encodings = [(encoded['input_ids'][i], encoded['token_type_ids'][i],
                          [offset if segment == 0 else (0, 0)
                           for offset, segment in zip(encoded['offset_mapping'][i], encoded.sequence_ids(i))])
                         for i in range(len(batch))]

        for window, (ids, segments, offsets) in zip(batch, encodings, strict=True):
            rows, begins, ends = [], [], []
            for row, begin, end in window.spans:
                hits = [i for i, (a, b) in enumerate(offsets) if a < b and a < end and b > begin]
                if hits:
                    rows.append(row)
                    begins.append(hits[0])
                    ends.append(hits[-1])
            if rows:
                output.append(EncodedWindow(ids, segments, rows, begins, ends))
    return output


class LocalEncoder(nn.Module):
    def __init__(self, vocabulary: int, width: int):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary, width, padding_idx=0)
        self.segment = nn.Embedding(2, width)
        self.layers = nn.ModuleList(nn.Conv1d(width, width, 3, padding=d, dilation=d) for d in (1, 2, 4))
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in self.layers)
        self.dropout = nn.Dropout(0.15)

    def forward(self, ids, segments, mask):
        values = self.dropout(self.embedding(ids) + self.segment(segments))
        for layer, norm in zip(self.layers, self.norms, strict=True):
            update = layer((values * mask.unsqueeze(-1)).transpose(1, 2)).transpose(1, 2)
            values = norm(values + self.dropout(F.gelu(update)))
        return values


class SequenceModel(nn.Module):
    def __init__(self, tokenizer, pretrained: Path | None):
        super().__init__()
        if pretrained is None:
            width = 96
            self.encoder = LocalEncoder(max(tokenizer.vocab.values(), default=3) + 1, width)
        else:
            from transformers import AutoModel

            self.encoder = AutoModel.from_pretrained(pretrained, local_files_only=True)
            self.encoder.embeddings.requires_grad_(False)
            width = self.encoder.config.hidden_size
        self.pretrained = pretrained is not None
        self.head = nn.Sequential(nn.LayerNorm(width * 4 + FEATURES), nn.Linear(width * 4 + FEATURES, 160),
                                  nn.GELU(), nn.Dropout(0.22), nn.Linear(160, 2))

    def forward(self, ids, segments, mask, window, starts, ends, features):
        if self.pretrained:
            hidden = self.encoder(input_ids=ids, attention_mask=mask, token_type_ids=segments).last_hidden_state
        else:
            hidden = self.encoder(ids, segments, mask)
        buyer = hidden.masked_fill(~((segments == 0) & mask).unsqueeze(-1), -1000).amax(dim=1)
        context = hidden.masked_fill(~((segments == 1) & mask).unsqueeze(-1), -1000).amax(dim=1)
        values = torch.cat((hidden[window, starts], hidden[window, ends], buyer[window], context[window], features), dim=1)
        return self.head(values)


def batches(windows: list[EncodedWindow], batch_size: int, rng=None):
    sorted_windows = sorted(windows, key=lambda window: len(window.ids))
    grouped = [sorted_windows[i:i + batch_size] for i in range(0, len(windows), batch_size)]
    if rng is not None:
        rng.shuffle(grouped)
    for group in grouped:
        length = max(len(window.ids) for window in group)
        ids = np.zeros((len(group), length), dtype=np.int64)
        segments = np.zeros_like(ids)
        mask = np.zeros_like(ids, dtype=bool)
        batch, rows, starts, ends = [], [], [], []
        for i, window in enumerate(group):
            ids[i, :len(window.ids)] = window.ids
            segments[i, :len(window.ids)] = window.segments
            mask[i, :len(window.ids)] = True
            batch.extend([i] * len(window.rows))
            rows.extend(window.rows)
            starts.extend(window.starts)
            ends.extend(window.ends)
        yield np.asarray(rows), tuple(torch.as_tensor(item) for item in (ids, segments, mask, batch, starts, ends))


@torch.inference_mode()
def predict(model, windows, features, batch_size):
    model.eval()
    output = np.full((len(features), 2), -8, dtype=np.float32)
    for rows, tensors in batches(windows, batch_size):
        output[rows] = model(*tensors, torch.as_tensor(features[rows])).numpy()
    return output


def train_sequence(inputs: dict, epochs: int, pretrained: Path | None, seed: int = SEED) -> dict:
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    rng = np.random.default_rng(seed)
    prepared = {split: windows(items) for split, items in inputs.items()}
    if pretrained is None:
        tokenizer = LocalTokenizer(prepared['fit'][0])
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(pretrained, local_files_only=True, use_fast=True)
    encoded = {split: encode(items[0], tokenizer) for split, items in prepared.items()}
    model = SequenceModel(tokenizer, pretrained)
    rate = 4e-5 if pretrained else 0.002
    optimizer = torch.optim.AdamW([{'params': model.encoder.parameters(), 'lr': rate},
                                  {'params': model.head.parameters(), 'lr': 0.0014}], weight_decay=0.01)
    batch_size = 56 if pretrained else 80
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=rate / 6)
    _, features, targets = prepared['fit']
    dev = inputs['dev']
    best_f1, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        for rows, tensors in batches(encoded['fit'], batch_size, rng):
            logits = model(*tensors, torch.as_tensor(features[rows]))
            labels = torch.as_tensor(targets[rows])
            loss = F.binary_cross_entropy_with_logits(logits, labels[:, :2], reduction='none')
            loss = ((loss[:, 0] + 0.35 * loss[:, 1]) * labels[:, 2]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()
        scores = predict(model, encoded['dev'], prepared['dev'][1], batch_size)
        prices, confidence = best_prices(dev, scores[:, 0])
        thresholds = choose_thresholds(dev, prices, confidence)
        f1 = evaluate(dev.chats, with_thresholds(dev, prices, confidence, thresholds))['macro_f1']
        print(f'Эпоха {epoch}/{epochs} | dev macro-F1 {f1:.4f}', flush=True)
        if f1 > best_f1:
            best_f1 = f1
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}

    model.load_state_dict(best_state)
    name = 'rubert' if pretrained else 'sequence'
    return {split: {name: predict(model, encoded[split], prepared[split][1], batch_size)[:, 0]}
            for split in ('dev', 'val', 'test')}
