import os
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import numpy as np

from price_offer.data import evaluate
from price_offer.model import SEED, best_prices, choose_thresholds, with_thresholds
from price_offer.sequence import FEATURES, EncodedWindow, windows


@dataclass(slots=True)
class FrozenBatch:
    hidden: torch.Tensor
    mask: torch.Tensor
    buyer: torch.Tensor
    owners: torch.Tensor
    starts: torch.Tensor
    ends: torch.Tensor
    rows: np.ndarray
    numeric: torch.Tensor
    labels: torch.Tensor
    tags: torch.Tensor


def tokenize_windows(text_windows, tokenizer, max_tokens: int) -> list[EncodedWindow]:
    result = []
    for batch_start in range(0, len(text_windows), 512):
        batch = text_windows[batch_start:batch_start + 512]
        buyers = tokenizer([item.text for item in batch], add_special_tokens=False, return_offsets_mapping=True)
        context = tokenizer([item.context for item in batch], add_special_tokens=False)['input_ids']
        for i, item in enumerate(batch):
            offsets = buyers['offset_mapping'][i]
            positions = []
            for row, start, end in item.spans:
                hits = [j for j, (lo, hi) in enumerate(offsets) if lo < hi and lo < end and hi > start]
                if hits:
                    positions.append((row, hits[0], hits[-1]))
            if not positions:
                continue
            first = min(start for _, start, _ in positions)
            last = max(end for _, _, end in positions)
            extra = max(0, (max_tokens - 20 - (last - first + 1)) // 2)
            lo, hi = max(0, first - extra), min(len(offsets), last + 1 + extra)
            body = buyers['input_ids'][i][lo:hi]
            tail_limit = max(0, max_tokens - len(body) - 3)
            tail = context[i][:tail_limit]
            ids = [tokenizer.cls_token_id, *body, tokenizer.sep_token_id, *tail, tokenizer.sep_token_id]
            segments = [0] * (len(body) + 2) + [1] * (len(tail) + 1)
            result.append(EncodedWindow(ids, segments, [row for row, _, _ in positions],
                                        [start - lo + 1 for _, start, _ in positions],
                                        [end - lo + 1 for _, _, end in positions]))
    return result


def token_batches(items: list[EncodedWindow], budget: int):
    items = sorted(items, key=lambda row: len(row.ids))
    group = []
    for item in items:
        if group and (len(group) + 1) * len(item.ids) > budget:
            yield group
            group = []
        group.append(item)
    if group:
        yield group


def attention_mask(mask: torch.Tensor) -> torch.Tensor:
    return (mask[:, None, None, :].float() - 1) * 1e4


class FrozenEncoder(nn.Module):
    def __init__(self, backbone, count: int):
        super().__init__()
        self.embeddings = backbone.embeddings
        self.layers = nn.ModuleList(backbone.encoder.layer[:count])

    def forward(self, ids, segments, mask):
        values = self.embeddings(input_ids=ids, token_type_ids=segments)
        expanded = attention_mask(mask)
        for layer in self.layers:
            values = layer(values, attention_mask=expanded)[0]
        return values


@torch.no_grad()
def cache_windows(encoder, encoded, numeric, targets, budget: int):
    batches = []
    for windows_in_batch in token_batches(encoded, budget):
        length = max(len(row.ids) for row in windows_in_batch)
        ids = torch.zeros((len(windows_in_batch), length), dtype=torch.long)
        segments = torch.zeros_like(ids)
        mask = torch.zeros_like(ids, dtype=torch.bool)
        buyer = torch.zeros_like(mask)
        tags = torch.zeros((*ids.shape, 3))
        owners, starts, ends, rows = [], [], [], []
        for i, window in enumerate(windows_in_batch):
            size = len(window.ids)
            ids[i, :size] = torch.tensor(window.ids)
            segments[i, :size] = torch.tensor(window.segments)
            mask[i, :size] = True
            buyer[i, 1:window.segments.index(1) - 1] = True
            for row, start, end in zip(window.rows, window.starts, window.ends, strict=True):
                owners.append(i)
                starts.append(start)
                ends.append(end)
                rows.append(row)
                if targets[row, 0]:
                    tags[i, start, 0] = 1
                    tags[i, end, 1] = 1
                    tags[i, start:end + 1, 2] = 1
        rows = np.asarray(rows)
        batches.append(FrozenBatch(encoder(ids, segments, mask).to(torch.float16), mask, buyer,
                                    torch.tensor(owners), torch.tensor(starts), torch.tensor(ends), rows,
                                    torch.from_numpy(numeric[rows]), torch.from_numpy(targets[rows]), tags))
    return batches


class SpanReader(nn.Module):
    def __init__(self, layers, width: int):
        super().__init__()
        self.layers = deepcopy(nn.ModuleList(layers))
        self.boundaries = nn.Linear(width, 3)
        self.reader = nn.Sequential(nn.LayerNorm(4 * width + FEATURES), nn.Linear(4 * width + FEATURES, 176),
                                    nn.GELU(), nn.Dropout(0.18), nn.Linear(176, 2))
        self.none = nn.Linear(width, 1)

    def forward(self, batch: FrozenBatch):
        states = batch.hidden.float()
        mask = attention_mask(batch.mask)
        for layer in self.layers:
            states = layer(states, attention_mask=mask)[0]
        tags = self.boundaries(states)
        owners = batch.owners
        prefix = F.pad(states.cumsum(dim=1), (0, 0, 1, 0))
        summed = prefix[owners, batch.ends + 1] - prefix[owners, batch.starts]
        pooled = summed / (batch.ends - batch.starts + 1).unsqueeze(-1)
        values = torch.cat((states[owners, batch.starts], states[owners, batch.ends], pooled,
                            states[owners, 0], batch.numeric), dim=-1)
        predictions = self.reader(values)
        edges = tags[owners, batch.starts, 0] + tags[owners, batch.ends, 1]
        exact = predictions[:, 0] + 0.34 * edges
        return exact, predictions[:, 1], self.none(states[:, 0]).squeeze(1), tags


def reader_loss(model: SpanReader, batch: FrozenBatch) -> torch.Tensor:
    exact, intent, none, tags = model(batch)
    labels = batch.labels[:, 0]
    owner = batch.owners
    max_all = none.detach().scatter_reduce(0, owner, exact.detach(), reduce='amax', include_self=True)
    exponent = (exact - max_all[owner]).exp()
    negative = (none - max_all).exp()
    total = negative.scatter_add(0, owner, exponent)
    true = torch.zeros_like(total).scatter_add(0, owner, labels * exponent)
    group_has_price = torch.zeros_like(total).scatter_add(0, owner, labels) > 0
    likelihood = torch.where(group_has_price, true, negative).clamp_min(1e-8)
    weights = torch.zeros_like(total).scatter_reduce(0, owner, batch.labels[:, 2], reduce='amax', include_self=True)
    rank_loss = (weights * (total.log() - likelihood.log())).mean()
    point_loss = F.binary_cross_entropy_with_logits(exact - none[owner], labels, weight=batch.labels[:, 2])
    intent_loss = F.binary_cross_entropy_with_logits(intent, batch.labels[:, 1], weight=batch.labels[:, 2])
    gold_tags = batch.tags[batch.buyer]
    token_loss = F.binary_cross_entropy_with_logits(tags[batch.buyer], gold_tags,
                                                  weight=1 + 4 * gold_tags)
    return rank_loss + 0.38 * point_loss + 0.22 * intent_loss + 0.50 * token_loss


@torch.inference_mode()
def infer(model, batches, count):
    output = np.full((count, 2), -12.0, dtype=np.float32)
    model.eval()
    for batch in batches:
        exact, intent, none, _ = model(batch)
        output[batch.rows, 0] = (exact - none[batch.owners]).numpy()
        output[batch.rows, 1] = intent.numpy()
    return output


def train_span_reader(inputs: dict, checkpoint: Path, epochs: int, max_tokens: int, budget: int,
                      trainable_layers: int = 1, independent_dev: bool = True, seed: int = SEED):
    os.environ.setdefault('USE_TF', '0')
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(seed)
    torch.set_num_threads(4)
    rng = np.random.default_rng(seed)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, use_fast=True)
    backbone = AutoModel.from_pretrained(checkpoint, local_files_only=True)
    count = len(backbone.encoder.layer) - trainable_layers
    if count < 0:
        raise ValueError(f'В модели всего {len(backbone.encoder.layer)} слоёв')
    reader = SpanReader(backbone.encoder.layer[count:], backbone.config.hidden_size)
    frozen = FrozenEncoder(backbone, count).eval()
    frozen.requires_grad_(False)
    if 'fbgemm' in torch.backends.quantized.supported_engines:
        torch.backends.quantized.engine = 'fbgemm'
        frozen = torch.ao.quantization.quantize_dynamic(frozen, {nn.Linear}, dtype=torch.qint8, inplace=True)
    del backbone
    prepared = {}
    for split, source in inputs.items():
        if split == 'dev' and not independent_dev:
            continue
        start = time.perf_counter()
        excerpts, numeric, targets = windows(source)
        if split == 'fit' and not independent_dev:
            for chat, a, b in zip(source.chats, source.offsets, source.offsets[1:]):
                targets[a:b, 2] *= {'Services': 1.4, 'Realty': 1.15}.get(chat.vertical, 1.0)
        encoded = tokenize_windows(excerpts, tokenizer, max_tokens)
        prepared[split] = cache_windows(frozen, encoded, numeric, targets, budget)
        remembered = sum(len(batch.rows) for batch in prepared[split])
        print(f'{split} | {len(encoded)} сегментов | {len(prepared[split])} батчей | '
              f'{remembered}/{len(source.examples)} фрагментов | {time.perf_counter() - start:.1f} c', flush=True)
    del frozen

    optimizer = torch.optim.AdamW([{'params': reader.layers.parameters(), 'lr': 0.00012},
                                 {'params': [*reader.reader.parameters(), *reader.boundaries.parameters(),
                                             *reader.none.parameters()], 'lr': 0.0009}], weight_decay=0.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.00002)
    dev = inputs['dev']
    best_f1, state = -1.0, None
    count_fit = len(prepared['fit'])
    for epoch in range(epochs):
        reader.train()
        losses = []
        start = time.perf_counter()
        for i in rng.permutation(count_fit):
            optimizer.zero_grad(set_to_none=True)
            loss = reader_loss(reader, prepared['fit'][i])
            loss.backward()
            nn.utils.clip_grad_norm_(reader.parameters(), 2.0)
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()
        if not independent_dev:
            print(f'Эпоха {epoch + 1}/{epochs} | loss {np.mean(losses):.4f} | {time.perf_counter() - start:.1f} с', flush=True)
            continue
        logits = infer(reader, prepared['dev'], len(dev.examples))
        blended = logits[:, 0] + 0.16 * logits[:, 1]
        prices, confidence = best_prices(dev, blended)
        thresholds = choose_thresholds(dev, prices, confidence)
        f1 = evaluate(dev.chats, with_thresholds(dev, prices, confidence, thresholds))['macro_f1']
        print(f'Эпоха {epoch + 1}/{epochs} | loss {np.mean(losses):.4f} | dev {f1:.4f} | '
              f'{time.perf_counter() - start:.1f} с', flush=True)
        if f1 > best_f1:
            best_f1 = f1
            state = deepcopy(reader.state_dict())

    if state is not None:
        reader.load_state_dict(state)
    scores = {}
    for split in ('dev', 'val', 'test'):
        if split not in prepared:
            continue
        raw = infer(reader, prepared[split], len(inputs[split].examples))
        scores[split] = {'span_qa': raw[:, 0] + 0.16 * raw[:, 1], 'span_exact': raw[:, 0], 'span_offer': raw[:, 1]}
    return scores
