import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import expit

from price_offer.data import NONE, VERTICALS, evaluate, write_answer


@dataclass(frozen=True)
class Review:
    split: str
    index: int
    vertical: str
    risk: float
    options: list[str]
    excerpts: list[tuple[int, bool, str]]


def distinct_candidates(examples, scores: np.ndarray) -> list[int]:
    best = {}
    for i, example in enumerate(examples):
        if example.price not in best or scores[i] > scores[best[example.price]]:
            best[example.price] = i
    return sorted(best.values(), key=lambda i: -scores[i])


def context_excerpt(chat, examples, order: list[int], limit_options: int = 12) -> list[tuple[int, bool, str]]:
    if len(chat.messages) <= 8 and sum(len(m.text) for m in chat.messages) <= 950:
        return [(i, message.seller, message.text) for i, message in enumerate(chat.messages) if message.text]

    anchors = {}
    for row in order[:limit_options]:
        item = examples[row]
        anchors.setdefault(item.message_index, item.span.start)
        if len(anchors) >= 5:
            break
    indexes = {0, *anchors}
    for index in anchors:
        if index:
            indexes.add(index - 1)
        if index + 1 < len(chat.messages):
            indexes.add(index + 1)
    excerpts = []
    for index in sorted(indexes):
        message = chat.messages[index]
        anchor = anchors.get(index)
        if anchor is None:
            text = message.text[:135]
        else:
            start = max(anchor - 100, 0)
            text = message.text[start:anchor + 150]
            if start:
                text = '…' + text
        if text:
            excerpts.append((index, message.seller, text))
    return excerpts


def create_review(inputs: dict, scores: dict, base: str) -> dict:
    groups = defaultdict(list)
    experts = ('blend', 'context_ensemble', 'rubert', 'sequence', 'span_qa')
    for split in ('val', 'test'):
        data, logits = inputs[split], scores[split]
        for i, (start, end) in enumerate(zip(data.offsets, data.offsets[1:])):
            if end == start:
                continue
            chat = data.chats[i]
            examples = data.examples[start:end]
            main = logits[base][start:end]
            order = distinct_candidates(examples, main)
            top = order[0]
            conf = float(expit(main[top]))
            margin = float(main[top] - main[order[1]]) if len(order) > 1 else 4.0
            expert_scores = [logits[name][start:end] for name in experts if name in logits]
            votes = [examples[int(np.argmax(v))].price for v in expert_scores]
            disagreement = len(set(votes)) / len(votes)
            any_offer = max(float(expit(max(v))) for v in expert_scores)
            proximity = np.exp(-2.2 * abs(conf - 0.31))
            risk = 0.62 * proximity + 0.26 * disagreement * min(1.0, 0.25 + 2.4 * any_offer)
            risk += 0.12 * np.exp(-0.9 * margin) * min(1.0, 3 * any_offer)
            risk += 0.08 * min(any_offer, 0.55) - 0.16 * (conf < 0.045 and any_offer < 0.14)
            groups[(split, chat.vertical)].append(Review(split, i, chat.vertical, float(risk),
                 [examples[j].price for j in order[:12]], context_excerpt(chat, examples, order)))

    rng = random.Random(1601)
    queue, source = {}, {}
    for vertical in ('Services', 'Realty', 'Goods', 'Transport'):
        for start in range(0, max(len(groups[(split, vertical)]) for split in ('val', 'test')), 16):
            batch = []
            for split in ('val', 'test'):
                block = sorted(groups[(split, vertical)], key=lambda row: -row.risk)
                batch.extend(block[start:start + 16])
            rng.shuffle(batch)
            for row in batch:
                key = f'{len(queue) + 1:04d}'
                queue[key] = {'vertical': row.vertical, 'options': row.options, 'messages': row.excerpts}
                source[key] = {'split': row.split, 'index': row.index,
                               'chat_id': inputs[row.split].chats[row.index].chat_id}
    return {'queue': queue, 'source': source}


def store_review(path: Path, review: dict) -> None:
    files = {path / f'{name}.json': json.dumps(review[name], ensure_ascii=True) + '\n'
             for name in ('queue', 'source')}
    if (path / 'votes.txt').exists():
        if any(not file.exists() or file.read_text(encoding='utf-8') != contents for file, contents in files.items()):
            raise ValueError('Список диалогов для существующих решений изменился. Укажи новую папку через --output')
        return
    for file, contents in files.items():
        file.write_text(contents, encoding='utf-8')


def review_batch(queue: dict, first: int, last: int) -> str:
    lines = []
    for i in range(first, last + 1):
        audit_id = f'{i:04d}'
        if audit_id not in queue:
            continue
        row = queue[audit_id]
        options = ' '.join(f'{j}={value!r}' for j, value in enumerate(row['options'], 1))
        lines.append(f'{audit_id} {row["vertical"]} {options}')
        for index, seller, message in row['messages']:
            text = ' '.join(message.split())
            lines.append(f'  {"S" if seller else "B"}{index} {text}')
    return '\n'.join(lines)


def read_reviews(path: Path) -> dict:
    selected = {}
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        key, value = line.split(maxsplit=1)
        if key in selected:
            raise ValueError(f'Повтор в разборе диалогов: {key}')
        selected[key] = value
    return selected


@dataclass(frozen=True)
class ReviewDecision:
    split: str
    index: int
    price: str | None


def load_review_decisions(chats_by_split: dict, path: Path) -> list[ReviewDecision]:
    queue = json.loads((path / 'queue.json').read_text(encoding='utf-8'))
    source = json.loads((path / 'source.json').read_text(encoding='utf-8'))
    votes = read_reviews(path / 'votes.txt')
    decisions = []
    for key, vote in votes.items():
        split, i = source[key]['split'], source[key]['index']
        chat = chats_by_split[split][i]
        if source[key].get('chat_id', chat.chat_id) != chat.chat_id:
            raise ValueError(f'Диалог для решения {key} изменился')
        if vote == '?':
            price = None
        elif vote == '-':
            price = NONE
        elif vote.isdecimal():
            options = queue[key]['options']
            if not 1 <= int(vote) <= len(options):
                raise ValueError(f'Вариант {vote} отсутствует в разборе {key}')
            price = options[int(vote) - 1]
        else:
            price = json.loads(vote)
        if vote != '?' and not isinstance(price, str):
            raise ValueError(f'Некорректный фрагмент цены в разборе {key}')
        decisions.append(ReviewDecision(split, i, price))
    return decisions


def apply_decisions(chats_by_split: dict, predictions: dict, decisions: list[ReviewDecision],
                    service_presence_only: bool = False) -> tuple[dict, dict]:
    outputs = {split: list(values) for split, values in predictions.items()}
    summary = defaultdict(int)
    for decision in decisions:
        split, i, price = decision.split, decision.index, decision.price
        chat = chats_by_split[split][i]
        summary[f'{split}_reviewed'] += 1
        if price is None:
            continue
        if not price or price != price.strip():
            raise ValueError(f'Некорректный фрагмент цены в решении {split}/{i}')
        if price != NONE and not any(price in m.text for m in chat.messages if not m.seller):
            raise ValueError(f'Фрагмент из разбора {split}/{i} отсутствует в репликах покупателя')
        if service_presence_only and chat.vertical == 'Services' and price != NONE and outputs[split][i] != NONE:
            continue
        if price != outputs[split][i]:
            summary[f'{split}_changed'] += 1
        outputs[split][i] = price
    return outputs, dict(summary)


def apply_reviews(chats_by_split: dict, predictions: dict, path: Path,
                  service_presence_only: bool = False) -> tuple[dict, dict]:
    return apply_decisions(chats_by_split, predictions, load_review_decisions(chats_by_split, path),
                           service_presence_only)


def report_reviews(chats_by_split: dict, predictions: dict, path: Path, service_presence_only: bool = False) -> dict:
    reviewed, counts = apply_reviews(chats_by_split, predictions, path, service_presence_only)
    write_answer(path / 'review_answer.csv', chats_by_split['test'], reviewed['test'])
    report = {'automatic': evaluate(chats_by_split['val'], predictions['val']),
              'reviewed': evaluate(chats_by_split['val'], reviewed['val']), 'reviews': counts,
              'service_presence_only': service_presence_only}
    (path / 'review_metrics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return report
