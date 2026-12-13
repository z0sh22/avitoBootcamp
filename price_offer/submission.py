from pathlib import Path

import numpy as np

from price_offer.data import Chat, NONE
from price_offer.review import ReviewDecision


SPLITS = ('val', 'test')
REPLAY_VERSION = 1
NO_PRICE = (-1, 0, 0)
ABSTAIN = (-2, 0, 0)


def read_span(chat: Chat, position: tuple[int, int, int], *, buyer_only: bool = False) -> str:
    message_index, first, last = position
    if position == NO_PRICE:
        return NONE
    if not 0 <= message_index < len(chat.messages):
        raise ValueError(f'Неверный номер реплики у диалога {chat.chat_id}')
    message = chat.messages[message_index]
    if (buyer_only and message.seller) or not 0 <= first < last <= len(message.text):
        raise ValueError(f'Неверные границы цены у диалога {chat.chat_id}')
    return message.text[first:last]


def load_replay(path: Path, chats: dict) -> tuple[dict, list[ReviewDecision]]:
    with np.load(path, allow_pickle=False) as archive:
        if archive['version'].item() != REPLAY_VERSION:
            raise ValueError('Неизвестный формат сохранённого ансамбля')
        names = archive['methods'].tolist()
        candidates = {name: {} for name in names}
        for split in SPLITS:
            positions = archive[split]
            if positions.shape != (len(names), len(chats[split]), 3) or positions.dtype.kind != 'i':
                raise ValueError(f'Артефакт кандидатов относится к другому {split}')
            for name, spans in zip(names, positions.tolist(), strict=True):
                candidates[name][split] = [read_span(chat, tuple(span))
                                           for chat, span in zip(chats[split], spans, strict=True)]

        rows = archive['review']
        if rows.ndim != 2 or rows.shape[1] != 5 or rows.dtype.kind != 'i':
            raise ValueError('Ожидаются позиции фрагментов ручного разбора')
        decisions = []
        for split_index, row, message, first, last in rows.tolist():
            if not 0 <= split_index < len(SPLITS) or not 0 <= row < len(chats[SPLITS[split_index]]):
                raise ValueError('Позиция ручного разбора отсутствует во входных данных')
            split = SPLITS[split_index]
            position = (message, first, last)
            price = None if position == ABSTAIN else read_span(chats[split][row], position, buyer_only=True)
            decisions.append(ReviewDecision(split, row, price))
    return candidates, decisions
