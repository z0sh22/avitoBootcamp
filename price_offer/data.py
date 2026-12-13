import csv
import io
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile


NONE = 'NONE'
VERTICALS = ('Goods', 'Transport', 'Realty', 'Services')


@dataclass(frozen=True)
class Message:
    seller: bool
    text: str


@dataclass(frozen=True)
class Chat:
    chat_id: str
    vertical: str
    messages: tuple[Message, ...]
    target: str | None


def read_chats(data: Path, split: str) -> list[Chat]:
    name = f'{split}.csv'
    if data.is_dir():
        with (data / name).open(encoding='utf-8-sig', newline='') as stream:
            return parse_chats(stream, split)
    with ZipFile(data) as archive, archive.open(name) as stream:
        with io.TextIOWrapper(stream, encoding='utf-8-sig', newline='') as decoded:
            return parse_chats(decoded, split)


def parse_chats(stream, split: str) -> list[Chat]:
    reader = csv.DictReader(stream)
    columns = {'chat_id', 'vertical', 'payload'}
    if split != 'test':
        columns.add('target')
    if not columns.issubset(reader.fieldnames or []):
        raise ValueError(f'В {split}.csv отсутствуют обязательные столбцы')

    chats = []
    seen = set()
    for row in reader:
        chat_id = row['chat_id']
        if not chat_id or (split != 'train' and chat_id in seen):
            raise ValueError(f'Некорректный chat_id в {split}.csv: {chat_id!r}')
        if row['vertical'] not in VERTICALS:
            raise ValueError(f'Неизвестная вертикаль у {chat_id}: {row["vertical"]!r}')
        seen.add(chat_id)
        messages = tuple(Message(item['side'], item['text']) for item in json.loads(row['payload']))
        chats.append(Chat(chat_id, row['vertical'], messages, row.get('target')))
    return chats


def clean_train(chats: list[Chat]) -> list[Chat]:
    by_id = {}
    conflicting = set()
    for chat in chats:
        first = by_id.setdefault(chat.chat_id, chat)
        if first != chat:
            conflicting.add(chat.chat_id)
    return [chat for chat_id, chat in by_id.items() if chat_id not in conflicting]


def check_answer(path: Path, chats: list[Chat]) -> None:
    by_id = {chat.chat_id: chat for chat in chats}
    seen = set()
    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream)
        if next(reader, None) != ['chat_id', 'target_price']:
            raise ValueError('Ожидается заголовок chat_id,target_price')
        for line, row in enumerate(reader, 2):
            if len(row) != 2 or not row[1] or row[1] != row[1].strip():
                raise ValueError(f'Некорректное поле в строке {line} файла answer.csv')
            chat_id, price = row
            if chat_id in seen or chat_id not in by_id:
                raise ValueError(f'Лишний или повторный chat_id: {chat_id!r}')
            seen.add(chat_id)
            if price != NONE and not any(price in m.text for m in by_id[chat_id].messages if not m.seller):
                raise ValueError(f'Цена для {chat_id} отсутствует в сообщениях покупателя')
    if seen != by_id.keys():
        raise ValueError(f'В answer.csv пропущено диалогов: {len(by_id.keys() - seen)}')


def write_answer(path: Path, chats: list[Chat], predictions: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile('w', encoding='utf-8', newline='', dir=path.parent, suffix='.tmp', delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            writer = csv.writer(stream, lineterminator='\n')
            writer.writerow(['chat_id', 'target_price'])
            writer.writerows((chat.chat_id, price) for chat, price in zip(chats, predictions, strict=True))
        check_answer(temporary, chats)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def evaluate(chats: list[Chat], predictions: list[str]) -> dict:
    counts = {vertical: {'P': 0, 'T': 0, 'C': 0} for vertical in VERTICALS}
    for chat, prediction in zip(chats, predictions, strict=True):
        if chat.target is None:
            raise ValueError('Для подсчёта F1 нужны эталонные ответы')
        count = counts[chat.vertical]
        count['P'] += int(prediction != NONE)
        count['T'] += int(chat.target != NONE)
        count['C'] += int(prediction == chat.target != NONE)
    for count in counts.values():
        denominator = count['P'] + count['T']
        count['f1'] = 2 * count['C'] / denominator if denominator else 0.0
    return {'macro_f1': sum(count['f1'] for count in counts.values()) / len(VERTICALS), 'verticals': counts}
