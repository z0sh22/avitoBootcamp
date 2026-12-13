import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from price_offer.candidates import DIGITS, REDACTED, RANGE, Span, candidates
from price_offer.data import Chat, NONE


CUES = {
    'offer': r'предлага|предлож|готов|забер|забир|куплю|купил|взял|возьм|оплач|оплат|запла|решим',
    'deal': r'договор|сговор|уступ|отдад|отда[юм]|продад|продал|продаж|устро|рассмотр|интересу|рассматри',
    'price': r'цен[ауеыыой]|стоимост|стоит|рубл|\bцен\b|\bпо деньгам\b',
    'budget': r'бюджет|максимум|потолок|\bлимит|не более|не больше|на руках|располага|улож|рассчиты|расчиты|есть только|только есть|больше нет|потян|по карману|в наличии',
    'bargain': r'торг|скид|скин|крайн|последн|миним|дешев|подешев|сниз|подвин|двига|сброс',
    'shipping': r'достав|пересыл|отправк|почт[ауыо]',
    'extra': r'допла|доплат|разниц|обмен|в зач[её]т|без доп|сверху|накину|добавлю',
    'rent': r'аренд|сним|снять|сдам|сдад|месяц|сутки|коммунал|залог|депозит|комисси',
    'reference': r'объявлен|указа|\bвидел[аи]?\b|у других|на сайте|\bрынк|\bза сколько|сколько сто|у вас цена',
    'refusal': r'не интересно|неинтересно|не рассматрива|не обсужда|без торга|\bнет\b|маловато|мало\.\s*$|не устра|не готов|далеко',
    'accept': r'\bда\b|хорошо|договорил|соглас|устраива|приезжа|забирай|по рукам',
    'too_much': r'дорого|дороговато|не потян|такую цену|не стоит|безум',
    'quantity': r'\bшт\b|штук|штуки|градус|вес|\bгб\b|gb\b|\bкг\b|\bмм\b|\bсм\b|квадрат|км\b|размер|уров',
    'date': r'час[а-я]*\b|год[ауеы]?\b|лет\b|\bзавтра\b|минут|пробег|сегодн|врем[яе]',
    'pay': r'налич|нал\b|карта|кредит|ипотек|деньг|рассрочк|сумм|плат[иея]',
}
CUES = {key: re.compile(value, re.I) for key, value in CUES.items()}
TOKENS = re.compile(r'[а-яa-z]+|[0-9]+|[^\w\s]', re.I)
PUNCT = re.compile(r'[.!?;\n]')
OPENING = re.compile(r'\b(?:здравствуйте|привет|добрый день|доброе утро|добрый вечер|доброй ночи)\b[\s!,.]*', re.I)
KIND = re.compile(r'[а-яa-z]+|[₽$€₸]|[^\w\s]', re.I)


@dataclass(slots=True)
class Example:
    price: str
    message_index: int
    span: Span
    numeric: dict
    local: str
    words: str
    label: bool


def normalized(text: str) -> str:
    text = REDACTED.sub(' тег ', text.lower().replace('ё', 'е'))
    return ' '.join(text.split())


def masked(text: str) -> str:
    return DIGITS.sub('0', normalized(text))


def cue_flags(text: str) -> dict:
    return {name: bool(pattern.search(text)) for name, pattern in CUES.items()}


def tokens(text: str) -> list[str]:
    return TOKENS.findall(masked(text))


def contextual_tokens(left: str, right: str, previous: str, following: str, buyer: str, seller: str) -> str:
    terms = []
    for name, part in [('left', left), ('right', right), ('prev', previous), ('next', following),
                       ('buyer', buyer), ('seller', seller)]:
        words = tokens(part)
        terms.extend(f'{name}:{word}' for word in words)
        terms.extend(f'{name}:{a}_{b}' for a, b in zip(words, words[1:]))
        if name == 'left':
            words = words[::-1]
        if name in ('left', 'right'):
            terms.extend(f'{name}{i}:{word}' for i, word in enumerate(words[:4]))
            terms.extend(f'{name}{i}:{a}_{b}' for i, (a, b) in enumerate(zip(words[:4], words[1:4])))
    return ' '.join(terms)


def magnitude(value: float) -> float:
    return math.log10(value + 1)


def surrounding(text: str, span: Span) -> tuple[str, str, str, str]:
    left = text[max(0, span.start - 110):span.start]
    right = text[span.end:span.end + 110]
    left_clause = PUNCT.split(left)[-1]
    right_clause = PUNCT.split(right)[0]
    return left, right, left_clause, right_clause


def seller_features(spans: list[Span], value: float, prefix: str) -> dict:
    values = {s.value for s in spans if s.value > 0}
    offsets = [(magnitude(other) - magnitude(value)) for other in values]
    distance = min(offsets, key=lambda x: (abs(x), x)) if offsets else 0.0
    scaled = min((abs(offset - round(offset / 3) * 3) for offset in offsets), default=3.0)
    return {
        f'{prefix}_amounts': len(values), f'{prefix}_same': value in values,
        f'{prefix}_distance': distance, f'{prefix}_scale_distance': scaled,
    }


def price_examples(chat: Chat, generate=candidates) -> list[Example]:
    messages = chat.messages
    if not messages:
        return []
    spans = [generate(message.text) for message in messages]
    seller_indexes = [i for i, message in enumerate(messages) if message.seller]
    buyer_indexes = [i for i, message in enumerate(messages) if not message.seller]
    buyer_spans = [(i, s) for i in buyer_indexes for s in spans[i]]
    if not buyer_spans:
        return []

    normalized_texts = [normalized(message.text) for message in messages]
    seller_text = ' '.join(normalized_texts[i][:120] for i in seller_indexes[:2])
    buyer_text = ' '.join(normalized_texts[i][:120] for i in buyer_indexes[:2])
    all_seller_spans = [span for i in seller_indexes for span in spans[i]]
    amount_count = Counter(s.text(messages[i].text) for i, s in buyer_spans)
    value_count = Counter(s.value for _, s in buyer_spans)
    buyer_values = sorted(value_count)
    value_rank = {value: index for index, value in enumerate(buyer_values)}
    source_count = Counter(normalized_texts)
    first_seller = seller_indexes[0] if seller_indexes else len(messages)
    first_buyer = buyer_indexes[0]
    chat_features = {
        'vertical': chat.vertical, 'messages': len(messages), 'buyer_messages': len(buyer_indexes),
        'seller_messages': len(seller_indexes), 'chat_spans': len(buyer_spans),
        'chat_amounts': len(amount_count), 'chat_messages_with_spans': sum(bool(spans[i]) for i in buyer_indexes),
    }
    chat_features.update({f'buyer_{name}': value for name, value in cue_flags(buyer_text).items()})
    chat_features.update({f'seller_{name}': value for name, value in cue_flags(seller_text).items()})

    examples = []
    for i, span in buyer_spans:
        text = messages[i].text
        price = span.text(text)
        previous_seller = next((j for j in reversed(seller_indexes) if j < i), None)
        next_seller = next((j for j in seller_indexes if j > i), None)
        previous = normalized_texts[i - 1][-160:] if i else ''
        following = normalized_texts[i + 1][:160] if i + 1 < len(messages) else ''
        seller_before = normalized_texts[previous_seller][-200:] if previous_seller is not None else ''
        seller_after = normalized_texts[next_seller][:200] if next_seller is not None else ''
        left, right, left_clause, right_clause = surrounding(text, span)
        cleaned_left = OPENING.sub('', normalized(left)).strip(' ,.!?:;()')
        cleaned_right = normalized(right).strip(' ,.!?:;()')
        local_text = f'{masked(left[-72:])} zpricez {masked(right[:72])}'
        words = contextual_tokens(left[-72:], right[:72], previous[-88:], following[:88], buyer_text, seller_text)
        kind = ' '.join(KIND.findall(price.lower().replace('ё', 'е')))
        message_spans = spans[i]
        value = span.value
        features = chat_features | {
            'kind': span.kind, 'unit': kind[:32], 'price_chars': len(price), 'price_tokens': len(price.split()),
            'price_digits': sum(char.isdecimal() for char in price), 'price_spaces': sum(char.isspace() for char in price),
            'value': magnitude(value), 'value_zeroes': len(str(int(value))) - len(str(int(value)).rstrip('0')),
            'value_rank': value_rank[value], 'value_rank_relative': value_rank[value] / max(1, len(buyer_values) - 1),
            'value_under_max': magnitude(buyer_values[-1]) - magnitude(value), 'value_over_min': magnitude(value) - magnitude(buyer_values[0]),
            'value_count': value_count[value], 'raw_count': amount_count[price],
            'before_seller': i < first_seller, 'at_first_buyer': i == first_buyer,
            'position': i, 'position_end': len(messages) - i - 1, 'position_fraction': i / len(messages),
            'previous_seller_distance': i - previous_seller if previous_seller is not None else -1,
            'next_seller_distance': next_seller - i if next_seller is not None else -1,
            'message_chars': len(text), 'message_spans': len(message_spans), 'repeat_message': source_count[normalized_texts[i]],
            'left_chars': span.start, 'right_chars': len(text) - span.end,
            'left_words': len(cleaned_left.split()), 'right_words': len(cleaned_right.split()),
            'left_empty': not cleaned_left, 'right_empty': not cleaned_right,
            'attached_left': bool(left and left[-1].isalnum()), 'attached_right': bool(right and right[0].isalnum()),
            'terminal_dot': price.endswith('.'), 'left_question': '?' in left, 'right_question': '?' in right,
            'right_separate': bool(right and right[0] in ',.!?;\n'), 'left_separate': not left_clause.strip(),
            'left_glued_digit': bool(left and left[-1].isdigit()), 'right_glued_digit': bool(right and right[0].isdigit()),
            'left_range': bool(re.search(r'\d\s*(?:[—–-]|\bдо|\bили)\s*$', left, re.I)),
            'right_range': bool(RANGE.match(right)),
            'starts_from': bool(re.search(r'\bот\s*$', left, re.I)),
            'starts_to': bool(re.search(r'\bдо\s*$', left, re.I)),
            'longer_same_start': sum(s.start == span.start and s.end > span.end for s in message_spans),
            'longer_same_end': sum(s.end == span.end and s.start < span.start for s in message_spans),
            'has_overlapping': sum(s.start < span.end and s.end > span.start for s in message_spans) - 1,
            'is_seller_turn_prev': i > 0 and messages[i - 1].seller,
            'is_seller_turn_next': i + 1 < len(messages) and messages[i + 1].seller,
        }
        for prefix, snippet in [('left', left_clause), ('right', right_clause), ('near', f'{left[-40:]} {right[:40]}'),
                                ('prev', seller_before), ('next', seller_after)]:
            features.update({f'{prefix}_{name}': hit for name, hit in cue_flags(snippet).items()})
        if previous_seller is not None:
            features.update(seller_features(spans[previous_seller], value, 'prev'))
        if next_seller is not None:
            features.update(seller_features(spans[next_seller], value, 'next'))
        features.update(seller_features(all_seller_spans, value, 'all_seller'))
        examples.append(Example(price, i, span, features, local_text, words, price == chat.target != NONE))
    return examples


def prepare(chats: list[Chat], generate=candidates) -> tuple[list[Example], np.ndarray]:
    rows = []
    offsets = [0]
    for chat in chats:
        rows.extend(price_examples(chat, generate))
        offsets.append(len(rows))
    return rows, np.asarray(offsets)
