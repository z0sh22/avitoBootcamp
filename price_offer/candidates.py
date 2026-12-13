import re
from dataclasses import dataclass


SPACE = r'[^\S\r\n]'
NUMBER = r'[0-9]+'
REDACTED = re.compile(r'<[A-Z_]+(?:-#\d+)?>|\\u[0-9a-f]{4}|https?://\S+|www\.\S+', re.I)
DIGITS = re.compile(NUMBER)
GROUPED = re.compile(rf"[0-9]{{1,4}}(?:(?:{SPACE}*[.,:/’']{SPACE}*|{SPACE}+)[0-9]{{3}})+(?![0-9])")
DECIMAL = re.compile(rf"{NUMBER}{SPACE}*[.,’']{SPACE}*{NUMBER}")
MILLIONS = r'милл?ион(?:а|ов|у|ом|е)?|мильон(?:а|ов|у|ом|е)?|млн|мл|миль|мил|лям(?:а|ов|у|чик|он)?|лимон(?:а|ов)?|кк|м\.л|м|л'
THOUSANDS = r'тыс(?:яч(?:а|и|у|ей|ью|ам|ах|е)?|ч)?|тыщ(?:а|и|у)?|тыч|тым|тыр|тис(?:ич)?|тисяч|тсч|тч|ты|[кk]|т|[кk]ос(?:арь|аря|арей)|штук(?:а|у|и)?|ҳазор'
RUBLES = r'руб(?:л(?:ь|я|ей|ях|ями|ю|е))?|[рp]|рур|rub|рэ|лур'
CURRENCY = rf'{RUBLES}|доллар(?:ов|а|ы)?|usd|евро|eur|дирхам(?:ов|а)?'
SCALE = re.compile(rf'{SPACE}*(?:[.,]{SPACE}*)?(?P<unit>{MILLIONS}|{THOUSANDS})(?![а-яёa-z])', re.I)
MILLION = re.compile(rf'(?:{MILLIONS})$', re.I)
MONEY = re.compile(rf'{SPACE}*(?:(?:{CURRENCY})(?![а-яёa-z])|[₽$€₸])', re.I)
MONEY_PREFIX = re.compile(rf'[$€₽₸]{SPACE}*$')
ABBREVIATION = re.compile(rf'{SPACE}*[.,]?{SPACE}*(?:т[. ]?руб|тыс[. ]?р|т[. ]?р|м[. ]?р|мл[. ]?р|ток|рт|[- ]ку|ть)(?![а-яёa-z])', re.I)
RATE = re.compile(rf'{SPACE}*(?:/|за{SPACE}+|в{SPACE}+){SPACE}*(?:месяц(?:а)?|мес|сутки|час|квадрат|куб|м2|человека|\d{SPACE}+кв\.{SPACE}*м)\b', re.I)
TAIL = re.compile(rf'{SPACE}*(?:\+{SPACE}*(?:ку|коммуналка|сч[её]тчики)|\.?(?:с{SPACE}+(?:ку|ндс))|максимум|потолок|нал|ежемесячный|сот|[оo])\b', re.I)
REVERSE_SCALE = re.compile(rf'(?<!\w)(?:тыс(?:яч(?:а|и|у|ей)?)?|тыщ(?:а|и|у)?|рубля|мил){SPACE}+(?:за{SPACE}+)?$', re.I)
RANGE = re.compile(r'\s*(?:[–—-]|(?:до|или)\b)\s*', re.I)
WORD_TOKEN = re.compile(r'[а-яё]+', re.I)
WORD_GROUPS = (
    'нол|нул', 'один|одна|одну|одной|единичку', 'два|две|двух|двум', 'три|трех|трем|трёх|трём|трешку',
    'четыре|четырех|четырём|четырёх', 'пять|пяти|пятерку|пятёрку', 'шесть|шести', 'семь|семи',
    'восемь|восьми', 'девять|девяти', 'десять|десяти|десятку', 'одиннадцать', 'двенадцать',
    'тринадцать', 'четырнадцать', 'пятнадцать', 'шестнадцать', 'семнадцать', 'восемнадцать', 'девятнадцать',
)
WORDS = {word: value for value, group in enumerate(WORD_GROUPS) for word in group.split('|')}
WORDS.update({
    'двадцать': 20, 'тридцать': 30, 'сорок': 40, 'пятьдесят': 50, 'пятьсят': 50, 'полтинник': 50,
    'шестьдесят': 60, 'семьдесят': 70, 'восемьдесят': 80, 'девяносто': 90, 'сто': 100, 'ста': 100,
    'сотню': 100, 'сотку': 100, 'сотка': 100, 'двести': 200, 'двестиписят': 250, 'триста': 300,
    'трехсот': 300, 'трёхсот': 300, 'четыреста': 400, 'пятьсот': 500, 'шестьсот': 600,
    'семьсот': 700, 'восемьсот': 800, 'девятьсот': 900, 'полтора': 1.5, 'полторы': 1.5,
    'пара': 2, 'пару': 2, 'полмиллиона': 500_000, 'полтысячи': 500,
})
SPELLED_SCALE = re.compile(rf'(?:{MILLIONS}|тыс(?:яч(?:а|и|у|ей|ью|ам|ах)?)?|тыщ(?:а|и|у)?|сотен|сотни|сотня)$', re.I)


@dataclass(frozen=True, slots=True)
class Span:
    start: int
    end: int
    value: float
    kind: str

    def text(self, message: str) -> str:
        return message[self.start:self.end]


def numeric_spans(text: str, offset: int) -> list[Span]:
    spans = []
    for match in DIGITS.finditer(text):
        start = match.start()
        if len(match[0]) > 15:
            continue
        spans.append(Span(offset + start, offset + match.end(), float(match[0]), 'digits'))
        grouping = GROUPED.match(text, start)
        if grouping and len(grouping[0]) <= 24:
            value = float(''.join(DIGITS.findall(grouping[0])))
            spans.append(Span(offset + start, offset + grouping.end(), value, 'grouped'))
        decimal = DECIMAL.match(text, start)
        if decimal and len(decimal[0]) <= 18 and (not grouping or decimal.end() != grouping.end()):
            value = float(re.sub(r'[^0-9]+', '.', decimal[0]))
            spans.append(Span(offset + start, offset + decimal.end(), value, 'decimal'))
    return spans


def word_value(word: str) -> tuple[float, bool] | None:
    if word in WORDS:
        return WORDS[word], False
    if SPELLED_SCALE.fullmatch(word) and len(word) > 2:
        return (1_000_000 if MILLION.fullmatch(word) else 100 if word.startswith('сот') else 1000), True
    return None


def word_spans(text: str, offset: int) -> list[Span]:
    spans = []
    words = [(match, word_value(match[0].lower())) for match in WORD_TOKEN.finditer(text)]
    for index, (first, value) in enumerate(words):
        if value is None:
            continue
        total, partial, last_end = 0, 0, first.start()
        for match, part in words[index:index + 6]:
            if part is None or text[last_end:match.start()].strip():
                break
            number, is_scale = part
            if is_scale:
                total += (partial or 1) * number
                partial = 0
            else:
                partial += number
            last_end = match.end()
            spans.append(Span(offset + first.start(), offset + last_end, total + partial, 'words'))
    slang = re.compile(r'(?<!\w)(?:пол[ \t]+цены|лям[ \t]+чик)(?!\w)', re.I)
    spans.extend(Span(offset + m.start(), offset + m.end(), 1_000_000 if m[0].lower().startswith('лям') else 0, 'words')
                 for m in slang.finditer(text))
    return spans


def with_units(text: str, base: Span) -> list[Span]:
    variants = [base]
    scale = SCALE.match(text, base.end)
    abbreviation = ABBREVIATION.match(text, base.end)
    if scale:
        factor = 1_000_000 if MILLION.fullmatch(scale['unit']) else 1000
        variants.append(Span(base.start, scale.end(), base.value * factor, 'scale'))
    if abbreviation:
        variants.append(Span(base.start, abbreviation.end(), base.value * 1000, 'abbreviation'))

    for span in variants.copy():
        for end in (span.end, span.end + 1) if text[span.end:span.end + 1] == '.' else (span.end,):
            if end != span.end and span.kind in ('scale', 'abbreviation'):
                variants.append(Span(span.start, end, span.value, span.kind))
            currency = MONEY.match(text, end)
            if currency:
                variants.append(Span(span.start, currency.end(), span.value, 'currency'))
                if text[currency.end():currency.end() + 1] == '.':
                    variants.append(Span(span.start, currency.end() + 1, span.value, 'currency'))
    for span in variants.copy():
        rate = RATE.match(text, span.end) or TAIL.match(text, span.end)
        if rate:
            variants.append(Span(span.start, rate.end(), span.value, 'rate'))
        if span.kind in ('grouped', 'decimal') and text[span.end:span.end + 1] == '.':
            variants.append(Span(span.start, span.end + 1, span.value, span.kind))

    prefix = MONEY_PREFIX.search(text[max(0, base.start - 8):base.start])
    if prefix:
        start = max(0, base.start - 8) + prefix.start()
        variants.append(Span(start, base.end, base.value, 'currency'))
    start = max(0, base.start - 18)
    reverse = REVERSE_SCALE.search(text[start:base.start])
    if reverse:
        variants.append(Span(start + reverse.start(), base.end, base.value, 'scale'))
    return variants


def combined_spans(text: str, spans: list[Span]) -> list[Span]:
    by_start = {}
    for span in spans:
        by_start.setdefault(span.start, []).append(span)
    combined = []
    for left in spans:
        separator = RANGE.match(text, left.end)
        if separator:
            for right in by_start.get(separator.end(), []):
                combined.append(Span(left.start, right.end, max(left.value, right.value), 'range'))
        if left.kind in ('scale', 'words') and left.value >= 1_000_000:
            rest = re.match(r'[^\S\r\n.]*[.]*[^\S\r\n.]*', text[left.end:])
            if rest:
                for right in by_start.get(left.end + rest.end(), []):
                    if 0 < right.value < 1_000_000:
                        value = left.value + right.value * (1000 if right.value < 1000 else 1)
                        if left.end < right.end:
                            combined.append(Span(left.start, right.end, value, 'compound'))
    return combined


def candidates(text: str) -> list[Span]:
    parts = []
    offset = 0
    for match in REDACTED.finditer(text):
        parts.append((offset, text[offset:match.start()]))
        offset = match.end()
    parts.append((offset, text[offset:]))

    spans = []
    for offset, part in parts:
        bases = numeric_spans(part, offset) + word_spans(part, offset)
        spans.extend(span for base in bases for span in with_units(text, base))
    unique = {(span.start, span.end): span for span in spans}
    for span in combined_spans(text, list(unique.values())):
        unique.setdefault((span.start, span.end), span)
    return sorted(unique.values(), key=lambda span: (span.start, span.end))


ZERO_GROUP = re.compile(rf'(?<![\w.,])[0-9]{{1,4}}{SPACE}+[оОoO]{{3}}(?!\w)')
SHORT_GROUP = re.compile(rf'(?<![\w.,])[0-9]{{2,4}}{SPACE}+[0-9]{{2}}(?![\d.,])')
TENS = re.compile(rf'{SPACE}+десятк(?:а|ов)(?!\w)', re.I)
WEIGHT_RATE = re.compile(rf'{SPACE}*(?:\.|/){SPACE}*кг(?!\w)', re.I)


def repaired_candidates(text: str, original: list[Span] | None = None) -> list[Span]:
    spans = {(span.start, span.end): span for span in (candidates(text) if original is None else original)}
    for pattern in (ZERO_GROUP, SHORT_GROUP):
        for match in pattern.finditer(text):
            if MONEY.match(text, match.end()) is None:
                continue
            digits = ''.join(DIGITS.findall(match[0]))
            value = float(digits + '000') if pattern is ZERO_GROUP else float(digits)
            for extended in with_units(text, Span(match.start(), match.end(), value, 'grouped')):
                spans.setdefault((extended.start, extended.end), extended)
    for base in list(spans.values()):
        tens = TENS.match(text, base.end)
        if tens and base.kind in ('digits', 'words') and 1 <= base.value <= 100:
            for extended in with_units(text, Span(base.start, tens.end(), 10 * base.value, 'scale')):
                spans.setdefault((extended.start, extended.end), extended)
        rate = WEIGHT_RATE.match(text, base.end)
        if rate and base.kind == 'currency':
            spans.setdefault((base.start, rate.end()), Span(base.start, rate.end(), base.value, 'rate'))
        if base.kind in ('currency', 'scale', 'abbreviation'):
            prefix = MONEY_PREFIX.search(text[max(0, base.start - 8):base.start])
            if prefix:
                start = max(0, base.start - 8) + prefix.start()
                spans.setdefault((start, base.end), Span(start, base.end, base.value, 'currency'))
    return sorted(spans.values(), key=lambda span: (span.start, span.end))
