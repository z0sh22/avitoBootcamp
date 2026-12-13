import re

from price_offer.candidates import candidates
from price_offer.data import Chat, NONE


DISCOUNT = re.compile(r'(?:скидк\w*|сброс\w*|скин\w*|уступ\w*|снизи\w*|торг)\s+(?:в\s+|на\s+|в\s+размере\s+|всего\s+)?$', re.I)
EXCHANGE = re.compile(r'обмен\w*|бартер\w*|трейд.?ин|доплат\w*', re.I)
EXTRA_LEFT = re.compile(r'(?:доплат\w*|добавлю|сверху|разниц\w*|первый\s+взнос|первоначал\w+\s+взнос)\s*(?:в\s+|на\s+|по\s+)?$', re.I)
EXTRA_RIGHT = re.compile(r'^\s*[,.-]?\s*(?:доплат\w*|сверху|первый\s+взнос|первоначал\w+\s+взнос|скидк\w*)\b', re.I)
REJECT_RIGHT = re.compile(r'^\s*[,.-]?\s*(?:это\s+)?(?:не\s+(?:готов\w*|устраива\w*|интерес\w*|осил\w*|потян\w*)|дорого\b|дороговато\b|не\s+мой\s+бюджет)', re.I)
REJECT_LEFT = re.compile(r'(?:не\s+готов\w*|не\s+потян\w*|не\s+осил\w*|не\s+могу\s+позволить)(?:\s+\w+){0,3}\s+(?:за\s+)?$', re.I)
MEASURE = re.compile(r'^\s*[-–—]?\s*(?:кг|кв\.?\s*м|см|мм|квт|гб|ггц|км|шт(?:ук)?|л\.с\.|тонн\w*|квадрат\w*|процент\w*|лет\b|года\b|часов\b)\b', re.I)
MENTION_POSITIVE = re.compile(r'готов\w*\s+(?:купить|запла\w*|взять|забра\w*)|предлож\w*\s+(?:цену|сумму)|готов\w*\s+предлож\w*|рассчитыва\w*\s+на|мой\s+бюджет|мой\s+максимум', re.I)
FOR = re.compile(r'\bза\s*$', re.I)
QUOTED_PRICE = re.compile(
    r'(?:в прайсе|в объявлении|на сайте)\s+(?:указано|указана|стоила|стояло|цена)\s*[:=]?\s*$'
    r'|\b(?:купил[аи]?|покупал[аи]?|свой взял|брал[аи]?|продал[аи]?)\s+за\s*$', re.I,
)
TOO_EXPENSIVE = re.compile(r'^\s*[,.-]?\s*(?:(?:было|будет|это)\s+)?(?:очень|слишком|прям)\s+дорого\b', re.I)
REPORTED_BEFORE = re.compile(
    r'\b(?:предлагали|предложили|посчитали|оценили|назвали|обещали)\s*(?:за\s+|по\s+|от\s+|цену\s+|сумму\s+)?$', re.I,
)
REPORTED_AFTER = re.compile(
    r'^\s*[,.-]?\s*(?:(?:сделать|провести|взять|отдать|купить|организовать|поставить|покрасить|установить|изготовить)\s+)?'
    r'(?:предлагали|предложили|посчитали|оценили|назвали|обещали)\b', re.I,
)
OTHER_PROVIDER = re.compile(
    r'\b(?:другие|у\s+других|они|у\s+них|конкурент\w*)\b[^.!?;\n]{0,40}'
    r'\b(?:делают|сделают|предлагают|готов[ыа]|берут|возьмут|ставят|продают)\b', re.I,
)
REPEAT_PRICE = re.compile(r'\b(?:вс[её]\s+так\s+же|по-прежнему|как\s+и\s+было|у\s+вас\s+(?:цена|стоимость))\s*[:=—–,-]?\s*$', re.I)
PRICE_CONFIRMATION = re.compile(r'^\s*[,—–.-]?\s*(?:верно|правильно|так\s+ведь|правильно\s+понимаю|остал[ао]\w*)\s*\??\s*$', re.I)
SELLER_ASKS_PRICE = re.compile(r'\b(?:ваше предложение|како[йя] (?:у вас )?бюджет|сколько (?:вы )?готов\w*|на какую сумму|что предложите)\b', re.I)
BUYER_ACCEPTS = re.compile(
    r'\b(?:готов\w*\s+(?:взять|забрать|купить|запла\w*|дать|предложить|оплатить)'
    r'|(?:могу|можем)\s+(?:купить|взять|заплатить|дать|платить|предложить|забрать)'
    r'|беру|бер[её]м|куплю|заберу|бюджет|укладыва\w*|уложиться|договоримся|устраива\w*|устроит'
    r'|соглас[её]н|согласн[аы]|оформляйте|оформляем|запишите|можно\s+записаться)\b', re.I,
)
OWN_REPORT = re.compile(
    r'\b(?:мы|я)\s+(?:(?:вам|ему|ей|сразу)\s+){0,2}(?:(?:предложил[иа]?|предлагал[иа]?)\s+)?'
    r'(?:за\s+|по\s+|цену\s+|сумму\s+)?$', re.I,
)
AGREEMENT = re.compile(r'^\s*(?:хорошо|соглас[её]н|согласн[аы]|подходит|устраивает|договорились|ок(?:ей)?|да)\b', re.I)
MONEY_FORMS = {'scale', 'abbreviation', 'currency', 'grouped', 'compound'}


def clearly_excluded(chat: Chat, price: str) -> bool:
    if price == NONE:
        return False
    found = False
    exchange = any(not m.seller and EXCHANGE.search(m.text) for m in chat.messages[:8])
    for message in chat.messages:
        if message.seller or price not in message.text:
            continue
        for span in candidates(message.text):
            if span.text(message.text) != price:
                continue
            found = True
            left = message.text[max(span.start - 66, 0):span.start]
            right = message.text[span.end:span.end + 55]
            positive = MENTION_POSITIVE.search(left[-33:])
            discount = DISCOUNT.search(left) and not re.search(r'\bдо\s*$', left, re.I)
            extra = (EXTRA_LEFT.search(left) or EXTRA_RIGHT.match(right)) and (exchange or 'взнос' in left.lower())
            rejected = REJECT_LEFT.search(left) or REJECT_RIGHT.match(right)
            measure = MEASURE.match(right) and not FOR.search(left) and not positive
            if not (discount or extra or rejected or measure):
                return False
    return found


def only_quote_or_rejection(chat: Chat, price: str) -> bool:
    if price == NONE:
        return False
    found = False
    quoted = rejected = True
    for message in chat.messages:
        if message.seller or price not in message.text:
            continue
        for span in candidates(message.text):
            if span.text(message.text) != price:
                continue
            found = True
            left = message.text[max(0, span.start - 75):span.start]
            right = message.text[span.end:span.end + 95]
            quoted &= bool(QUOTED_PRICE.search(left))
            rejected &= bool(TOO_EXPENSIVE.match(right))
            if not (quoted or rejected):
                return False
    return found


def adjust_predictions(chats: list[Chat], predictions: list[str]) -> list[str]:
    return [NONE if clearly_excluded(chat, price) else price
            for chat, price in zip(chats, predictions, strict=True)]


def only_attributed_quote(chat: Chat, price: str) -> bool:
    if price == NONE or buyer_confirms_price(chat, price):
        return False
    found = False
    for index, message in enumerate(chat.messages):
        if message.seller or price not in message.text:
            continue
        for span in candidates(message.text):
            if span.text(message.text) != price:
                continue
            found = True
            left = message.text[max(0, span.start - 78):span.start]
            right = message.text[span.end:span.end + 78]
            later = chat.messages[index + 1:index + 4]
            if BUYER_ACCEPTS.search(left + ' ' + right) or any(
                    not item.seller and BUYER_ACCEPTS.search(item.text) for item in later):
                return False
            reported = (REPORTED_BEFORE.search(left) or REPORTED_AFTER.match(right)) and not OWN_REPORT.search(left)
            confirmation = REPEAT_PRICE.search(left) and PRICE_CONFIRMATION.match(right)
            previous = chat.messages[max(0, index - 3):index]
            continuation = (message.text.strip(' \t\r\n.,!?') == price
                            and any(not item.seller and OTHER_PROVIDER.search(item.text) for item in previous)
                            and not any(item.seller and SELLER_ASKS_PRICE.search(item.text) for item in previous))
            if not (reported or confirmation or continuation):
                return False
    return found


def buyer_confirms_price(chat: Chat, price: str) -> bool:
    for index, message in enumerate(chat.messages):
        if message.seller or price not in message.text or not AGREEMENT.match(message.text):
            continue
        before = next((item for item in reversed(chat.messages[max(0, index - 3):index]) if item.seller), None)
        after = next((item for item in chat.messages[index + 1:index + 4] if item.seller), None)
        if before is None or after is None or not AGREEMENT.match(after.text):
            continue
        amounts = {span.value for span in candidates(message.text)
                   if span.kind in MONEY_FORMS and span.text(message.text) == price}
        if amounts and any(span.value in amounts and span.kind in MONEY_FORMS for span in candidates(before.text)):
            return True
    return False


def guard_price(chat: Chat, price: str) -> str:
    if price == NONE:
        return NONE
    if chat.vertical in ('Goods', 'Realty') and clearly_excluded(chat, price):
        return NONE
    if only_quote_or_rejection(chat, price) or only_attributed_quote(chat, price):
        return NONE
    return price
