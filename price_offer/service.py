import re

from price_offer.model import Inputs


CUES = {key: re.compile(pattern, re.I) for key, pattern in {
    'b_sale': r'хоч[уешьем]+ продать|за\s+\S+\s+отдам\b|(?:^|\W)продам\b|купите у меня|готов отдать|решил продать|за сколько купите|стоит на мо[её]м уч[её]те',
    'b_sale_offer': r'выкупите|скупаете|выкупаете|выкупа|примете|сдать в ломбард|за сколько возьм[её]те|готов сдать|забер[её]те|сколько дадите',
    's_buys': r'выкупаем|скупаем|взять у вас|выкупить|находимся по адресу|сколько хотите|сумма за ваш|ваша желаемая цен|могу забрать|заберу|отдадите|вас выкуп',
    'b_competitor': r'предложили|другие|наш[её]л дешевле|нашла дешевле|у других|цен[ауы] в рынке|там дешевле|подешевле|у конкур|предлагают\s+за',
    'b_quantity': r'пробег|какой год|года|вес|сколько (?:штук|комнат|гостей)|площадь|расстояние|сколько километр|длина|ширина|высота',
    'b_quote': r'по прайсу|в прайсе|вы написали|за .* это окончательная|указано|в объявлении|у вас цена',
    'b_closed': r'уже (?:купил|взял|наш[её]л|нашли|внес|вн[её]с|заказал|договор|оплатил|отдал)|продана|продал за',
    'b_offer': r'готов[аы]? (?:купить|заплатить|дать|предложить)|за (?:\S+ )?(?:заберу|выкуплю|договоримся)|могу (?:купить|заплатить|дать|предложить)|на что расчитыва|мне по карману|цена готов[аы]?',
    's_budget': r'какой бюджет|сумму рассчитыва|сумму расчитыва|сколько готовы платить|бюджет хотели|на какую цену',
    's_quantity': r'какой пробег|пробега сколько|размер|площадь|диаметр|сколько (?:километров|гостей|пассажиров|комнат|людей)',
    'b_budget': r'бюджет|укладыва|уложиться|рассчитыва|расчитыва|не больше|не более|потолок|на руках|только есть|тысяч[а-я]* (?:верх|макс)',
    'b_terms': r'бюджет на услугу|по ответам клиента|адрес объекта|под ключ|сколько будет стоит|сколько будет по цене|сколько возьм',
}.items()}


def add_service_context(inputs: Inputs) -> None:
    for chat, start, end in zip(inputs.chats, inputs.offsets, inputs.offsets[1:]):
        if start == end:
            continue
        hits = {key: [(key.startswith('s_') == message.seller and bool(pattern.search(message.text)))
                      for message in chat.messages] for key, pattern in CUES.items()}
        whole = {f'special_{key}_any': any(found) for key, found in hits.items()}
        whole['special_buyout'] = (any(hits['s_buys']) and any(hits['b_sale'])) or any(hits['b_sale_offer'])
        whole['special_user_request'] = any(hits['b_terms'])
        for example in inputs.examples[start:end]:
            index = example.message_index
            phrase = chat.messages[index].text[max(0, example.span.start - 55):example.span.end + 55]
            example.numeric.update(whole)
            for key, found in hits.items():
                example.numeric[f'special_{key}_prev'] = any(found[max(0, index - 3):index])
                example.numeric[f'special_{key}_after'] = any(found[index + 1:index + 4])
                if key.startswith('b_'):
                    example.numeric[f'special_{key}_anchor'] = bool(CUES[key].search(phrase))
