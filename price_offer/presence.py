from collections import Counter

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer

from price_offer.advanced import morphology
from price_offer.data import NONE
from price_offer.features import cue_flags, masked
from price_offer.model import Inputs, TextModel


def dialogue_views(inputs: Inputs) -> tuple[list[str], list[str], list[dict]]:
    buyers, contexts, features = [], [], []
    for chat, start, end in zip(inputs.chats, inputs.offsets, inputs.offsets[1:]):
        candidate_messages = Counter(example.message_index for example in inputs.examples[start:end])
        words = [f'vertical:{chat.vertical}']
        numeric = {'vertical': chat.vertical, 'messages': len(chat.messages), 'candidates': end - start,
                   'messages_with_amount': len(candidate_messages)}
        numbered = []
        buyer_messages = []
        for index, message in enumerate(chat.messages):
            role = 'seller' if message.seller else 'buyer'
            if not message.seller:
                buyer_messages.append(masked(message.text)[:240])
            if index in candidate_messages:
                numbered.append(masked(message.text)[:260])
                words.extend(morphology(message.text[:260], 'amount_buyer'))
            elif index and index - 1 in candidate_messages:
                words.extend(morphology(message.text[:140], 'after_' + role))
            elif index + 1 in candidate_messages:
                words.extend(morphology(message.text[-140:], 'before_' + role))
            elif index < 3 or index >= len(chat.messages) - 2:
                words.extend(morphology(message.text[:140], role))

        buyer = ' zturnz '.join(numbered[:3] + numbered[3:][-2:])
        buyer = buyer or ' zturnz '.join(buyer_messages[:2] + buyer_messages[2:][-1:])
        numeric.update(cue_flags(buyer))
        buyers.append(buyer or ' zemptyz ')
        contexts.append(' '.join(words))
        features.append(numeric)
    return buyers, contexts, features


class PresenceModel:
    def __init__(self):
        self.chars = TfidfVectorizer(analyzer='char', ngram_range=(2, 5), max_features=80_000,
                                    min_df=3, sublinear_tf=True, dtype=np.float32)
        self.words = TfidfVectorizer(tokenizer=str.split, token_pattern=None, max_features=110_000,
                                    min_df=3, sublinear_tf=True, dtype=np.float32)
        self.auxiliary = DictVectorizer(dtype=np.float32)

    def matrix(self, inputs: Inputs, fit: bool):
        buyers, contexts, numeric = dialogue_views(inputs)
        transforms = [component.fit_transform if fit else component.transform
                      for component in (self.chars, self.words, self.auxiliary)]
        return hstack((transforms[0](buyers), transforms[1](contexts), 0.1 * transforms[2](numeric)), format='csr')

    def fit(self, inputs: Inputs) -> None:
        self.model = TextModel.fit_linear(self.matrix(inputs, fit=True),
                                          np.asarray([chat.target != NONE for chat in inputs.chats]))

    def predict(self, inputs: Inputs) -> dict[str, np.ndarray]:
        logits = self.model.decision_function(self.matrix(inputs, fit=False))
        return {'chat_prior': np.repeat(logits, np.diff(inputs.offsets))}
