import pickle

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from src.config import *


class CodeTokenizer:

    def __init__(self):

        self.code_tokenizer = Tokenizer(
            num_words=CODE_VOCAB_SIZE,
            oov_token="<UNK>"
        )

        self.summary_tokenizer = Tokenizer(
            num_words=SUMMARY_VOCAB_SIZE,
            oov_token="<UNK>"
        )

    def fit(self, code_texts, summary_texts):

        print("Fitting code tokenizer...")
        self.code_tokenizer.fit_on_texts(code_texts)

        print("Fitting summary tokenizer...")
        self.summary_tokenizer.fit_on_texts(summary_texts)

    def transform(self, code_texts, summary_texts):

        code_sequences = self.code_tokenizer.texts_to_sequences(code_texts)

        summary_sequences = self.summary_tokenizer.texts_to_sequences(summary_texts)

        code_sequences = pad_sequences(
            code_sequences,
            maxlen=MAX_CODE_LENGTH,
            padding="post",
            truncating="post"
        )

        summary_sequences = pad_sequences(
            summary_sequences,
            maxlen=MAX_SUMMARY_LENGTH,
            padding="post",
            truncating="post"
        )

        return code_sequences, summary_sequences

    def save(self):

        with open("models/code_tokenizer.pkl", "wb") as f:
            pickle.dump(self.code_tokenizer, f)

        with open("models/summary_tokenizer.pkl", "wb") as f:
            pickle.dump(self.summary_tokenizer, f)

        print("Tokenizers saved.")