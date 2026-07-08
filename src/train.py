import os

from src.data_loader import CodeSearchNetLoader
from src.preprocess import DataPreprocessor
from src.tokenizer import CodeTokenizer

from src.config import *


def train_model():

    os.makedirs("models", exist_ok=True)

    print("=" * 60)
    print("Loading Dataset")
    print("=" * 60)

    loader = CodeSearchNetLoader()

    df = loader.load_split(
        split="train",
        max_samples=MAX_SAMPLES
    )

    print("\nDataset Shape :", df.shape)

    print("=" * 60)
    print("Preprocessing")
    print("=" * 60)

    preprocessor = DataPreprocessor()

    df = preprocessor.preprocess_dataframe(df)

    print("\nDataset Shape :", df.shape)

    print("=" * 60)
    print("Tokenization")
    print("=" * 60)

    tokenizer = CodeTokenizer()

    tokenizer.fit(
        df["code"],
        df["summary"]
    )

    code_seq, summary_seq = tokenizer.transform(
        df["code"],
        df["summary"]
    )

    tokenizer.save()

    print()

    print("Code Shape :", code_seq.shape)
    print("Summary Shape :", summary_seq.shape)

    print("\nTraining pipeline completed.")