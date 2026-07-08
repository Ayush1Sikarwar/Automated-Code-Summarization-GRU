import os

from src.data_loader import CodeSearchNetLoader
from src.preprocess import DataPreprocessor
from src.tokenizer import CodeTokenizer

os.makedirs("models", exist_ok=True)

loader = CodeSearchNetLoader()

df = loader.load_split(
    split="train",
    max_samples=5000
)

preprocessor = DataPreprocessor()

df = preprocessor.preprocess_dataframe(df)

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

print("Code shape :", code_seq.shape)

print("Summary shape :", summary_seq.shape)

print()

print(code_seq[0])

print()

print(summary_seq[0])