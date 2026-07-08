from src.data_loader import CodeSearchNetLoader
from src.preprocess import DataPreprocessor

loader = CodeSearchNetLoader()

train_df = loader.load_split(
    split="train",
    max_samples=5000
)

print(f"\nBefore preprocessing: {train_df.shape}")

preprocessor = DataPreprocessor()

train_df = preprocessor.preprocess_dataframe(train_df)

print(f"After preprocessing: {train_df.shape}")

print("\nSample Code:\n")
print(train_df.iloc[0]["code"])

print("\nSample Summary:\n")
print(train_df.iloc[0]["summary"])