import json
from pathlib import Path
import pandas as pd


class CodeSearchNetLoader:
    def __init__(self, dataset_root="data/raw/python/final/jsonl"):
        self.dataset_root = Path(dataset_root)

    def load_split(self, split="train", max_samples=None):

        split_path = self.dataset_root / split

        jsonl_files = sorted(split_path.glob("*.jsonl"))

        data = []

        print(f"\nLoading {split} dataset...")

        for file in jsonl_files:

            print(f"Reading {file.name}")

            with open(file, "r", encoding="utf-8") as f:

                for line in f:

                    sample = json.loads(line)

                    data.append({
                        "code": sample["code"],
                        "summary": sample["docstring"]
                    })

                    if max_samples is not None and len(data) >= max_samples:
                        return pd.DataFrame(data)

        return pd.DataFrame(data)