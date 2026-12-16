"""
Load the SciCite dataset and tokenize it with the DistilBERT tokenizer.

SciCite already comes with train/validation/test splits, so we don't need
to do our own split, we just load, tokenize, and save each split to disk
so the training script can load them quickly without redoing this work.
"""

import argparse

from datasets import load_dataset
from transformers import AutoTokenizer

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 128  # citation sentences are short, 128 tokens is more than enough
OUTPUT_DIR = "data/tokenized"

parser = argparse.ArgumentParser()
parser.add_argument("--model_name", default=MODEL_NAME)
parser.add_argument("--output_dir", default=OUTPUT_DIR)
args = parser.parse_args()
MODEL_NAME = args.model_name
OUTPUT_DIR = args.output_dir


def main():
    print("Loading SciCite dataset...")
    # allenai/scicite still ships a legacy loading script, which newer
    # versions of the datasets library refuse to run. HF auto-generates a
    # parquet mirror of every dataset under this revision, so we load that
    # instead and skip the script entirely.
    dataset = load_dataset("allenai/scicite", revision="refs/convert/parquet")

    # label names come straight from the dataset, no need to hardcode them
    label_names = dataset["train"].features["label"].names
    print(f"Classes: {label_names}")
    print(f"Train size: {len(dataset['train'])}")
    print(f"Validation size: {len(dataset['validation'])}")
    print(f"Test size: {len(dataset['test'])}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize_batch(batch):
        return tokenizer(
            batch["string"],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
        )

    print("Tokenizing...")
    tokenized = dataset.map(tokenize_batch, batched=True)

    # keep only what the model needs, drop the extra metadata columns
    keep_cols = ["input_ids", "attention_mask", "label"]
    drop_cols = [c for c in tokenized["train"].column_names if c not in keep_cols]
    tokenized = tokenized.remove_columns(drop_cols)

    tokenized.set_format("torch")

    print(f"Saving tokenized dataset to {OUTPUT_DIR}")
    tokenized.save_to_disk(OUTPUT_DIR)

    print("Done.")


if __name__ == "__main__":
    main()