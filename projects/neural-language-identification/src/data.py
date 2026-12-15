"""Dataset loading, leakage-safe character vocabulary, and tensor encoding."""
from __future__ import annotations
import re
from collections import Counter
from typing import Iterable
import torch
from datasets import load_dataset
from sklearn.model_selection import train_test_split

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"

def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().lower()

def load_texts_and_labels(dataset_name: str, dataset_revision: str | None = None):
    dataset = load_dataset(dataset_name, revision=dataset_revision)
    split_name = "train" if "train" in dataset else next(iter(dataset.keys()))
    split = dataset[split_name]
    frame = split.to_pandas()
    text_col = "text" if "text" in frame else None
    label_col = next((c for c in ("labels", "label", "language") if c in frame), None)
    if text_col is None or label_col is None:
        raise ValueError(f"Expected text and label columns; found {list(frame.columns)}")
    feature = split.features[label_col]
    frame = frame[[text_col, label_col]].dropna()
    texts = [normalize_text(x) for x in frame[text_col].tolist()]
    raw_labels = frame[label_col].tolist()
    labels = [feature.int2str(int(x)) for x in raw_labels] if hasattr(feature, "int2str") else [str(x) for x in raw_labels]
    pairs = [(x, y) for x, y in zip(texts, labels) if x]
    if len({y for _, y in pairs}) < 2:
        raise ValueError("Dataset must contain at least two language classes.")
    return [x for x, _ in pairs], [y for _, y in pairs]

def stratified_split(texts, labels, seed=42):
    """Use the same deterministic 80/10/10 index split as the classical baseline."""
    import numpy as np
    indices = np.arange(len(labels))
    train_idx, remaining_idx = train_test_split(indices, test_size=0.2, random_state=seed, stratify=labels)
    valid_idx, test_idx = train_test_split(
        remaining_idx, test_size=0.5, random_state=seed,
        stratify=[labels[i] for i in remaining_idx]
    )
    def select(idx):
        return ([texts[i] for i in idx], [labels[i] for i in idx])
    return select(train_idx), select(valid_idx), select(test_idx), {
        "train": train_idx.tolist(), "validation": valid_idx.tolist(), "test": test_idx.tolist()
    }

def build_char_vocab(texts: Iterable[str], min_frequency: int = 1):
    counts = Counter(char for text in texts for char in text)
    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for char, count in sorted(counts.items()):
        if count >= min_frequency:
            vocab[char] = len(vocab)
    return vocab

def encode_text(text: str, vocab: dict[str, int], max_length: int = 256):
    ids = [vocab.get(char, vocab[UNK_TOKEN]) for char in normalize_text(text)[:max_length]]
    ids = ids or [vocab[UNK_TOKEN]]
    return ids + [vocab[PAD_TOKEN]] * (max_length - len(ids))

class LanguageDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, vocab, label_to_id, max_length=256):
        self.texts, self.labels = texts, labels
        self.vocab, self.label_to_id, self.max_length = vocab, label_to_id, max_length
    def __len__(self):
        return len(self.texts)
    def __getitem__(self, index):
        return (torch.tensor(encode_text(self.texts[index], self.vocab, self.max_length), dtype=torch.long),
                torch.tensor(self.label_to_id[self.labels[index]], dtype=torch.long))
