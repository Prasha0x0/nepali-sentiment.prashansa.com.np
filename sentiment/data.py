import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from .clean import clean_text
from .hashing import word_hash

DATA = Path("data/nepali_sentiment.csv")


def token_ids(text, vocab):
    return [vocab.get(word_hash(w), 1) for w in text.split()][:40] or [1]


class Corpus:
    def __init__(self, path=DATA):
        self.text = []
        self.keys = []
        labels = []
        groups = []
        with open(path, encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                raw = row["text"].strip()
                text = clean_text(raw)
                group = sorted({int(x) for x in row["label"].split(",")})
                groups.append(",".join(map(str, group)))
                labels.append([i in group for i in range(3)])
                self.text.append(text)
                keys = [word_hash(w) for w in text.split()]
                self.keys.append(keys)
        self.y = np.array(labels, dtype=np.float32)
        train, rest = train_test_split(
            np.arange(len(labels)), test_size=0.3, random_state=42, stratify=groups
        )
        val, test = train_test_split(
            rest, test_size=0.5, random_state=42, stratify=np.array(groups)[rest]
        )
        self.train, self.val, self.test = train, val, test
        counts = Counter(w for i in train for w in self.keys[i])
        self.vocab = {word_hash("<pad>"): 0, word_hash("<unk>"): 1}
        self.vocab.update(
            (word, n)
            for n, word in enumerate((w for w, c in counts.most_common() if c >= 2), 2)
        )

    def use_checkpoint_lookup(self):
        self.training_size = len(self.vocab)
        self.vocab = json.loads(Path("models/visible_lookup.json").read_text())

    def ids(self, text):
        return token_ids(text, self.vocab)

    def encoded(self, index):
        return [self.vocab.get(key, 1) for key in self.keys[index]][:40] or [1]

    def loader(self, indices, shuffle=False, seed=42):
        ids = [self.encoded(i) for i in indices]
        data = TensorDataset(
            torch.tensor([s + [0] * (40 - len(s)) for s in ids]),
            torch.tensor([len(s) for s in ids]),
            torch.tensor(self.y[indices]),
        )
        return DataLoader(
            data,
            batch_size=32,
            shuffle=shuffle,
            generator=torch.Generator().manual_seed(seed),
        )
