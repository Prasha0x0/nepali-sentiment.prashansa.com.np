"""CPU replications. Each run starts a fresh model and shuffle generator."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import DATA, Corpus
from .metrics import multilabel_metrics, tune_thresholds
from .models import RNN_CONFIGS, make_model


@torch.inference_mode()
def evaluate(model, loader, criterion=None):
    model.eval()
    probs, total = [], 0
    for ids, lengths, labels in loader:
        logits = model(ids, lengths)
        probs.append(logits.sigmoid().numpy())
        if criterion is not None:
            total += criterion(logits, labels).item() * len(ids)
    return np.concatenate(probs), total / len(loader.dataset)


def fit(corpus, name, seed, epochs=30, limit=None):
    torch.manual_seed(seed)
    idx = corpus.train[:limit]
    positives = corpus.y[idx].sum(0)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor((len(idx) - positives) / positives)
    )
    model = make_model(name, len(corpus.vocab))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    train = corpus.loader(idx, True, seed)
    val = corpus.loader(corpus.val)
    best, best_epoch = float("inf"), 0
    for epoch in range(1, epochs + 1):
        model.train()
        for ids, lengths, y in train:
            optimizer.zero_grad()
            criterion(model(ids, lengths), y).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        _, loss = evaluate(model, val, criterion)
        if loss < best - 0.0001:
            best, best_epoch = loss, epoch
            state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= 5:
            break
    model.load_state_dict(state)
    thresholds = tune_thresholds(corpus.y[corpus.val], evaluate(model, val)[0])
    metrics, _ = multilabel_metrics(
        corpus.y[corpus.test],
        evaluate(model, corpus.loader(corpus.test))[0],
        thresholds,
    )
    return {
        "model": name,
        "seed": seed,
        "epochs": epoch,
        "best_epoch": best_epoch,
        "thresholds": thresholds.tolist(),
        "metrics": metrics,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DATA)
    parser.add_argument("--model", choices=RNN_CONFIGS, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    corpus = Corpus(args.data)
    for seed in args.seeds:
        row = fit(corpus, args.model, seed, args.epochs, args.limit)
        serialized = json.dumps(row, indent=2, allow_nan=False)
        print(args.model, seed, row["metrics"]["Macro F1"], flush=True)
        if args.out:
            args.out.mkdir(exist_ok=True, parents=True)
            (args.out / f"{args.model}-{seed}.json").write_text(serialized + "\n")


if __name__ == "__main__":
    main()
