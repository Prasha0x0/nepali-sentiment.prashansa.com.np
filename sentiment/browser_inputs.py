"""Prepare transient Python references from the visible public test split."""

import csv
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from .data import DATA, Corpus
from .models import RNN_CONFIGS, make_model
from .train import evaluate


def main():
    torch.set_num_threads(1)
    corpus = Corpus()
    corpus.use_checkpoint_lookup()
    with DATA.open() as stream:
        rows = list(csv.DictReader(stream))
    samples = [
        {
            "text": rows[i]["text"],
            "clean": corpus.text[i],
            "expected": [corpus.vocab.get(key, 1) for key in corpus.keys[i]],
        }
        for i in corpus.test
    ]
    fixture = {
        "samples": samples,
        "ids": [corpus.encoded(i) for i in corpus.test],
        "truth": corpus.y[corpus.test].astype(int).tolist(),
        "probs": {},
    }
    for name in RNN_CONFIGS:
        state = load_file(
            Path("models") / (name.lower().replace("-", "") + ".safetensors")
        )
        model = make_model(name, state["embedding.weight"].shape[0])
        model.load_state_dict(state)
        fixture["probs"][name] = evaluate(model, corpus.loader(corpus.test))[0].tolist()
    Path(sys.argv[1]).write_text(
        json.dumps(fixture, ensure_ascii=False, allow_nan=False)
    )


if __name__ == "__main__":
    main()
