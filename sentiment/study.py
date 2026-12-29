"""Rebuild the evidence and site data from the released corpus and checkpoints."""

import argparse
import csv
import hashlib
import json
import math
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from .data import DATA, Corpus
from .metrics import LABEL_NAMES, multilabel_metrics, tune_thresholds
from .models import make_model
from .train import evaluate
from .verification import compare_numeric


def dump(path, data):
    Path(path).write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def check_study(actual, expected, path=()):
    """Compare fresh results while keeping recorded inputs and choices exact."""
    location = "/".join(path) or "study"
    if type(actual) is not type(expected):
        raise ValueError(f"{location}: study value type differs")
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"{location}: study keys differ")
        for key, value in expected.items():
            check_study(actual[key], value, (*path, key))
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError(f"{location}: study list length differs")
        for index, (item, value) in enumerate(zip(actual, expected, strict=True)):
            check_study(item, value, (*path, str(index)))
    elif isinstance(expected, float):
        computed = (
            (
                path[:2] == ("dataset", "test_unknown_rate")
                or path[0] == "rules"
                or (path[0] in ("saved", "baseline") and "metrics" in path)
                or (path[0] == "saved" and "paired_difference" in path)
                or (path[0] == "saved" and path[-1] in ("macro_f1", "subset"))
                or (
                    path[0] == "replications"
                    and len(path) == 3
                    and path[-1] in ("mean", "sample_sd")
                )
            )
            if path
            else False
        )
        if computed:
            compare_numeric(actual, expected, location)
        elif not math.isfinite(actual) or not math.isfinite(expected):
            raise ValueError(f"{location}: non-finite study value")
        elif json.dumps(actual) != json.dumps(expected):
            raise ValueError(f"{location}: study value differs")
    elif actual != expected:
        raise ValueError(f"{location}: study value differs")


def bootstrap(y, prediction, draws):
    truth = y[draws]

    def scores(p):
        sample = p[draws]
        f1 = (2 * (truth * sample).sum(1) / (truth.sum(1) + sample.sum(1))).mean(1)
        return f1, (truth == sample).all(2).mean(1)

    rule = scores(np.ones_like(y))
    return {
        key: {
            "mean": float(np.mean(a - b)),
            "interval": np.quantile(a - b, [0.025, 0.975]).tolist(),
        }
        for key, a, b in zip(["Macro F1", "Subset Accuracy"], scores(prediction), rule)
    }


def classical(c):
    features = FeatureUnion(
        [
            ("chars", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2)),
            (
                "words",
                TfidfVectorizer(
                    tokenizer=str.split, token_pattern=None, ngram_range=(1, 2)
                ),
            ),
        ]
    )
    text = np.array(c.text)
    x = features.fit_transform(text[c.train])
    rest = features.transform(text[np.r_[c.val, c.test]])
    probs = np.column_stack(
        [
            LogisticRegression(solver="liblinear", random_state=42)
            .fit(x, c.y[c.train, j])
            .predict_proba(rest)[:, 1]
            for j in range(3)
        ]
    )
    thresholds = tune_thresholds(c.y[c.val], probs[: len(c.val)])
    return {
        "thresholds": thresholds.tolist(),
        "metrics": multilabel_metrics(c.y[c.test], probs[len(c.val) :], thresholds)[0],
    }


def study(c, ref, runs):
    torch.set_num_threads(1)
    y = c.y[c.test]
    unknown = [[key not in c.vocab for key in c.keys[i]] for i in c.test]
    shares = np.array([np.mean(words) for words in unknown])
    with DATA.open() as stream:
        markers = [r["text"].count("[नाम]") for r in csv.DictReader(stream)]
    evidence = {
        "evaluation_inputs": "Visible masked release CSV. Fixed historical checkpoints use the filtered lookup. Fresh fits learn a public training vocabulary.",
        "dataset": {
            "rows": len(c.y),
            "records_with_masked_names": sum(n > 0 for n in markers),
            "masked_name_tokens": sum(markers),
            "counts": dict(zip(LABEL_NAMES, c.y.sum(0).astype(int).tolist())),
            "multilabel": int((c.y.sum(1) > 1).sum()),
            "split": [len(c.train), len(c.val), len(c.test)],
            "vocabulary": len(c.vocab),
            "fresh_training_vocabulary": c.training_size,
            "test_unknown_rate": np.mean(np.concatenate(unknown)),
        },
        "settings": ref["settings"],
        "versions": {
            k: version(k)
            for k in ["emoji", "numpy", "torch", "scikit-learn", "safetensors"]
        },
        "python": platform.python_version(),
        "bootstrap": {"seed": 42, "draws": 2000, "confidence": 0.95},
        "saved": {},
        "replications": {},
        "baseline": classical(c),
        "rules": {},
    }
    for name, prediction in {
        "Baseline: all labels": np.ones_like(y),
        "Baseline: always 'Positive'": np.tile([0, 1, 0], (len(y), 1)),
    }.items():
        evidence["rules"][name] = multilabel_metrics(y, prediction, [0.5] * 3)[0]
    draws = np.random.default_rng(42).integers(len(y), size=(2000, len(y)))
    for name, row in ref["models"].items():
        path = Path("models") / (name.lower().replace("-", "") + ".safetensors")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
        state = load_file(path)
        model = make_model(name, state["embedding.weight"].shape[0])
        model.load_state_dict(state)
        probs, _ = evaluate(model, c.loader(c.test))
        scores, pred = multilabel_metrics(y, probs, row["thresholds"])
        bins = []
        for low, high in [(-1, 0), (0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1)]:
            mask = (shares > low) & (shares <= high)
            metrics = multilabel_metrics(y[mask], probs[mask], row["thresholds"])[0]
            bins.append(
                {
                    "above": low,
                    "through": high,
                    "n": int(mask.sum()),
                    "macro_f1": metrics["Macro F1"],
                    "subset": metrics["Subset Accuracy"],
                }
            )
        evidence["saved"][name] = {
            "metrics": scores,
            "thresholds": row["thresholds"],
            "unknown_bins": bins,
            "paired_difference": bootstrap(y, pred, draws),
        }
        if runs:
            group = [
                json.loads((runs / f"{name}-{seed}.json").read_text())
                for seed in range(42, 52)
            ]
            evidence["replications"][name] = {
                "runs": group,
                "mean": np.mean([r["metrics"]["Macro F1"] for r in group]),
                "sample_sd": np.std([r["metrics"]["Macro F1"] for r in group], ddof=1),
            }
    return evidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("results/runs"))
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify regenerated evidence and use the versioned study for publication",
    )
    args = parser.parse_args()
    c = Corpus()
    ref = json.loads(Path("models/reference.json").read_text())
    c.use_checkpoint_lookup()
    evidence = study(c, ref, args.runs)
    if args.check:
        canonical = json.loads(Path("results/study.json").read_text())
        check_study(json.loads(json.dumps(evidence)), canonical)
        evidence = canonical

    from .export import export

    export(c.vocab, ref)
    dump("results/study.json", evidence)
    with open("results/comparison.csv", "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["model", "macro_f1", "subset_accuracy", "replication_mean", "sample_sd"]
        )
        for name, row in {
            **evidence["saved"],
            "TF-IDF": evidence["baseline"],
            **{k: {"metrics": v} for k, v in evidence["rules"].items()},
        }.items():
            m = row["metrics"]
            rep = evidence["replications"].get(name, {})
            w.writerow(
                [
                    name,
                    m["Macro F1"],
                    m["Subset Accuracy"],
                    rep.get("mean"),
                    rep.get("sample_sd"),
                ]
            )
    from .publish import publish

    publish(
        evidence,
        json.loads(Path("results/browser.json").read_text()),
        json.loads(Path("results/historical.json").read_text()),
        json.loads(Path("results/text-overlap.json").read_text()),
    )


if __name__ == "__main__":
    main()
