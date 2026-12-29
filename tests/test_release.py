import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from sentiment.clean import clean_text
from sentiment.data import Corpus
from sentiment.metrics import multilabel_metrics, probs_to_labels
from sentiment.models import RNN_CONFIGS, make_model
from sentiment.publish import publish
from sentiment.train import evaluate
from sentiment.verification import compare_numeric


def read(path):
    return json.loads(Path(path).read_text())


@pytest.fixture(scope="module")
def corpus():
    torch.set_num_threads(1)
    c = Corpus()
    c.use_checkpoint_lookup()
    return c


def test_corpus(corpus):
    groups = [set(x) for x in (corpus.train, corpus.val, corpus.test)]
    assert [len(g) for g in groups] == [2804, 601, 601]
    assert len(set.union(*groups)) == sum(map(len, groups)) == 4006
    assert int((corpus.y.sum(1) > 1).sum()) == 1448
    fresh = Corpus()
    assert len(fresh.vocab) == 3030
    assert len(corpus.vocab) == 3026
    assert set(corpus.vocab) <= set(fresh.vocab)
    assert corpus.ids("नाम सम्पर्क") == [1, 1]
    assert corpus.ids(clean_text("मलाई")) == [1]
    keys = [k for i in corpus.test for k in corpus.keys[i]]
    compare_numeric(
        np.mean([k not in corpus.vocab for k in keys]),
        read("results/study.json")["dataset"]["test_unknown_rate"],
        "test unknown rate",
    )
    manifest = read("site/public/data/manifest.json")
    table = np.fromfile(
        "site/public/data/vocabulary.bin", dtype=[("k", "<u8"), ("id", "<u4")]
    )
    assert {f"{k:016x}": int(v) for k, v in table.tolist()} == corpus.vocab
    for file, item in manifest["files"].items():
        data = (Path("site/public/data") / file).read_bytes()
        assert (
            len(data) == item["bytes"]
            and hashlib.sha256(data).hexdigest() == item["sha256"]
        )


@pytest.mark.parametrize("name", RNN_CONFIGS)
def test_saved_model(name, corpus):
    ref = read("models/reference.json")["models"][name]
    path = Path("models") / (name.lower().replace("-", "") + ".safetensors")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ref["sha256"]
    state = load_file(path)
    model = make_model(name, state["embedding.weight"].shape[0])
    model.load_state_dict(state)
    probs, _ = evaluate(model, corpus.loader(corpus.test))
    scores, _ = multilabel_metrics(corpus.y[corpus.test], probs, ref["thresholds"])
    expected = read("results/study.json")["saved"][name]["metrics"]
    assert scores.keys() == expected.keys()
    for metric, score in scores.items():
        compare_numeric(score, expected[metric], f"{name}/{metric}")
    examples = read("site/src/data/examples.json")
    for e in examples:
        ids = corpus.ids(clean_text(e["text"]))
        assert ids == e["ids"]
        with torch.inference_mode():
            p = model(torch.tensor([ids]), torch.tensor([len(ids)])).sigmoid()[0]
        compare_numeric(p.tolist(), e["models"][name]["probs"], f"{name} probabilities")


def test_cleaning():
    for raw, want in read("tests/fixtures/cleaning.json"):
        assert clean_text(raw) == want
    assert probs_to_labels(np.array([[0.1, 0.15, 0.15]]), np.full(3, 0.2)).tolist() == [
        [0, 1, 0]
    ]


def test_published_results(tmp_path, monkeypatch):
    root = Path.cwd()
    evidence = read("results/study.json")
    sizes = sum(
        len(gzip.compress(p.read_bytes()))
        for p in [
            *Path("site/src/data").glob("*.json"),
            Path("site/public/data/states.bin"),
            Path("site/public/data/manifest.json"),
        ]
    )
    assert sizes < 400_000
    for name, rep in evidence["replications"].items():
        assert [r["seed"] for r in rep["runs"]] == list(range(42, 52))
        scores = [r["metrics"]["Macro F1"] for r in rep["runs"]]
        compare_numeric(np.mean(scores), rep["mean"], f"{name} replication mean")
        compare_numeric(
            np.std(scores, ddof=1), rep["sample_sd"], f"{name} replication SD"
        )
        assert sum(b["n"] for b in evidence["saved"][name]["unknown_bins"]) == 601
    with open("results/comparison.csv") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(evidence["saved"]) + len(evidence["rules"]) + 1
    for row in rows:
        n = row["model"]
        scores = (
            evidence["saved"][n]["metrics"]
            if n in evidence["saved"]
            else evidence["rules"].get(n, evidence["baseline"]["metrics"])
        )
        assert float(row["macro_f1"]) == scores["Macro F1"]
        assert float(row["subset_accuracy"]) == scores["Subset Accuracy"]
    browser = read("results/browser.json")
    monkeypatch.chdir(tmp_path)
    Path("site/src/data").mkdir(parents=True)
    Path("figures").mkdir()
    publish(
        evidence,
        browser,
        read(root / "results/historical.json"),
        read(root / "results/text-overlap.json"),
    )
    for file in [
        "README.md",
        "DATA.md",
        "figures/labels.svg",
        "site/src/data/study.json",
        "site/src/data/browser.json",
    ]:
        assert Path(file).read_bytes() == (root / file).read_bytes()


def test_public_text_overlap():
    import re

    from sentiment.data import DATA

    with DATA.open(encoding="utf-8-sig", newline="") as stream:
        texts = [row["text"] for row in csv.DictReader(stream)]
    corpus = Corpus()
    training_texts = {texts[i] for i in corpus.train}
    matches = [texts[i] for i in corpus.test if texts[i] in training_texts]
    with_visible_text = sum(
        bool(re.sub(r"\[(?:नाम|सम्पर्क)\]", "", text).strip()) for text in matches
    )
    assert read("results/text-overlap.json") == {
        "test_rows": len(corpus.test),
        "exact_matches_with_visible_text": with_visible_text,
        "exact_matches_with_only_masking_markers": len(matches) - with_visible_text,
    }


def test_masked_data_contract():
    import re

    from sentiment.data import DATA

    with DATA.open() as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["text", "label"]
        rows = list(reader)
    for row in rows:
        assert not re.search(r"(?:\d[ ().+\-]*){7,}|[\w.-]+@[\w.-]+", row["text"])
    assert len(rows) == len(Corpus().y)
    name_counts = [row["text"].count("[नाम]") for row in rows]
    assert sum(name_counts) == 6804
    assert sum(count > 0 for count in name_counts) == 2307
    assert sum("[सम्पर्क]" in row["text"] for row in rows) == 4
    for path in [
        "data/masked_positions.json",
        "tests/fixtures/word-ids.json",
        "tests/fixtures/test.json",
    ]:
        assert not Path(path).exists()


def test_paired_resampling():
    from sentiment.study import bootstrap

    y = np.array([[1, 0, 0], [0, 1, 1], [1, 1, 1]])
    draws = np.array([[0, 1, 2], [2, 0, 1]])
    perfect = bootstrap(y, y, draws)
    rule = np.ones_like(y)
    ref = multilabel_metrics(y, rule, [0.5] * 3)[0]
    for key in ("Macro F1", "Subset Accuracy"):
        compare_numeric(perfect[key]["interval"], [1 - ref[key]] * 2, key)
