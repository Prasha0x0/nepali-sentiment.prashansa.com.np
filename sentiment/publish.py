"""Render the reading copy, comparison figure and compact site evidence."""

import json
from pathlib import Path


def figure(saved):
    rows = [
        (name, row["metrics"]) for name, row in saved.items() if "thresholds" in row
    ]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 352" role="img" aria-labelledby="title description">',
        '<title id="title">How often each label is recovered</title><desc id="description">Per-label F1 for the saved recurrent models. Each mark has a numeric label.</desc>',
        '<rect width="840" height="352" fill="#FBF2DA"/><g fill="#201C19" font-family="sans-serif">',
        '<text x="32" y="48" font-family="serif" font-size="32">Reading the same comments</text>',
        '<text x="34" y="79" font-size="16">F1 by label · saved recurrent checkpoints</text>',
        '<path d="M32 96H808" stroke="#201C19"/><path d="M32 101H808" stroke="#F8AE21" stroke-width="3"/>',
    ]
    for j, (label, color) in enumerate(
        [("Negative", "#C7796C"), ("Positive", "#56AB96"), ("Neutral", "#9EA8CD")]
    ):
        x = 218 + 205 * j
        parts.append(f'<text x="{x}" y="135" font-size="18">{label}</text>')
        for i, (_, m) in enumerate(rows):
            y = 174 + 46 * i
            value = m["F1 " + label]
            end = x + 102 * value
            parts.append(
                f'<path d="M{x} {y}h102" stroke="#201C19" stroke-opacity=".3"/><path d="M{x} {y}H{end}" stroke="#201C19" stroke-width="2"/>'
            )
            shape = [
                f'<circle cx="{end}" cy="{y}" r="7"',
                f'<rect x="{end - 7}" y="{y - 7}" width="14" height="14"',
                f'<path d="M{end} {y - 8}l8 15h-16Z"',
            ][j]
            parts.append(
                shape
                + f' fill="{color}" stroke="#201C19"/><text x="{x + 112}" y="{y + 5}" font-size="15">{value:.3f}</text>'
            )
    for i, (name, _) in enumerate(rows):
        parts.append(f'<text x="34" y="{180 + i * 46}" font-size="20">{name}</text>')
    return "".join(parts) + "</g></svg>\n"


def publish(e, browser, historical, overlap):
    d = e["dataset"]
    saved = e["saved"]
    runs = e["replications"]
    rule = e["rules"]["Baseline: all labels"]
    classic = e["baseline"]["metrics"]
    best = max(runs, key=lambda k: saved[k]["metrics"]["Macro F1"])
    top = saved[best]["metrics"]
    gap = classic["Macro F1"] - top["Macro F1"]
    verdict = f"The character and word TF-IDF classifier scored {classic['Macro F1']:.3f}, {abs(gap):.3f} {'above' if gap > 0 else 'below'} the best saved recurrent score."
    site = {
        "evaluation_inputs": e["evaluation_inputs"],
        "dataset": d,
        "saved": {
            k: {**v, "from_visible_masked_text_only": v["metrics"]}
            for k, v in saved.items()
        },
        "replications": {
            k: {a: b for a, b in v.items() if a != "runs"} for k, v in runs.items()
        },
        "baseline": e["baseline"],
        "rules": e["rules"],
        "bootstrap": e["bootstrap"],
        "interpretation": verdict
        + " All evaluations here read the public masked text.",
        "limits": "One course dataset with overlapping labels and political discussion. Validation thresholds favour recall. Scores are uncalibrated. Unsuitable for judging people.",
    }
    Path("site/src/data/study.json").write_text(
        json.dumps(site, ensure_ascii=False, indent=2) + "\n"
    )
    parity = {k: v for k, v in browser.items() if k != "metrics"}
    Path("site/src/data/browser.json").write_text(json.dumps(parity, indent=2) + "\n")
    Path("figures/labels.svg").write_text(figure(saved))
    archive = historical["models"]
    xlmr = archive["XLM-R (fine-tuned)"]["metrics"]["Macro F1"]
    table = "| Model | Before masking macro F1 | Public masked macro F1 | Public exact set | Public CPU macro F1, mean ± sample SD |\n|---|---:|---:|---:|---:|\n"
    for name, r in saved.items():
        m = r["metrics"]
        rep = runs.get(name)
        spread = (
            f"{rep['mean']:.3f} ± {rep['sample_sd']:.3f}" if rep else "Saved score only"
        )
        before = archive[name]["metrics"]["Macro F1"]
        table += f"| {name} | {before:.3f} | {m['Macro F1']:.3f} | {m['Subset Accuracy']:.3f} | {spread} |\n"
    interval_table = "| Checkpoint | Macro F1 gain, interval | Exact-set gain, interval |\n|---|---:|---:|\n"
    for name in runs:
        result = saved[name]
        cells = []
        for metric in ["Macro F1", "Subset Accuracy"]:
            low, high = result["paired_difference"][metric]["interval"]
            delta = result["metrics"][metric] - rule[metric]
            cells.append(f"{delta:+.3f} [{low:+.3f}, {high:+.3f}]")
        interval_table += f"| {name} | " + " | ".join(cells) + " |\n"
    band_table = "| Unknown share | Test comments | Macro F1 | Exact set |\n|---|---:|---:|---:|\n"
    for band in saved[best]["unknown_bins"]:
        label = (
            "None"
            if band["through"] == 0
            else f">{band['above']:.0%} to {band['through']:.0%}"
        )
        band_table += f"| {label} | {band['n']} | {band['macro_f1']:.3f} | {band['subset']:.3f} |\n"
    report = f"""# Nepali sentiment, word by word

![Per-label F1 for the four saved recurrent checkpoints](figures/labels.svg)

On {d["split"][2]} held-out comments, {best} reached **{top["Macro F1"]:.3f} macro F1**. Choosing every label reached **{rule["Macro F1"]:.3f}**. The difference is clearer when every label must be right. {best} matched the whole set on {top["Subset Accuracy"]:.1%} of comments and the rule on {rule["Subset Accuracy"]:.1%}. {verdict}

The public scores below use the masked CSV. The public data masks names, so the saved networks now receive fewer of the words they saw during training. Fresh fits learn a vocabulary from its training rows. The saved networks use their original weights and thresholds with a restricted lookup of {d["vocabulary"]:,} visible word entries. Unlisted words and the name marker use the unknown embedding.

[Historical aggregate results](results/historical.json) cover an earlier, controlled evaluation with unreleased inputs. That file includes the paired bootstrap, checkpoint metrics, ten-seed summaries and the archival XLM-R score. Reproducing those measurements requires the private inputs.

I worked with overlapping labels from one source, often about politics. The validation thresholds favour recall. The scores are uncalibrated and unsuitable for judging people.

## Run on CPU

From the repository root, with uv installed:

```sh
uv sync --locked
uv run python -m sentiment.study
uv run pytest
uv run python tools/browser_check.py
```

The study regenerates the lookup binary, safe example predictions and film states from the filtered lookup and the saved safetensors. State arrays are generated locally. The site generates them on first build with uv. The test harness computes per-comment Python references in a temporary directory and serves them on loopback. Only aggregate test measurements are published.

The browser check also needs Node and npm. It installs the locked TypeScript compiler, Playwright and its Chromium browser. To repeat the CPU training sweep:

```sh
uv run python -m sentiment.sweep
```

## What the models learned

{table}
I kept the archived seed-{e["settings"]["seed"]} checkpoints for the browser. I also trained each recurrent network from scratch with {len(runs[best]["runs"])} initializations on the visible training split. The spread measures variation across those fits. The saved XLM-R result was {xlmr:.3f} macro F1 on the original text before masking. Its fine-tuned weights are lost. The optional GPU training recipe is in `sentiment/optional_xlmr.py`. It was not run for this release. On a compatible Linux GPU, its separate environment starts with `uv run --script tools/train_xlmr.py`.

Macro F1 gives each label equal weight. A rule that always says Negative, Positive and Neutral catches every true label, even while adding many wrong ones. Exact-set accuracy counts a comment only when the complete set matches. The saved checkpoints retain their historical thresholds. Fresh fits and logistic regression choose one threshold per label on public validation data. When none passes, I take the highest score.

See [the comparison](results/comparison.csv) and [the full study](results/study.json) for every metric, the paired {e["bootstrap"]["draws"]:,}-draw bootstrap intervals and the performance within each unknown-word band. The bands use all words in each cleaned comment. The recurrent model reads up to {e["settings"]["max_len"]}. Across test words, {d["test_unknown_rate"]:.2%} have no saved-checkpoint lookup entry. Short comments can move between bands with a single word.

I resampled whole comments so each checkpoint and the all-label rule faced the same draws. These are observed gains and {e["bootstrap"]["confidence"]:.0%} percentile intervals. They describe variation on this test set.

{interval_table}
Here is the breakdown for {best}. Each row describes a different group of comments, so differences between rows also reflect what people wrote.

{band_table}
## Try a sentence

<span lang="ne">मलाई यो खाना मन पर्‍यो।</span> means “I liked this food.” The model recognizes some words and gives the others one shared unknown embedding. The site export includes the real hidden state after each word. The weights load on demand. The largest probability change from float32 to float16 in the browser was {browser["maxQuantizationChange"]:.6f} on the test comments. It changed {browser["float16ChangedTestLabelSets"]} of {browser["comments"] * len(runs):,} checkpoint and comment label sets at their thresholds. All {browser["examples"]} demonstration sentences kept their labels in every model. The tables above use full precision. See [the browser measurements](results/browser.json).

## Data and reuse

**Content note.** The comments include insults, ethnic slurs and names. Programme record: Participated in the [WIA Nepal course programme](https://www.wianepal.org/). See [the data notes and removal process](DATA.md) before opening the CSV.

I release the code under the [MIT license](LICENSE). Cite the software using [CITATION.cff](CITATION.cff).

[Project site](https://nepali-sentiment.prashansa.com.np) · [Colab notebook](https://colab.research.google.com/github/Prasha0x0/nepali-sentiment.prashansa.com.np/blob/main/notebooks/train.ipynb) · [Portfolio](https://prashansa.com.np) · [WIA projects](https://wia.prashansa.com.np)
"""
    Path("README.md").write_text(report)
    counts = ", ".join(f"{k} {v:,}" for k, v in d["counts"].items())
    Path("DATA.md").write_text(f"""# Data

**Content note.** Comments include insults, ethnic slurs, personal references and discussions of politics.

Source: [WIA Nepal course programme](https://www.wianepal.org/). The project owner approved distribution of the masked data. The supplied CSV carries no separate dataset license notice. The MIT license covers the project code.

`data/nepali_sentiment.csv` has {d["rows"]:,} comments in source order. The `text` column holds the comment and `label` holds comma-separated indices: 0 Negative, 1 Positive, 2 Neutral. Label counts overlap: {counts}. {d["multilabel"]:,} comments have multiple labels.

I split by the label combination with seed {e["settings"]["seed"]}: {d["split"][0]:,} train, {d["split"][1]} validation and {d["split"][2]} test. I retain row multiplicity when masking produces identical comments. Fresh training uses {d["fresh_training_vocabulary"]:,} vocabulary entries, including padding and unknown. The separate saved-checkpoint lookup retains original embedding indices only for cleaned words visible at least twice in the public training split. It excludes marker words and special entries. The loader maps every absent word to ID 1. The supplied filtered lookup and unchanged safetensors reproduce public checkpoint inference. Rebuilding the original index assignments from scratch requires the private training vocabulary.

Contact-number candidates are marked `[सम्पर्क]`. Person-name candidates are marked `[नाम]`. Whitespace around a masked span can change. The screen marked {d["masked_name_tokens"]:,} word positions in {d["records_with_masked_names"]:,} records. Four contact candidates were masked. Their ownership and purpose are unverified. I used local Nepali entity recognition, surnames and honorific patterns. Automatic screening can miss names or mask ordinary words. A second screen covered surname spellings in both scripts, titles, honorifics and contact patterns. It suppressed 46 whole comments, including every candidate from the residual review. An addendum review led to full masking of another 16 comments. These rounds retained row membership and cleaned token counts while removing some ordinary words. In a private comparison with the source, 1,696 of the released comments retained their complete original text. Released comments can still be linked to the source by comparing row order or matching verbatim text. The filtered hashes are a lookup format and allow testing visible words. Saved weights were originally trained on private inputs. Neither masking nor filtering guarantees anonymity.

Among the {overlap["test_rows"]} public test comments, {overlap["exact_matches_with_visible_text"]} has visible text and exactly matches a training comment, and {overlap["exact_matches_with_only_masking_markers"]} other test comments match training text made entirely of masking markers ([overlap counts](results/text-overlap.json)).

For a removal or correction, open a [GitHub issue](https://github.com/Prasha0x0/nepali-sentiment.prashansa.com.np/issues) with the record number, counting the first comment as 1. Supply only the record number in public. Request a private follow-up there if further details are necessary.
""")


if __name__ == "__main__":
    publish(
        json.loads(Path("results/study.json").read_text()),
        json.loads(Path("results/browser.json").read_text()),
        json.loads(Path("results/historical.json").read_text()),
        json.loads(Path("results/text-overlap.json").read_text()),
    )
