# Nepali sentiment, word by word

![Per-label F1 for the four saved recurrent checkpoints](figures/labels.svg)

On 601 held-out comments, GRU reached **0.666 macro F1**. Choosing every label reached **0.630**. The difference is clearer when every label must be right. GRU matched the whole set on 22.3% of comments and the rule on 4.3%. The character and word TF-IDF classifier scored 0.700, 0.035 above the best saved recurrent score.

The public scores below use the masked CSV. The public data masks names, so the saved networks now receive fewer of the words they saw during training. Fresh fits learn a vocabulary from its training rows. The saved networks use their original weights and thresholds with a restricted lookup of 3,026 visible word entries. Unlisted words and the name marker use the unknown embedding.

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

| Model | Before masking macro F1 | Public masked macro F1 | Public exact set | Public CPU macro F1, mean ± sample SD |
|---|---:|---:|---:|---:|
| RNN | 0.659 | 0.640 | 0.171 | 0.644 ± 0.007 |
| LSTM | 0.679 | 0.661 | 0.200 | 0.659 ± 0.005 |
| Bi-LSTM | 0.681 | 0.660 | 0.218 | 0.664 ± 0.005 |
| GRU | 0.681 | 0.666 | 0.223 | 0.660 ± 0.007 |

I kept the archived seed-42 checkpoints for the browser. I also trained each recurrent network from scratch with 10 initializations on the visible training split. The spread measures variation across those fits. The saved XLM-R result was 0.718 macro F1 on the original text before masking. Its fine-tuned weights are lost. The optional GPU training recipe is in `sentiment/optional_xlmr.py`. It was not run for this release. On a compatible Linux GPU, its separate environment starts with `uv run --script tools/train_xlmr.py`.

Macro F1 gives each label equal weight. A rule that always says Negative, Positive and Neutral catches every true label, even while adding many wrong ones. Exact-set accuracy counts a comment only when the complete set matches. The saved checkpoints retain their historical thresholds. Fresh fits and logistic regression choose one threshold per label on public validation data. When none passes, I take the highest score.

See [the comparison](results/comparison.csv) and [the full study](results/study.json) for every metric, the paired 2,000-draw bootstrap intervals and the performance within each unknown-word band. The bands use all words in each cleaned comment. The recurrent model reads up to 40. Across test words, 44.22% have no saved-checkpoint lookup entry. Short comments can move between bands with a single word.

I resampled whole comments so each checkpoint and the all-label rule faced the same draws. These are observed gains and 95% percentile intervals. They describe variation on this test set.

| Checkpoint | Macro F1 gain, interval | Exact-set gain, interval |
|---|---:|---:|
| RNN | +0.011 [-0.006, +0.026] | +0.128 [+0.097, +0.158] |
| LSTM | +0.032 [+0.016, +0.047] | +0.156 [+0.125, +0.190] |
| Bi-LSTM | +0.030 [+0.014, +0.045] | +0.175 [+0.141, +0.208] |
| GRU | +0.036 [+0.020, +0.051] | +0.180 [+0.146, +0.213] |

Here is the breakdown for GRU. Each row describes a different group of comments, so differences between rows also reflect what people wrote.

| Unknown share | Test comments | Macro F1 | Exact set |
|---|---:|---:|---:|
| None | 41 | 0.675 | 0.341 |
| >0% to 25% | 88 | 0.650 | 0.284 |
| >25% to 50% | 280 | 0.665 | 0.264 |
| >50% to 75% | 132 | 0.666 | 0.144 |
| >75% to 100% | 60 | 0.638 | 0.033 |

## Try a sentence

<span lang="ne">मलाई यो खाना मन पर्‍यो।</span> means “I liked this food.” The model recognizes some words and gives the others one shared unknown embedding. The site export includes the real hidden state after each word. The weights load on demand. The largest probability change from float32 to float16 in the browser was 0.000342 on the test comments. It changed 2 of 2,404 checkpoint and comment label sets at their thresholds. All 7 demonstration sentences kept their labels in every model. The tables above use full precision. See [the browser measurements](results/browser.json).

## Data and reuse

**Content note.** The comments include insults, ethnic slurs and names. Programme record: Participated in the [WIA Nepal course programme](https://www.wianepal.org/). See [the data notes and removal process](DATA.md) before opening the CSV.

I release the code under the [MIT license](LICENSE). Cite the software using [CITATION.cff](CITATION.cff).

[Project site](https://nepali-sentiment.prashansa.com.np) · [Colab notebook](https://colab.research.google.com/github/Prasha0x0/nepali-sentiment.prashansa.com.np/blob/main/notebooks/train.ipynb) · [Portfolio](https://prashansa.com.np) · [WIA projects](https://wia.prashansa.com.np)
