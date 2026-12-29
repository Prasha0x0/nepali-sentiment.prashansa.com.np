import {
  forward,
  loadWeights,
  select,
  vocabulary,
  encode,
  cleaner,
  labels,
  hash,
  loadLab,
} from "/recurrent.js";

function absoluteError(actual, expected) {
  if (!Number.isFinite(actual) || !Number.isFinite(expected))
    throw Error("Nonfinite parity value");
  return Math.abs(actual - expected);
}

function probabilityError(actual, expected) {
  if (actual.length !== labels.length || expected.length !== labels.length)
    throw Error("Probability dimensions differ");
  return Math.max(...actual.map((value, i) => absoluteError(value, expected[i])));
}

function metrics(truth, probs, thresholds) {
  const n = truth.length,
    t = [0, 0, 0],
    p = [0, 0, 0],
    both = [0, 0, 0],
    auc = [];
  let exact = 0,
    samples = 0,
    wrong = 0;
  for (let i = 0; i < n; i++) {
    const y = truth[i],
      pred = select(probs[i], thresholds);
    let hits = 0,
      count = 0,
      miss = 0;
    for (let j = 0; j < 3; j++) {
      t[j] += y[j];
      p[j] += pred[j];
      both[j] += pred[j] * y[j];
      hits += pred[j] * y[j];
      count += pred[j] + y[j];
      miss += Number(pred[j] !== y[j]);
    }
    samples += (2 * hits) / count;
    wrong += miss;
    exact += Number(!miss);
  }
  for (let j = 0; j < 3; j++) {
    let wins = 0;
    for (let i = 0; i < n; i++)
      if (truth[i][j])
        for (let k = 0; k < n; k++)
          if (!truth[k][j])
            wins +=
              probs[i][j] > probs[k][j]
                ? 1
                : Number(probs[i][j] === probs[k][j]) / 2;
    auc.push(wins / (t[j] * (n - t[j])));
  }
  const sum = (a) => a.reduce((x, y) => x + y, 0);
  const f = t.map((v, j) => (2 * both[j]) / (v + p[j]));
  return {
    "Macro F1": sum(f) / 3,
    "Micro F1": (2 * sum(both)) / (sum(t) + sum(p)),
    "Samples F1": samples / n,
    "Micro Precision": sum(both) / sum(p),
    "Micro Recall": sum(both) / sum(t),
    "ROC-AUC": sum(auc) / 3,
    "Hamming Loss": wrong / (3 * n),
    "Subset Accuracy": exact / n,
    ...Object.fromEntries(labels.map((l, j) => ["F1 " + l, f[j]])),
  };
}

export async function measure() {
  const json = async (path) => (await fetch(path)).json(),
    base = "/site/public/data/";
  const bytes = async (file) => (await fetch(base + file)).arrayBuffer();
  const [manifest, fx, examples, study, emoji] = await Promise.all(
    [
      base + "manifest.json",
      "/samples.json",
      "/site/src/data/examples.json",
      "/results/study.json",
      base + "emoji-names.json",
    ].map(json),
  );
  const table = vocabulary(await bytes("vocabulary.bin")),
    clean = cleaner(emoji);
  const checks = await json("/tests/fixtures/cleaning.json");
  for (const [s, want] of checks)
    if (clean(s) !== want) throw Error("cleaning mismatch");
  if (encode("", table).join() !== "1") throw Error("empty input");
  let testedWords = 0;
  const samples = fx.samples;
  for (let i = 0; i < samples.length; i++) {
    const s = samples[i],
      text = clean(s.text);
    if (text !== s.clean) throw Error("test normalization");
    const keys = text.split(" ").map(hash);
    const ids = keys.map((k) => table.get(k) ?? 1);
    if (
      ids.join() !== s.expected.join() ||
      ids.slice(0, 40).join() !== fx.ids[i].join()
    )
      throw Error("test ids");
    testedWords += ids.length;
  }
  const stateBuffer = new DataView(await bytes("states.bin"));
  const result = {
    comments: fx.ids.length,
    testedWords,
    examples: examples.length,
    wordKeys: table.size,
    labelMismatches: 0,
    float32TestLabelMismatches: 0,
    float16ChangedTestLabelSets: 0,
    maxStateError: 0,
    maxQuantizationChange: 0,
    maxProbabilityError: {},
    maxMetricError: 0,
    metrics: {},
  };
  const fullPrecision = new Map();
  for (const precision of [32, 16]) {
    const file = "weights" + precision + ".bin",
      weights = loadWeights(manifest, file, await bytes(file));
    let error = 0;
    for (const [name, thresholds] of Object.entries(manifest.thresholds)) {
      const probs = fx.ids.map((ids) => forward(name, ids, weights).probs);
      if (precision === 32) fullPrecision.set(name, probs);
      else {
        const full = fullPrecision.get(name);
        probs.forEach((row, i) => {
          result.maxQuantizationChange = Math.max(
            result.maxQuantizationChange,
            probabilityError(row, full[i]),
          );
        });
      }
      probs.forEach((row, i) => {
        error = Math.max(error, probabilityError(row, fx.probs[name][i]));
      });
      if (precision === 16) {
        probs.forEach((row, i) => {
          if (
            select(row, thresholds).join() !==
            select(fx.probs[name][i], thresholds).join()
          )
            result.float16ChangedTestLabelSets++;
        });
      }
      if (precision === 32) {
        result.float32TestLabelMismatches += probs.filter((p,i) => select(p, thresholds).join() !== select(fx.probs[name][i], thresholds).join()).length;
        const scores = metrics(fx.truth, probs, thresholds);
        result.metrics[name] = scores;
        for (const [k, v] of Object.entries(scores))
          result.maxMetricError = Math.max(
            result.maxMetricError,
            absoluteError(v, study.saved[name].metrics[k]),
          );
      }
      examples.forEach((ex, i) => {
        const ids = encode(clean(ex.text), table);
        if (ids.join() !== ex.ids.join()) throw Error("example ids");
        const { states, probs: p } = forward(name, ids, weights);
        error = Math.max(error, probabilityError(p, ex.models[name].probs));
        const mask = select(p, thresholds);
        result.labelMismatches += Number(
          labels.filter((_, j) => mask[j]).join(" + ") !==
            ex.models[name].labels,
        );
        if (precision === 32) {
          const e = manifest.arrays.find(
            (e) => e.file === "states.bin" && e.name === i + "/" + name,
          );
          if (
            !e || states.length !== e.shape[0] ||
            states.some((row) => row.length !== e.shape[1])
          )
            throw Error("Demonstration state dimensions differ");
          states.forEach((h, t) =>
            h.forEach((v, j) => {
              result.maxStateError = Math.max(
                result.maxStateError,
                absoluteError(
                  v,
                  stateBuffer.getFloat32(
                    e.offset + 4 * (t * h.length + j),
                    true,
                  ),
                ),
              );
            }),
          );
        }
      });
    }
    result.maxProbabilityError["float" + precision] = error;
  }
  const predict = await loadLab(base);
  const empty = predict("१२३।");
  if (empty.ids.join() !== "1" || !empty.unknown[0]) throw Error("lab empty");
  const long = predict(Array(45).fill("यो").join(" "));
  if (long.ids.length !== 40 || long.models["Bi-LSTM"].states.length !== 40)
    throw Error("lab truncation");
  return result;
}
