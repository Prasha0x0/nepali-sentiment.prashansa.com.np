import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
const json = (path) => JSON.parse(readFileSync(path, "utf8"));
const source = json("src/data/examples.json"),
  manifest = json("public/data/manifest.json");
const compiled = json("dist/score.json"),
  study = json("src/data/study.json");
const states = readFileSync("public/data/states.bin"),
  film = readFileSync("dist/film-states.bin");
const canonical = json("../results/study.json");
assert.deepEqual(study.dataset, canonical.dataset);
assert.deepEqual(study.baseline.metrics, canonical.baseline.metrics);
for(const name of compiled.models) assert.deepEqual(study.saved[name].metrics, canonical.saved[name].metrics);
assert.equal(json("src/data/browser.json").float32TestLabelMismatches, json("../results/browser.json").float32TestLabelMismatches);
let length = 0;
for (const sample of compiled.samples) {
  const i = source.findIndex((e) => e.ids.join() === sample.ids.join());
  assert.ok(i >= 0);
  compiled.models.forEach((name, j) => {
    const a = sample.arrays[j],
      src = manifest.arrays.find(
        (s) => s.file === "states.bin" && s.name === i + "/" + name,
      );
    const size = src.shape[0] * src.shape[1] * 4;
    assert.equal(a.offset, length);
    assert.equal(a.width, src.shape[1]);
    assert.deepEqual(
      film.subarray(length, length + size),
      states.subarray(src.offset, src.offset + size),
    );
    assert.deepEqual(sample.decisions[name], source[i].models[name]);
    assert.deepEqual(compiled.thresholds[j], study.saved[name].thresholds);
    assert.equal(compiled.scores[j], study.saved[name].metrics["Macro F1"]);
    length += size;
  });
}
assert.equal(film.length, length);
assert.equal(compiled.rule, study.rules["Baseline: all labels"]["Macro F1"]);
console.log(
  "Film slices, decisions, thresholds and test-set marks match their sources.",
);
