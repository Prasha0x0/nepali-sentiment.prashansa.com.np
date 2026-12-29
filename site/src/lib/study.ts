import historical from "../../../results/historical.json";
import publication from "../data/study.json";
import {settings} from "../../../results/study.json";
const study={...publication,settings};
import browser from "../data/browser.json";
import examples from "../data/examples.json";
import manifest from "../../public/data/manifest.json";
export const models = ["RNN", "LSTM", "Bi-LSTM", "GRU"] as const;
export type Model = (typeof models)[number];
export const names = ["Negative", "Positive", "Neutral"];
export const rule = study.rules["Baseline: all labels"];
export const format = (n: number) => n.toFixed(3);
export const percent = (n: number) => (100 * n).toFixed(1) + "%";
export const meals = ["मलाई यो खाना मन पर्‍यो।", "भोलि बिहान दस बजे बैठक बस्छ"];
export const meanings = [
  "I liked this food.",
  "The meeting is tomorrow morning at ten.",
];
// Only these two editorial examples enter the publication.
let filmOffset = 0;
export const samples = meals.map((text, i) => {
  const clean = (s: string) =>
    s
      .normalize("NFC")
      .replace(/[\u200c\u200d।.!]/gu, "")
      .trim();
  const index = examples.findIndex((e) => clean(e.text) === clean(text));
  if (index < 0) throw Error("Missing film sentence");
  const { ids, models: decisions } = examples[index];
  return {
    text,
    meaning: meanings[i],
    ids,
    decisions,
    arrays: models.map((name) => {
      const a = manifest.arrays.find(
        (a) => a.name === index + "/" + name && a.file === "states.bin",
      );
      if (!a) throw Error("Missing hidden states");
      const offset = filmOffset;
      filmOffset += ids.length * a.shape[1] * 4;
      return { offset, sourceOffset: a.offset, width: a.shape[1] };
    }),
  };
});
export function decisionGroups(sample: (typeof samples)[number]) {
  const grouped = new Map<string,string[]>();
  for (const model of models) {
    const result = sample.decisions[model].labels;
    grouped.set(result,[...(grouped.get(result) ?? []),model]);
  }
  return Array.from(grouped,([selection,group]) => {
    const subject=group.length===models.length ? "All four models" : group.join(", ");
    return subject+(group.length===1?" selects ":" select ")+selection.toLowerCase().split(" + ").join(", ")+".";
  }).join(" ");
}
export function missingWords(sample: (typeof samples)[number]) {
  return sample.text.split(" ").filter((_,i)=>sample.ids[i]===1);
}
export const rows = [
  { name: "Word + character TF-IDF", metrics: study.baseline.metrics },
  ...Object.entries(study.saved).map(([name, v]) => ({
    name,
    metrics: v.metrics,
  })),
  { name: "Always all labels", metrics: rule },
].sort((a, b) => b.metrics["Macro F1"] - a.metrics["Macro F1"]);
export const archivedNetworks = historical.models;
export const archivedXlmr = historical.models["XLM-R (fine-tuned)"].metrics;
export const bestCheckpoint = [...models].sort((a,b)=>study.saved[b].metrics["Macro F1"]-study.saved[a].metrics["Macro F1"])[0];
export { study, browser, manifest };
