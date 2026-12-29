import {
  cleaner,
  encode,
  forward,
  loadWeights,
  select,
  vocabulary,
  labels,
  type Manifest,
  type Model,
} from "../model/recurrent";
const get = <T extends HTMLElement>(id: string) =>
  document.getElementById(id) as T;
const field = get<HTMLTextAreaElement>("sentence"),
  slider = get<HTMLInputElement>("step"),
  button = get<HTMLButtonElement>("load-models");
const panels = Array.from(
  document.querySelectorAll<HTMLElement>("[data-model]"),
);
const scoreContext = get("score-context");
const savedScoresNotice =
  "These saved scores are for the previous food example. Choose “Load models and read” to score your text.";
let engine:
  | {
      clean: ReturnType<typeof cleaner>;
      vocab: ReturnType<typeof vocabulary>;
      weights: ReturnType<typeof loadWeights>;
      manifest: Manifest;
    }
  | undefined;
let readings: ReturnType<typeof forward>[] = [];
let words: string[] = [],
  ids: number[] = [],
  timer = 0;
async function resource(path: string) {
  const response = await fetch("/data/" + path);
  if (!response.ok) throw Error("Missing model resource");
  return response;
}
const previousWord = get<HTMLButtonElement>("prev-word");
const nextWord = get<HTMLButtonElement>("next-word");
for (const [control,delta] of [[previousWord,-1],[nextWord,1]] as const) {
  control.addEventListener("click", () => {
    slider.valueAsNumber += delta;
    inspect();
    if(control.disabled) slider.focus();
  });
}
function inspect() {
  const step = Number(slider.value) - 1;
  get("position").textContent = step + 1 + " / " + ids.length;
  previousWord.disabled = step <= 0;
  nextWord.disabled = step >= ids.length-1;
  get("word-proof").textContent=words[step] || "∅";
  get("word-lookup").textContent=ids[step]===1 ? "Unknown word · shared embedding" : "In the saved lookup";
  const tokens = get("tokens");
  tokens.replaceChildren();
  ids.forEach((id, i) => {
    const el = document.createElement("span");
    el.lang = "ne";
    el.textContent = (words[i] || "∅") + (id === 1 ? " · unknown" : "");
    if (step === i) el.className = "current";
    tokens.append(el);
  });
  panels.forEach((panel, m) => {
    const { states } = readings[m],
      canvas = panel.querySelector("canvas")!,
      c = canvas.getContext("2d")!;
    canvas.hidden = false;
    const values = states[step];
    panel.querySelector(".read-state")!.textContent =
      "Word " + (step+1) + " · hidden-state range " + Math.min(...values).toFixed(3) + " to " + Math.max(...values).toFixed(3);
    slider.setAttribute("aria-valuetext", (step+1)+" of "+ids.length+", "+(words[step]||"unknown"));
    const w = canvas.width,
      h = canvas.height;
    c.fillStyle = "#201c19";
    c.fillRect(0, 0, w, h);
    const width = states[0].length,
      space = (w - 30) / ids.length;
    for (let unit = 0; unit < width; unit++) {
      const center = width > 128 ? (unit < 128 ? 0.29 : 0.72) : 0.5;
      const base = center * h + ((unit % 128) / 127 - 0.5) * h * 0.18;
      c.beginPath();
      c.strokeStyle = unit < 128 ? "#edb65d70" : "#cfbddc80";
      c.moveTo(15, base);
      states.forEach((vec, i) =>
        c.lineTo(
          15 + (i + 1) * space,
          base - vec[unit] * h * (width > 128 ? 0.21 : 0.42),
        ),
      );
      c.stroke();
    }
    const x = 15 + (step + 1) * space;
    c.beginPath();
    c.strokeStyle = "#fff4cc";
    c.moveTo(x, 0);
    c.lineTo(x, h);
    c.stroke();
  });
}
function read() {
  if (!engine) return;
  const clean = engine.clean(field.value);
  const modelWords = clean ? clean.split(" ") : [];
  const displayWords = engine.clean(field.value, true).split(" ");
  words = modelWords.map((word, i) =>
    displayWords[i]?.replace(/[\u200c\u200d]/gu, "") === word ? displayWords[i] : word,
  );
  ids = encode(clean, engine.vocab);
  const known = ids.filter((id) => id !== 1).length;
  const coverage = modelWords.length
    ? known + " of " + ids.length + (ids.length === 1 ? " word known." : " words known.") +
      (modelWords.length > ids.length ? " Only the first " + ids.length + " cleaned tokens were read." : "")
    : "0 words known. With no words left after cleaning, the models read one unknown token.";
  scoreContext.textContent = coverage + (known === 0
    ? " The networks recognized no words, so these raw scores tell you nothing about the sentiment. Inputs with the same sequence of unknown IDs give identical scores."
    : "");
  scoreContext.parentElement!.toggleAttribute("data-no-known", known === 0);
  readings = panels.map((panel) => {
    const model = panel.dataset.model as Model,
      result = forward(model, ids, engine!.weights);
    const choices = select(result.probs, engine!.manifest.thresholds[model]);
    panel.querySelectorAll(".selected").forEach((cell,i)=>cell.textContent=choices[i] ? "Yes" : "No");
    panel.querySelector(".decision")!.textContent = labels
      .filter((_, i) => choices[i])
      .join(" + ");
    panel
      .querySelectorAll(".prob")
      .forEach((td, i) => (td.textContent = result.probs[i].toFixed(3)));
    return result;
  });
  slider.max = String(ids.length);
  slider.value = slider.max;
  slider.disabled = false;
  inspect();
  get("lab-status").textContent =
    words.length > ids.length
      ? "Showing the first " + ids.length + " tokens."
      : "Computed locally.";
}
button.addEventListener("click", async () => {
  button.disabled = true;
  get("lab-status").textContent = "Loading the saved weights…";
  try {
    const [manifest, names, vocab, weights] = await Promise.all([
      resource("manifest.json").then((r) => r.json()),
      resource("emoji-names.json").then((r) => r.json()),
      resource("vocabulary.bin").then((r) => r.arrayBuffer()),
      resource("weights32.bin").then((r) => r.arrayBuffer()),
    ]);
    engine = {
      manifest,
      clean: cleaner(names),
      vocab: vocabulary(vocab),
      weights: loadWeights(manifest, "weights32.bin", weights),
    };
    read();
    button.hidden = true;
  } catch {
    get("lab-status").textContent = "Could not load the models. Try again.";
    button.disabled = false;
  }
});
field.addEventListener("input", () => {
  get("meaning").textContent="";
  clearTimeout(timer);
  if (!engine) {
    scoreContext.textContent = savedScoresNotice;
    return;
  }
  scoreContext.textContent = "Showing the previous scores while this edit is processed.";
  timer = window.setTimeout(read, 120);
});
slider.addEventListener("input", inspect);
document
  .querySelectorAll<HTMLButtonElement>("[data-example],[data-key]")
  .forEach((b) =>
    b.addEventListener("click", () => {
      get("meaning").textContent=b.dataset.meaning || "";
      if (b.dataset.example) field.value = b.dataset.example;
      else
        field.setRangeText(
          " " + b.dataset.key + " ",
          field.selectionStart,
          field.selectionEnd,
          "end",
        );
      clearTimeout(timer);
      if (engine) read();
      else scoreContext.textContent = savedScoresNotice;
      field.focus();
    }),
  );

field.closest(".lab")?.setAttribute("data-ready", "");
