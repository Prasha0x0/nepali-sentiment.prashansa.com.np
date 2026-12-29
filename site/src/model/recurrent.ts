// The four checkpoints share the same hidden size and embedding width.
export type Model = "RNN" | "LSTM" | "Bi-LSTM" | "GRU";
type Entry = {
  file: string;
  name: string;
  type: string;
  shape: number[];
  offset: number;
};
export type Manifest = { arrays: Entry[]; thresholds: Record<Model, number[]> };
export const labels = ["Negative", "Positive", "Neutral"];
const size = 128;
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

export function cleaner(names: string[]) {
  const emoji = new RegExp(names.join("|"), "g");
  return (text: string, forDisplay = false) =>
    text
      .replaceAll("[सम्पर्क]", " ")
      .normalize("NFC")
      .replace(forDisplay ? /(?<![\u0900-\u097f])[\u200c\u200d]|[\u200c\u200d](?![\u0900-\u097f])/gu : /[\u200c\u200d]/gu, "")
      .replaceAll("\u093e\u0947", "\u094b")
      .replaceAll("\u093e\u0948", "\u094c")
      .replaceAll("\u0905\u093e", "\u0906")
      .toLowerCase()
      .replace(/https?:\/\/\S+|www\.\S+/gu, " ")
      .replace(emoji, " $& ")
      .replace(/[0-9\u0966-\u096f]+/gu, " ")
      .replace(/[^\u0900-\u0963\u0970-\u097f\u200c\u200da-z_\s]/gu, " ")
      .replace(/(?<![a-z])_+|_+(?![a-z])/gu, " ")
      .trim()
      .replace(/\s+/gu, " ");
}

export function hash(word: string) {
  let h = 0xcbf29ce484222325n;
  for (const byte of new TextEncoder().encode(word)) {
    h = BigInt.asUintN(64, (h ^ BigInt(byte)) * 0x100000001b3n);
  }
  return h;
}

export function vocabulary(buffer: ArrayBuffer) {
  const table = new Map<bigint, number>();
  const view = new DataView(buffer);
  for (let i = 0; i < buffer.byteLength; i += 12)
    table.set(view.getBigUint64(i, true), view.getUint32(i + 8, true));
  return table;
}

export function encode(cleaned: string, table: Map<bigint, number>) {
  return cleaned
    ? cleaned
        .split(" ")
        .slice(0, 40)
        .map((w) => table.get(hash(w)) ?? 1)
    : [1];
}

function half(bits: number) {
  const exponent = (bits >> 10) & 31,
    fraction = bits & 1023;
  const sign = bits >> 15 ? -1 : 1;
  return (
    sign *
    (exponent
      ? (1 + fraction / 1024) * 2 ** (exponent - 15)
      : fraction * 2 ** -24)
  );
}

export function loadWeights(
  manifest: Manifest,
  file: string,
  bytes: ArrayBuffer,
) {
  const weights = new Map<string, Float32Array>();
  const view = new DataView(bytes);
  for (const entry of manifest.arrays.filter((e) => e.file === file)) {
    const values = new Float32Array(entry.shape.reduce((a, b) => a * b, 1));
    for (let i = 0; i < values.length; i++)
      values[i] =
        entry.type === "<f4"
          ? view.getFloat32(entry.offset + 4 * i, true)
          : half(view.getUint16(entry.offset + 2 * i, true));
    weights.set(entry.name, values);
  }
  return weights;
}

export function select(probs: number[], thresholds: number[]) {
  const chosen = probs.map((p, j) => Number(p >= thresholds[j]));
  if (!chosen.includes(1)) chosen[probs.indexOf(Math.max(...probs))] = 1;
  return chosen;
}

function affine(matrix: Float32Array, x: Float32Array, bias: Float32Array) {
  const out = new Float32Array(bias);
  for (let r = 0; r < out.length; r++) {
    let sum = bias[r];
    for (let j = 0; j < x.length; j++) sum += matrix[r * x.length + j] * x[j];
    out[r] = sum;
  }
  return out;
}

export function forward(
  name: Model,
  input: number[],
  weights: Map<string, Float32Array>,
) {
  const get = (key: string) => weights.get(name + "/" + key)!;
  const ids = input.length ? input.slice(0, 40) : [1];
  const states = ids.map(
    () => new Float32Array(name === "Bi-LSTM" ? size * 2 : size),
  );
  const features = new Float32Array(states[0].length);
  for (const reverse of name === "Bi-LSTM" ? [false, true] : [false]) {
    const param = (key: string) =>
      get("rnn." + key + "_l0" + (reverse ? "_reverse" : ""));
    const h = new Float32Array(size),
      c = new Float32Array(size);
    for (let step = 0; step < ids.length; step++) {
      const i = reverse ? ids.length - step - 1 : step;
      const x = get("embedding.weight").subarray(
        ids[i] * size,
        (ids[i] + 1) * size,
      );
      const a = affine(param("weight_ih"), x, param("bias_ih"));
      const b = affine(param("weight_hh"), h, param("bias_hh"));
      const gate = (g: number, j: number) => a[g * size + j] + b[g * size + j];
      for (let j = 0; j < size; j++) {
        if (name === "RNN") h[j] = Math.tanh(gate(0, j));
        else if (name === "GRU") {
          const r = sigmoid(gate(0, j)),
            z = sigmoid(gate(1, j));
          h[j] =
            (1 - z) * Math.tanh(a[2 * size + j] + r * b[2 * size + j]) +
            z * h[j];
        } else {
          c[j] =
            sigmoid(gate(1, j)) * c[j] +
            sigmoid(gate(0, j)) * Math.tanh(gate(2, j));
          h[j] = sigmoid(gate(3, j)) * Math.tanh(c[j]);
        }
      }
      states[i].set(h, reverse ? size : 0);
    }
    features.set(h, reverse ? size : 0);
  }
  return {
    states,
    probs: Array.from(
      affine(get("classifier.weight"), features, get("classifier.bias")),
      sigmoid,
    ),
  };
}

/** Call on first lab interaction. The opening film can read states.bin alone. */
export async function loadLab(base = "/data/") {
  const read = async (name: string) => {
    const response = await fetch(base + name);
    if (!response.ok) throw new Error("Could not load " + name);
    return response;
  };
  const [manifest, names, bytes, vocabularyBytes]: [
    Manifest,
    string[],
    ArrayBuffer,
    ArrayBuffer,
  ] = await Promise.all([
    read("manifest.json").then((r) => r.json()),
    read("emoji-names.json").then((r) => r.json()),
    read("weights16.bin").then((r) => r.arrayBuffer()),
    read("vocabulary.bin").then((r) => r.arrayBuffer()),
  ]);
  const weights = loadWeights(manifest, "weights16.bin", bytes);
  const table = vocabulary(vocabularyBytes),
    clean = cleaner(names);
  return (input: string) => {
    const text = clean(input),
      tokens = text ? text.split(" ").slice(0, 40) : [];
    const ids = encode(text, table);
    const models = Object.fromEntries(
      (Object.keys(manifest.thresholds) as Model[]).map((name) => {
        const output = forward(name, ids, weights),
          thresholds = manifest.thresholds[name];
        return [
          name,
          { ...output, thresholds, selected: select(output.probs, thresholds) },
        ];
      }),
    );
    return { tokens, ids, unknown: ids.map((id) => id === 1), models };
  };
}
