"""Little-endian tensor bundles. Offsets are in bytes, states in reading order."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from .clean import EMOJI_NAMES, clean_text
from .data import token_ids
from .metrics import LABEL_NAMES, probs_to_labels
from .models import RNN_CONFIGS, make_model

PUBLIC = Path("site/public/data")
SITE = Path("site/src/data")
DEMO_ATOL = 1e-4


def compact(path, value):
    path.write_text(json.dumps(value, separators=(",", ":"), ensure_ascii=False) + "\n")


def check_demonstrations(arrays, states, examples, expected_examples, ref):
    manifest = json.loads((PUBLIC / "manifest.json").read_text())
    reference_states = (PUBLIC / "states.bin").read_bytes()
    expected_file = manifest["files"]["states.bin"]
    if (
        len(states) != len(reference_states)
        or len(reference_states) != expected_file["bytes"]
        or hashlib.sha256(reference_states).hexdigest() != expected_file["sha256"]
    ):
        raise ValueError("Demonstration state byte count or reference SHA-256 differs")

    expected_arrays = [a for a in manifest["arrays"] if a["file"] == "states.bin"]
    if len(arrays) != len(expected_arrays) or len(arrays) != 7 * len(RNN_CONFIGS):
        raise ValueError("Unexpected number of demonstration state arrays")
    if manifest["thresholds"] != {
        n: ref["models"][n]["thresholds"] for n in RNN_CONFIGS
    }:
        raise ValueError("Demonstration decision thresholds differ")

    max_state_error = 0.0
    for actual, expected in zip(arrays, expected_arrays, strict=True):
        name = actual["name"]
        if actual != {k: v for k, v in expected.items() if k != "sha256"}:
            raise ValueError(f"{name}: demonstration state metadata differs")
        start = expected["offset"]
        stop = (
            start
            + int(np.prod(expected["shape"])) * np.dtype(expected["type"]).itemsize
        )
        reference_slice = reference_states[start:stop]
        if hashlib.sha256(reference_slice).hexdigest() != expected["sha256"]:
            raise ValueError(f"{name}: reference array SHA-256 differs")
        fresh = np.frombuffer(states[start:stop], dtype="<f4").reshape(
            expected["shape"]
        )
        saved = np.frombuffer(reference_slice, dtype="<f4").reshape(expected["shape"])
        max_state_error = max(max_state_error, compare_numeric(fresh, saved, name))

    max_probability_error = 0.0
    for i, (actual, expected) in enumerate(
        zip(examples, expected_examples, strict=True)
    ):
        for key in ("text", "ids", "unknown"):
            if actual[key] != expected[key]:
                raise ValueError(f"Example {i}: demonstration {key} differs")
        if actual["models"].keys() != expected["models"].keys():
            raise ValueError(f"Example {i}: demonstration models differ")
        for name, model in actual["models"].items():
            saved = expected["models"][name]
            if model["labels"] != saved["labels"]:
                raise ValueError(f"{i}/{name}: demonstration label decisions differ")
            max_probability_error = max(
                max_probability_error,
                compare_numeric(
                    model["probs"],
                    saved["probs"],
                    f"{i}/{name} probabilities",
                    shape=(len(LABEL_NAMES),),
                ),
            )
    return reference_states, max_state_error, max_probability_error


def compare_numeric(actual, expected, name, shape=None):
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    if actual.shape != expected.shape or (shape is not None and actual.shape != shape):
        raise ValueError(f"{name}: demonstration dimensions differ")
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError(f"{name}: non-finite demonstration values")
    error = float(np.max(np.abs(actual - expected)))
    if error > DEMO_ATOL:
        raise ValueError(
            f"{name}: maximum absolute error {error:g} exceeds {DEMO_ATOL:g}"
        )
    return error


def export(vocab, ref, public=PUBLIC, site=SITE, *, states_only=False):
    published_examples = (SITE / "examples.json").read_bytes()
    expected_examples = json.loads(published_examples)
    if len(expected_examples) != 7 or ref["examples"] != [
        ex["text"] for ex in expected_examples
    ]:
        raise ValueError("Expected the seven published demonstration examples")

    buffers = {}
    arrays = []

    def add(file, name, array, dtype, source):
        buf = buffers.setdefault(file, bytearray())
        a = np.asarray(array, dtype=dtype)
        arrays.append(
            {
                "file": file,
                "name": name,
                "type": dtype,
                "shape": list(a.shape),
                "offset": len(buf),
                "scale": 1,
                "source": source,
            }
        )
        buf.extend(a.tobytes())

    examples = [
        {"text": text, "ids": token_ids(clean_text(text), vocab), "models": {}}
        for text in ref["examples"]
    ]
    for example in examples:
        example["unknown"] = [index == 1 for index in example["ids"]]
    for name in RNN_CONFIGS:
        path = Path("models") / (name.lower().replace("-", "") + ".safetensors")
        state = load_file(path)
        if not states_only:
            for key, t in sorted(state.items()):
                for suffix, dt in [("32", "<f4"), ("16", "<f2")]:
                    add(
                        "weights" + suffix + ".bin",
                        name + "/" + key,
                        t.numpy(),
                        dt,
                        str(path),
                    )
        model = make_model(name, state["embedding.weight"].shape[0]).eval()
        model.load_state_dict(state)
        with torch.inference_mode():
            for i, ex in enumerate(examples):
                ids = torch.tensor([ex["ids"]])
                probs = model(ids, torch.tensor([ids.shape[1]])).sigmoid().numpy()
                hidden = model.rnn(model.embedding(ids))[0][0].numpy()
                selected = probs_to_labels(
                    probs, np.array(ref["models"][name]["thresholds"])
                )[0]
                labels = " + ".join(v for v, yes in zip(LABEL_NAMES, selected) if yes)
                add("states.bin", f"{i}/{name}", hidden, "<f4", str(path))
                ex["models"][name] = {"probs": probs[0].tolist(), "labels": labels}
    state_arrays = [a for a in arrays if a["file"] == "states.bin"]
    states, state_error, probability_error = check_demonstrations(
        state_arrays, buffers["states.bin"], examples, expected_examples, ref
    )
    if states_only:
        print(
            f"Seven demonstrations match within {DEMO_ATOL:g}. "
            f"Maximum state error {state_error:g}, probability error {probability_error:g}."
        )
        return
    buffers["states.bin"] = states
    compact(
        site / "cleaning.json",
        [
            {"input": text, "cleaned": clean_text(text)}
            for text in ["भोलि १० बजे।", "योred_heartfolded_hands", "मन पर्‍यो।"]
        ],
    )
    buf = buffers.setdefault("vocabulary.bin", bytearray())
    assert len(set(vocab.values())) == len(vocab)
    for key, index in sorted(vocab.items()):
        buf.extend(struct.pack("<QI", int(key, 16), index))
    arrays.append(
        {
            "file": "vocabulary.bin",
            "name": "vocabulary",
            "type": "uint64le hash + uint32le id",
            "shape": [len(vocab)],
            "offset": 0,
            "scale": 1,
            "source": "models/visible_lookup.json",
        }
    )
    for entry in arrays:
        buffer = buffers[entry["file"]]
        length = (
            12 * entry["shape"][0]
            if entry["file"] == "vocabulary.bin"
            else int(np.prod(entry["shape"])) * np.dtype(entry["type"]).itemsize
        )
        start = entry["offset"]
        entry["sha256"] = hashlib.sha256(buffer[start : start + length]).hexdigest()
    files = {}
    for name, buf in buffers.items():
        (public / name).write_bytes(buf)
        files[name] = {"bytes": len(buf), "sha256": hashlib.sha256(buf).hexdigest()}
    compact(
        public / "manifest.json",
        {
            "files": files,
            "byte_order": "little",
            "lab_weights": "weights16.bin",
            "parity_weights": "weights32.bin",
            "state_layout": "token,unit (forward then backward for Bi-LSTM)",
            "arrays": arrays,
            "thresholds": {n: ref["models"][n]["thresholds"] for n in RNN_CONFIGS},
        },
    )
    (site / "examples.json").write_bytes(published_examples)
    compact(public / "emoji-names.json", EMOJI_NAMES)


def generate(states_only=False):
    torch.set_num_threads(1)
    vocab = json.loads(Path("models/visible_lookup.json").read_text())
    reference = json.loads(Path("models/reference.json").read_text())
    export(vocab, reference, states_only=states_only)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--states-only",
        action="store_true",
        help="Compare fresh demonstrations against the published reference without writing files",
    )
    generate(parser.parse_args().states_only)
