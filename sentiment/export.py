"""Little-endian tensor bundles. Offsets are in bytes, states in reading order."""

import argparse
import hashlib
import json
import struct
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from .clean import EMOJI_NAMES, clean_text
from .metrics import LABEL_NAMES, probs_to_labels
from .models import RNN_CONFIGS, make_model

PUBLIC = Path("site/public/data")
SITE = Path("site/src/data")


def compact(path, value):
    path.write_text(json.dumps(value, separators=(",", ":"), ensure_ascii=False) + "\n")


def export(c, ref, public=PUBLIC, site=SITE):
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
        {"text": text, "ids": c.ids(clean_text(text)), "models": {}}
        for text in ref["examples"]
    ]
    for example in examples:
        example["unknown"] = [index == 1 for index in example["ids"]]
    compact(
        site / "cleaning.json",
        [
            {"input": text, "cleaned": clean_text(text)}
            for text in ["भोलि १० बजे।", "योred_heartfolded_hands", "मन पर्‍यो।"]
        ],
    )
    for name in RNN_CONFIGS:
        path = Path("models") / (name.lower().replace("-", "") + ".safetensors")
        state = load_file(path)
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
    buf = buffers.setdefault("vocabulary.bin", bytearray())
    assert len(set(c.vocab.values())) == len(c.vocab)
    for key, index in sorted(c.vocab.items()):
        buf.extend(struct.pack("<QI", int(key, 16), index))
    arrays.append(
        {
            "file": "vocabulary.bin",
            "name": "vocabulary",
            "type": "uint64le hash + uint32le id",
            "shape": [len(c.vocab)],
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
    compact(site / "examples.json", examples)
    compact(public / "emoji-names.json", EMOJI_NAMES)


def generate(states_only=False):
    from .data import Corpus

    torch.set_num_threads(1)
    corpus = Corpus()
    corpus.use_checkpoint_lookup()
    reference = json.loads(Path("models/reference.json").read_text())
    if not states_only:
        export(corpus, reference)
        return
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        export(corpus, reference, tmp, tmp)
        states = (tmp / "states.bin").read_bytes()
        expected = json.loads((PUBLIC / "manifest.json").read_text())["files"][
            "states.bin"
        ]
        if hashlib.sha256(states).hexdigest() != expected["sha256"]:
            raise ValueError(
                "Generated demonstration states differ from the published manifest"
            )
        (PUBLIC / "states.bin").write_bytes(states)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--states-only", action="store_true")
    generate(parser.parse_args().states_only)
