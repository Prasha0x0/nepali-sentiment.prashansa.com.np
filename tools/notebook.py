"""Execute the output-free notebook from the checkout, in cell order."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument(
    "--full",
    action="store_true",
    help="Use the complete training split and early stopping.",
)
args = parser.parse_args()
notebook = json.loads(Path("notebooks/train.ipynb").read_text())
code = []
for cell in notebook["cells"]:
    if cell["cell_type"] == "code":
        assert cell["outputs"] == [] and cell["execution_count"] is None
        code.append("".join(cell["source"]))
subprocess.run(
    [sys.executable, "-c", "\n\n".join(code)],
    check=True,
    env={**os.environ, "SENTIMENT_SMOKE": "" if args.full else "1"},
)
