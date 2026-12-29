"""Repeat the independent fits and rebuild the summary."""

import subprocess
import sys

from .models import RNN_CONFIGS


def main():
    for name in RNN_CONFIGS:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "sentiment.train",
                "--model",
                name,
                "--out",
                "results/runs",
                "--seeds",
                *map(str, range(42, 52)),
            ],
            check=True,
        )
    subprocess.run([sys.executable, "-m", "sentiment.study"], check=True)


if __name__ == "__main__":
    main()
