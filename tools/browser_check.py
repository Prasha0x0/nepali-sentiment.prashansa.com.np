"""Run the TypeScript parity suite in headless Chromium."""

import subprocess
import sys

subprocess.run([sys.executable, "-m", "sentiment.export", "--states-only"], check=True)
subprocess.run(["npm", "ci", "--prefix", "tools/browser", "--no-audit"], check=True)
subprocess.run(
    [
        "tools/browser/node_modules/.bin/playwright",
        "install",
        "chromium",
        "--only-shell",
    ],
    check=True,
)
subprocess.run(["node", "tools/browser/check.mjs", *sys.argv[1:]], check=True)
