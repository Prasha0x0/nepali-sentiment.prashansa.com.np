# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.7.1", "transformers==4.57.3", "accelerate>=1,<2",
#   "sentencepiece>=0.2,<0.3", "emoji==2.15.0", "scikit-learn==1.8.0",
# ]
# ///
"""Optional Linux GPU environment, separate from the default CPU installation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == "__main__":
    from sentiment.optional_xlmr import main

    main()
