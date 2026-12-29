import os
from pathlib import Path

HOME = Path(os.environ.get("SPN_HOME", Path(__file__).resolve().parents[1] / "spn")).resolve()
DATA = Path(os.environ.get("SPN_DATA", HOME.parent.parent / "chapter5/Chapter5_BRSC_H100/data"))

CONTEXT = {
    "adult": (25000, .25, .51),
    "census": (1024, .40, .30),
    "credit": (8192, 0, .03),
    "german": (600, 0, .05),
    "spam": (1024, 0, .24),
    "diabetes": (2048, .25, .06),
    "synthetic": (2048, .03, 1.0),
}
FIGURE2 = {
    "adult": (2048, .30, .255),
    "census": (1536, .30, .30),
    "diabetes": (2048, .20, .09),
    "synthetic": (2048, .03, 1.0),
}
FIGURE5 = {
    "adult": (2048, .33, .51),
    "census": (1536, .30, .30),
    "diabetes": (2048, .20, .045),
    "synthetic": (2048, .05, .75),
}
