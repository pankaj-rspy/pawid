"""Pet photo re-identification."""

import os

# Data-loading processes. Low by default for a small laptop; Kaggle uses every core.
WORKERS = int(os.environ.get("PAWID_WORKERS", 3))
