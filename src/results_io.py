"""Location of the results."""

import os

RESULTS = os.environ.get("ARROWSUM_RESULTS", os.path.join("..", "results"))
