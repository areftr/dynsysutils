"""dynsysutils distribution marker package."""

import warnings

warnings.filterwarnings(
    "ignore",
    message=r"Signature .* for <class 'numpy\.longdouble'>",
    category=UserWarning,
)
