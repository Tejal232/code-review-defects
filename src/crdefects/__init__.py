"""crdefects: code-review assistant with honest defect localisation.

Ground truth comes from historical fix pairs (bug-introducing commit vs the
later fixing commit), so file/function/line localisation is checkable without
human labels, and the temporal holdout in :mod:`crdefects.holdout` makes the
evaluation robust to public-benchmark contamination of LLM training data.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
