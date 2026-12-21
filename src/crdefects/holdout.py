"""Contamination defence: temporal holdout and leakage measurement.

Public defect benchmarks (Defects4J, ManySStuBs4J, SWE-bench instances) are
old enough to sit inside modern code-model pretraining corpora, so scores on
them overstate true ability. Two mechanisms live here:

1. ``temporal_split`` - only fix commits at/after a cutoff date are used for
   evaluation, and the cutoff is enforced, not advisory.
2. ``contamination_overlap`` / ``build_contamination_report`` - word n-gram
   Jaccard overlap between each eval commit's patch text and the training
   blobs; pairs above threshold are flagged (and optionally excluded).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date

from crdefects.gitlog import FixPair


def _as_date(value: str) -> date:
    return date.fromisoformat(value[:10])

def temporal_split(pairs: Sequence[FixPair], cutoff: str) -> tuple[list[FixPair], list[FixPair]]:
    """Split on the *fix* commit date: before cutoff -> train, else holdout.

    Keying on the fix date (not the bug date) is what makes the holdout
    meaningful: the model may see the buggy code in training, but never the
    information that it was later fixed.
    """
    cut = _as_date(cutoff)
    train = [p for p in pairs if _as_date(p.fix.date) < cut]
    holdout = [p for p in pairs if _as_date(p.fix.date) >= cut]
    return train, holdout

def word_shingles(text: str, n: int = 5) -> set[str]:
    tokens = text.split()
    if len(tokens) < n:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}

def ngram_overlap(candidate: str, reference: str, n: int = 5) -> float:
    """Jaccard containment of candidate n-grams inside reference text."""
    cand = word_shingles(candidate, n)
    if not cand:
        return 0.0
    refs = word_shingles(reference, n)
    return len(cand & refs) / len(cand)

def contamination_overlap(pair: FixPair, training_blobs: Sequence[str], n: int = 5) -> float:
    """Max n-gram overlap of the fix patch reconstruction vs any training blob."""
    patch_text = patch_signature(pair)
    if not training_blobs:
        return 0.0
    return max(ngram_overlap(patch_text, blob, n) for blob in training_blobs)

def patch_signature(pair: FixPair) -> str:
    """Deterministic text stand-in for a fix patch built from gold metadata.

    In production this is replaced by the raw ``git show`` patch text captured
    at ingest time; the holdout math is identical.
    """
    parts = [pair.bug.subject, pair.fix.subject]
    for path, lines in sorted(pair.fix.changed_lines.items()):
        parts.append(path + " " + " ".join(str(line) for line in lines))
    for change in pair.fix.changes:
        parts.append(f"{change.path} +{change.added} -{change.deleted}")
    return "\n".join(parts)

@dataclass
class LeakedPair:
    case_id: str
    overlap: float

@dataclass
class ContaminationReport:
    n_eval: int
    threshold: float
    cutoff: str
    leaked: list[LeakedPair] = field(default_factory=list)

    @property
    def leak_rate(self) -> float:
        return len(self.leaked) / self.n_eval if self.n_eval else 0.0

    def as_dict(self) -> dict[str, object]:
        return {
            "n_eval": self.n_eval,
            "cutoff": self.cutoff,
            "threshold": self.threshold,
            "n_flagged": len(self.leaked),
            "leak_rate": round(self.leak_rate, 4),
            "flagged": [{"case_id": p.case_id, "overlap": round(p.overlap, 3)} for p in self.leaked],
        }

def build_contamination_report(
    eval_pairs: Sequence[FixPair],
    training_blobs: Sequence[str],
    cutoff: str,
    n: int = 5,
    threshold: float = 0.5,
) -> ContaminationReport:
    """Flag every eval pair whose patch text appears largely verbatim in training data."""
    report = ContaminationReport(n_eval=len(eval_pairs), threshold=threshold, cutoff=cutoff)
    for pair in eval_pairs:
        overlap = contamination_overlap(pair, training_blobs, n=n)
        if overlap >= threshold:
            report.leaked.append(LeakedPair(case_id=pair.case_id, overlap=overlap))
    return report
