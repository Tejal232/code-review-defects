"""CLI: ``crdefects eval`` (runs today) and ``crdefects ingest`` (needs git)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from crdefects.gitlog import load_fix_pairs, save_fix_pairs
from crdefects.holdout import build_contamination_report, temporal_split
from crdefects.metrics import format_report, line_hit_rate, precision_at_k_files, top_k_file_accuracy


def evaluate_predictions(gold_path: str | Path, pred_path: str | Path, k: int = 5) -> dict[str, float]:
    """Score a predictions file against held-out fix pairs.

    Predictions JSON: ``{case_id: {"files": [ranked paths], "lines": {path: [ranked lines]}}}``
    """
    pairs = load_fix_pairs(gold_path)
    predictions: dict[str, dict[str, list]] = json.loads(Path(pred_path).read_text(encoding="utf-8"))

    gold_files = {p.case_id: set(p.gold_files) for p in pairs}
    ranked_files = {p.case_id: list(predictions.get(p.case_id, {}).get("files", [])) for p in pairs}
    gold_lines = {p.case_id: {path: set(lines) for path, lines in p.gold_lines.items()} for p in pairs}
    ranked_lines = {
        p.case_id: {path: list(lines) for path, lines in predictions.get(p.case_id, {}).get("lines", {}).items()}
        for p in pairs
    }
    return {
        f"top{k}_file_accuracy": top_k_file_accuracy(gold_files, ranked_files, k),
        f"precision@{k}_files": precision_at_k_files(gold_files, ranked_files, k),
        f"line_hit_rate@{k}": line_hit_rate(gold_lines, ranked_files, ranked_lines, k=k),
        "n_cases": float(len(pairs)),
    }

def cmd_eval(args: argparse.Namespace) -> int:
    scores = evaluate_predictions(args.gold, args.pred, k=args.k)
    print(format_report(scores))
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(scores, indent=2), encoding="utf-8")
    return 0

def cmd_holdout(args: argparse.Namespace) -> int:
    """Split mined pairs at the cutoff and emit the temporal-holdout gold set."""
    pairs = load_fix_pairs(args.pairs)
    train, holdout = temporal_split(pairs, args.cutoff)
    save_fix_pairs(holdout, args.out)
    print(f"train={len(train)} holdout={len(holdout)} cutoff={args.cutoff}")
    return 0

def cmd_contamination(args: argparse.Namespace) -> int:
    """Measure eval-vs-training n-gram leakage and print the report JSON."""
    pairs = load_fix_pairs(args.pairs)
    blobs = [Path(p).read_text(encoding="utf-8", errors="replace") for p in args.training_blob]
    report = build_contamination_report(pairs, blobs, cutoff=args.cutoff, threshold=args.threshold)
    print(json.dumps(report.as_dict(), indent=2))
    return 0

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="crdefects")
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("eval", help="score predictions against held-out fix pairs")
    p_eval.add_argument("--gold", required=True)
    p_eval.add_argument("--pred", required=True)
    p_eval.add_argument("--report")
    p_eval.add_argument("--k", type=int, default=5)
    p_eval.set_defaults(func=cmd_eval)

    p_hold = sub.add_parser("holdout", help="split mined pairs into train/eval by fix date")
    p_hold.add_argument("--pairs", required=True)
    p_hold.add_argument("--cutoff", required=True)
    p_hold.add_argument("--out", required=True)
    p_hold.set_defaults(func=cmd_holdout)

    p_cont = sub.add_parser("contamination", help="report n-gram leakage of eval pairs")
    p_cont.add_argument("--pairs", required=True)
    p_cont.add_argument("--training-blob", action="append", default=[])
    p_cont.add_argument("--cutoff", default="n/a")
    p_cont.add_argument("--threshold", type=float, default=0.5)
    p_cont.set_defaults(func=cmd_contamination)

    return parser

def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv if argv is not None else sys.argv[1:])
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
