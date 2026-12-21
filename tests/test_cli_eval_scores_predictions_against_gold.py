import json

from crdefects.cli import evaluate_predictions, main
from crdefects.gitlog import CommitRecord, FileChange, FixPair, save_fix_pairs


def test_cli_eval_scores_prediction_file_against_held_out_pairs(tmp_path):
    pair = FixPair(
        repo="acme/api",
        bug=CommitRecord(sha="a" * 40, date="2024-01-01", subject="Rework", changes=(FileChange("src/p.py", 2, 1),)),
        fix=CommitRecord(
            sha="c" * 40,
            date="2024-07-01",
            subject="Fix crash",
            changes=(FileChange("src/p.py", 1, 1),),
            changed_lines={"src/p.py": (12,)},
        ),
    )
    gold_path = tmp_path / "holdout_gold.json"
    pred_path = tmp_path / "predictions.json"
    save_fix_pairs([pair], gold_path)
    pred_path.write_text(
        json.dumps({pair.case_id: {"files": ["src/other.py", "src/p.py"], "lines": {"src/p.py": [13, 40]}}}),
        encoding="utf-8",
    )

    scores = evaluate_predictions(gold_path, pred_path, k=2)
    assert scores["top2_file_accuracy"] == 1.0
    assert scores["precision@2_files"] == 0.5
    assert scores["line_hit_rate@2"] == 1.0  # 13 within tolerance of gold 12
    assert scores["n_cases"] == 1.0

    report_path = tmp_path / "report.json"
    exit_code = main(
        ["eval", "--gold", str(gold_path), "--pred", str(pred_path), "--k", "2", "--report", str(report_path)]
    )
    assert exit_code == 0
    assert json.loads(report_path.read_text(encoding="utf-8"))["top2_file_accuracy"] == 1.0
