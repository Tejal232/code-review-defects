import json

from crdefects.gitlog import CommitRecord, FileChange, FixPair, pairs_to_json, parse_fix_pairs, parse_numstat

DIFF = """diff --git a/pkg/service.py b/pkg/service.py
--- a/pkg/service.py
+++ b/pkg/service.py
@@ -3,4 +3,6 @@
 def f():
     a = 1
-    return a
+    b = 2
+    return b
diff --git a/pkg/util.py b/pkg/util.py
--- a/pkg/util.py
+++ b/pkg/util.py
@@ -100,2 +100,3 @@
 def g():
+    cleanup()
     return None
"""


def test_unified_diff_parser_maps_added_lines_to_new_file_numbers():
    lines = changed_lines_for(DIFF)
    assert lines["pkg/service.py"] == [5, 6]
    assert lines["pkg/util.py"] == [101]


def test_diff_parser_ignores_file_headers_and_deletions_only_hunks():
    deletion_only = "--- a/x.py\n+++ b/x.py\n@@ -1,2 +1,1 @@\n keep\n-gone\n"
    assert changed_lines_for(deletion_only) == {}


def test_numstat_parser_handles_binary_rows():
    changes = parse_numstat("3\t1\tsrc/a.py\n-\t-\tassets/logo.png\n")
    assert changes == [FileChange("src/a.py", 3, 1), FileChange("assets/logo.png", 0, 0)]


def test_fix_pairs_round_trip_through_json():
    pair = FixPair(
        repo="acme/api",
        bug=CommitRecord(
            sha="a" * 40, date="2023-01-01", subject="Rework parser", changes=(FileChange("src/p.py", 4, 1),)
        ),
        fix=CommitRecord(sha="c" * 40, date="2023-04-01", subject="Fix crash", changes=(FileChange("src/p.py", 2, 1),)),
    )
    restored = parse_fix_pairs(pairs_to_json([pair]))
    assert restored == [pair]
    assert pair.case_id == "acme/api:aaaaaaa->ccccccc"
    assert pair.gold_files == frozenset({"src/p.py"})
    assert json.loads(pairs_to_json([pair]))[0]["repo"] == "acme/api"


def changed_lines_for(diff_text: str) -> dict[str, list[int]]:
    from crdefects.gitlog import changed_lines_from_unified

    return changed_lines_from_unified(diff_text)
