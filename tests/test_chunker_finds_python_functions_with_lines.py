from crdefects.chunk import Chunk, chunk_python_source, language_for_path, tokenize_code

SOURCE = '''"""Module docstring."""


class Parser:
    """Doc."""

    def parse(self, text):
        return text.split()


def helper(value):
    return value * 2
'''


def test_chunker_finds_class_method_and_module_functions_with_real_line_numbers():
    chunks = chunk_python_source("src/parser.py", SOURCE)
    names = {chunk.name for chunk in chunks}
    assert {"Parser", "parse", "helper"} <= names
    helper = next(chunk for chunk in chunks if chunk.name == "helper")
    assert helper.start_line == 11
    assert helper.end_line == 12
    assert helper.doc_id == "src/parser.py:11"


def test_chunker_survives_broken_source_without_raising():
    assert chunk_python_source("bad.py", "def oops(:\n  pass") == []


def test_tokenizer_splits_identifiers_and_drops_literals():
    tokens = tokenize_code('parse_http_headers("raw value") + self.countErrors2')
    assert "parse" in tokens and "http" in tokens and "headers" in tokens
    assert "raw" not in tokens  # string literals are noise
    assert "count" in tokens and "errors" in tokens


def test_language_detection_by_suffix():
    assert language_for_path("a/B.java") == "java"
    assert language_for_path("pkg/mod.py") == "python"
    assert language_for_path("notes.md") is None


def test_chunk_is_addressable_by_path_and_start_line():
    chunk = Chunk("x.py", "f", 3, 9, "def f(): ...")
    assert chunk.doc_id == "x.py:3"
