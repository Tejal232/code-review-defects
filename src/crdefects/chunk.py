"""Function-level chunking and identifier-aware tokenisation for retrieval.

Python uses the stdlib ``ast``; Java uses ``javalang`` when installed. Each
chunk carries real line numbers so the evaluator can score line granularity.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass


_LANGUAGE_BY_SUFFIX = {".py": "python", ".java": "java"}

@dataclass(frozen=True)
class Chunk:
    """One function/method/class definition, addressable by file and lines."""

    path: str
    name: str
    start_line: int
    end_line: int
    code: str
    language: str = "python"

    @property
    def doc_id(self) -> str:
        return f"{self.path}:{self.start_line}"

def language_for_path(path: str) -> str | None:
    lowered = path.lower()
    for suffix, language in _LANGUAGE_BY_SUFFIX.items():
        if lowered.endswith(suffix):
            return language
    return None

def tokenize_code(text: str) -> list[str]:
    """Split code into lowercase sub-tokens, exploding camelCase/snake_case.

    Strings and comments are dropped so retrieval matches structure, not
    incidental literals.
    """
    text = re.sub(r"#[^\n]*|//[^\n]*|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'", " ", text)
    parts = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+", text)
    tokens: list[str] = []
    for part in parts:
        for sub in re.findall(r"[A-Z]+(?![a-z])|[A-Z][a-z]*|[a-z]+|\d+", part):
            tokens.append(sub.lower())
    return tokens

def chunk_python_source(path: str, source: str) -> list[Chunk]:
    """Return one Chunk per def/async def/class, inner classes and methods kept."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    lines = source.splitlines()
    chunks: list[Chunk] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = int(getattr(node, "lineno", 0))
            end = int(getattr(node, "end_lineno", None) or start)
            if start <= 0:
                continue
            code = "\n".join(lines[start - 1 : end])
            chunks.append(Chunk(path=path, name=node.name, start_line=start, end_line=end, code=code))
    return chunks

def java_chunking_available() -> bool:
    try:
        import javalang  # noqa: F401
    except ImportError:
        return False
    return True

def chunk_java_source(path: str, source: str) -> list[Chunk]:
    """Chunk Java methods/classes via a javalang AST walk.

    Builder task (week 1): parse ``source`` with ``javalang.parse.parse``,
    walk ``CompilationUnit`` for ClassDeclaration / MethodDeclaration /
    ConstructorDeclaration, read ``node.position`` and end line from the last
    token, and return Chunks with language="java".
    """
    raise NotImplementedError("Implement with javalang AST walk (see week-1 plan in README).")
