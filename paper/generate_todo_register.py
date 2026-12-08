"""Build a CSV inventory of manuscript TODO placeholders."""

from __future__ import annotations

import csv
import os
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "todo_register.csv"
PREFIX = r"\todo{"


def extract_placeholders(source: str) -> list[tuple[int, str]]:
    """Return (1-based line, body) pairs, supporting nested TeX braces."""
    found = []
    cursor = 0
    while True:
        start = source.find(PREFIX, cursor)
        if start < 0:
            break
        body_start = start + len(PREFIX)
        depth = 1
        index = body_start
        while index < len(source) and depth:
            char = source[index]
            if char == "\\":
                index += 2
                continue
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
            index += 1
        if depth:
            line = source.count("\n", 0, start) + 1
            raise ValueError(f"unclosed \\todo{{ at line {line}")
        line = source.count("\n", 0, start) + 1
        body = source[body_start:index - 1].strip()
        # Empty \\todo{} occurs as explanatory prose in the abstract; it is
        # not a manuscript field to be filled and should not enter the register.
        if body:
            found.append((line, body))
        cursor = index
    return found


def build_rows() -> list[dict[str, object]]:
    files = [ROOT / "main.tex", *sorted((ROOT / "sections").glob("*.tex"))]
    rows = []
    for path in files:
        content = path.read_text(encoding="utf-8")
        for line, placeholder in extract_placeholders(content):
            rows.append({
                "source_file": path.relative_to(ROOT).as_posix(),
                "line": line,
                "placeholder": placeholder,
            })
    return rows


def write_register(output: Path = OUTPUT) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = build_rows()
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=("source_file", "line", "placeholder"),
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, output)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    return len(rows)


if __name__ == "__main__":
    count = write_register()
    print(f"Wrote {count} manuscript placeholders to {OUTPUT}")
