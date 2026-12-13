"""Count the words the marker counts.

Extracts the main body between the WORDCOUNT markers and removes everything the
submission guidance excludes: tables, figures, captions, table notes, references
and appendices. Section headings are KEPT, since the guidance does not exclude them.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

TEX = Path(__file__).resolve().parent / "2026-AP-FT.tex"
START = r"==================== WORDCOUNT START"
END = r"==================== WORDCOUNT END"


def body(src: str) -> str:
    a = src.index(START)
    b = src.index(END)
    return src[a:b]


def strip(t: str) -> str:
    # Whole environments that are excluded from the count
    for env in ("figure", "table", "equation", "tabular"):
        t = re.sub(rf"\\begin{{{env}\*?}}.*?\\end{{{env}\*?}}", " ", t, flags=re.S)
    # Included table files are excluded from the count
    t = re.sub(r"\\input\{[^}]*\}", " ", t)
    # Comments
    t = re.sub(r"(?<!\\)%.*", " ", t)
    # Section headings: keep the argument text, drop the command
    t = re.sub(r"\\(sub)*section\*?\{([^}]*)\}", r" \2 ", t)
    # Cross-references count as one word each (they render as a number)
    t = re.sub(r"\\(ref|eqref|cite\w*)\{[^}]*\}", " ref ", t)
    t = t.replace("~", " ")
    # Inline maths counts as one token per $...$ group
    t = re.sub(r"\$[^$]*\$", " x ", t)
    # Remaining commands and braces
    t = re.sub(r"\\[a-zA-Z@]+\*?", " ", t)
    t = re.sub(r"[{}~\\]", " ", t)
    return t


def count(t: str) -> int:
    # A hyphenated or slashed compound is one word; a bare digit group is one word.
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9'’./-]*", t)
    return len(tokens)


def per_section(t: str) -> list[tuple[str, int]]:
    parts = re.split(r"\n\s*(?=[A-Z][a-z].*\n\n)", t)  # not used; kept simple below
    return parts and []


if __name__ == "__main__":
    src = TEX.read_text(encoding="utf-8")
    raw = body(src)

    # Per-section breakdown, using the section headings still present in the raw body
    chunks = re.split(r"\\section\{", raw)
    rows = []
    for ch in chunks[1:]:
        name = ch.split("}", 1)[0]
        rows.append((name, count(strip("\\section{" + ch))))

    total = sum(n for _, n in rows)
    width = max(len(n) for n, _ in rows)
    print()
    for name, n in rows:
        print(f"  {name:<{width}}  {n:>5}")
    print(f"  {'':<{width}}  {'-' * 5}")
    print(f"  {'TOTAL':<{width}}  {total:>5}")
    print(f"\n  limit 3,000 — {'OVER by ' + str(total - 3000) if total > 3000 else 'under by ' + str(3000 - total)}\n")
    sys.exit(0)
