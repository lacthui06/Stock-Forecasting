# -*- coding: utf-8 -*-
"""Extract latex_code from generate_report.py, safely escape '_', and compile PDF via XeLaTeX."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

PROTECTED_ENV_PATTERN = re.compile(
    r"(\\begin\{(?:lstlisting|verbatim|equation\*?|align\*?|gather\*?)\}.*?\\end\{(?:lstlisting|verbatim|equation\*?|align\*?|gather\*?)\})",
    re.DOTALL,
)

PROTECTED_CMD_PATTERN = re.compile(
    r"(\\(?:label|ref|includegraphics|url|href|code)(?:\[[^\]]*\])?\{[^}]*\}(?:\{[^}]*\})?)",
    re.DOTALL,
)

MATH_ENV_PATTERN = re.compile(r"(\$\$[^$]+\$\$|\$[^$\n]+\$)")

AUX_EXTENSIONS = (".aux", ".toc", ".lof", ".lot", ".out", ".log")


def clean_latex_underscores(text: str) -> str:
    """Escape unescaped underscores in normal prose while preserving paths, labels, URLs, math, and code blocks."""
    parts = PROTECTED_ENV_PATTERN.split(text)
    for idx, chunk in enumerate(parts):
        if chunk.startswith((
            "\\begin{lstlisting}",
            "\\begin{verbatim}",
            "\\begin{equation",
            "\\begin{align",
            "\\begin{gather",
        )):
            continue
        subparts = PROTECTED_CMD_PATTERN.split(chunk)
        for j, sub in enumerate(subparts):
            if sub.startswith(("\\label", "\\ref", "\\includegraphics", "\\url", "\\href", "\\code")):
                subparts[j] = sub.replace("\\_", "_")
            else:
                math_parts = MATH_ENV_PATTERN.split(sub)
                for k, m in enumerate(math_parts):
                    if not m.startswith("$"):
                        math_parts[k] = re.sub(r"(?<!\\)_", r"\_", m)
                subparts[j] = "".join(math_parts)
        parts[idx] = "".join(subparts)
    return "".join(parts)


def extract_latex_source(generator_path: Path) -> str:
    """Extract LATEX_CODE raw string from generate_report.py."""
    content = generator_path.read_text(encoding="utf-8")
    match = re.search(r'LATEX_CODE\s*=\s*r"""(.*?)"""', content, re.DOTALL)
    if not match:
        raise ValueError(f"Could not find LATEX_CODE = r\"\"\"...\"\"\" in {generator_path}")
    return match.group(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove cached auxiliary files (.aux, .toc, .lof, .lot, .out, .log) before compiling.",
    )
    args = parser.parse_args()

    work_dir = Path(__file__).resolve().parent
    generator_path = work_dir / "generate_report.py"
    tex_path = work_dir / "report.tex"

    if not generator_path.is_file():
        print(f"Error: {generator_path} not found.", file=sys.stderr)
        sys.exit(1)

    raw_latex = extract_latex_source(generator_path)
    cleaned_latex = clean_latex_underscores(raw_latex)
    tex_path.write_text(cleaned_latex, encoding="utf-8")
    print(f"SUCCESS: {tex_path.name} generated ({len(cleaned_latex.splitlines())} lines).")

    if args.clean:
        for ext in AUX_EXTENSIONS:
            aux_file = work_dir / f"report{ext}"
            if aux_file.exists():
                aux_file.unlink()
                print(f"Cleaned old {aux_file.name}")

    has_cache = (work_dir / "report.aux").exists()
    passes = 2 if has_cache else 3

    for pass_idx in range(1, passes + 1):
        print(f"--- XeLaTeX Compile Pass {pass_idx}/{passes} ---")
        res = subprocess.run(
            ["xelatex", "-interaction=nonstopmode", tex_path.name],
            cwd=work_dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if res.returncode != 0:
            print(f"ERROR during Pass {pass_idx}!", file=sys.stderr)
            log_path = work_dir / "report.log"
            if log_path.exists():
                lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                bang_lines = [line for line in lines if line.startswith("!")]
                if bang_lines:
                    print("Key error line(s):", file=sys.stderr)
                    for b in bang_lines[:5]:
                        print(" ", b, file=sys.stderr)
                print("\n--- Tail of report.log ---", file=sys.stderr)
                print("\n".join(lines[-25:]), file=sys.stderr)
            sys.exit(1)

    print(f"SUCCESS: PDF compiled at {work_dir / 'report.pdf'}")


if __name__ == "__main__":
    main()
