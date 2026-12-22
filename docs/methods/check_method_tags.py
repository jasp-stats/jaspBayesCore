#!/usr/bin/env python3
"""CI validator for `@method:<id>` code anchors in `docs/methods/*.md`.

Ensures every `[@method:<id>]` (or `` `@method:<id>` ``) reference in `docs/methods/`
resolves to an actual `// @method: <id>` anchor in `crates/jaspbayes-core/src/`,
preventing documentation-to-code link rot without relying on brittle line numbers.
"""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
DOCS_DIR = ROOT / "docs" / "methods"
SRC_DIR = ROOT / "crates" / "jaspbayes-core" / "src"

TAG_DEF_RE = re.compile(r"//\s*@method:\s*([a-z0-9][a-z0-9\-_]*)")
TAG_REF_RE = re.compile(r"@method:([a-z0-9][a-z0-9\-_]*)")
FN_DEF_RE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([A-Za-z0-9_]+)")


def collect_code_tags() -> dict[str, list[tuple[pathlib.Path, int, str]]]:
    found: dict[str, list[tuple[pathlib.Path, int, str]]] = {}
    for rs_file in sorted(SRC_DIR.rglob("*.rs")):
        lines = rs_file.read_text(encoding="utf-8").splitlines()
        for idx, line in enumerate(lines):
            m = TAG_DEF_RE.search(line)
            if not m:
                continue
            tag = m.group(1)
            fn_name = "<module-item>"
            for look in lines[idx + 1 : idx + 12]:
                fm = FN_DEF_RE.match(look)
                if fm:
                    fn_name = fm.group(1)
                    break
            found.setdefault(tag, []).append((rs_file.relative_to(ROOT), idx + 1, fn_name))
    return found


def collect_doc_refs() -> dict[str, list[tuple[pathlib.Path, int]]]:
    refs: dict[str, list[tuple[pathlib.Path, int]]] = {}
    for md_file in sorted(DOCS_DIR.glob("*.md")):
        lines = md_file.read_text(encoding="utf-8").splitlines()
        for idx, line in enumerate(lines):
            for m in TAG_REF_RE.finditer(line):
                tag = m.group(1)
                refs.setdefault(tag, []).append((md_file.relative_to(ROOT), idx + 1))
    return refs


def lint_github_math(md_files: list[pathlib.Path]) -> int:
    """Enforce GitHub Flavored Markdown + MathJax safety rules on all Methods docs."""
    errors = 0
    fence_re = re.compile(r"^[ \t]*```[^\n]*\n.*?^[ \t]*```[ \t]*$", re.MULTILINE | re.DOTALL)
    inline_code_re = re.compile(r"`[^`\n]+`")
    inline_math_re = re.compile(r"(?<!\\)\$(?!\s)([^\$\n]+?)(?<!\s)\$")
    # Hyphen directly attached to an opening or closing math delimiter (e.g. noncentral-$t$, $g$-prior)
    hyphen_open_re = re.compile(r"[A-Za-z0-9)-\]]-\$")
    hyphen_close_re = re.compile(r"(?<!\\)\$(?!\s)[^\$\n]+?(?<!\s)\$-[A-Za-z]")

    for md_file in md_files:
        raw = md_file.read_text(encoding="utf-8")
        rel = md_file.name
        if re.search(r"\\operatorname\b", raw):
            print(f"ERROR: banned GitHub MathJax macro \\operatorname in {rel} (use \\mathrm{{...}})", file=sys.stderr)
            errors += 1

        stripped = inline_code_re.sub("", fence_re.sub("", raw))
        if "$$" in stripped:
            print(f"ERROR: raw $$ display math in {rel} (use fenced ```math blocks for GitHub safety)", file=sys.stderr)
            errors += 1

        for m in re.finditer(r"```math\n(.*?)```", raw, re.DOTALL):
            for tm in re.finditer(r"\\(?:text|texttt|textrm)\{([^}]*)\}", m.group(1)):
                if re.search(r"(?<!\\)_", tm.group(1)):
                    print(
                        f"ERROR: unescaped '_' inside text macro in math block of {rel}: {tm.group(0)}",
                        file=sys.stderr,
                    )
                    errors += 1

        for ln_no, line in enumerate(stripped.splitlines(), 1):
            if hyphen_open_re.search(line) or hyphen_close_re.search(line):
                print(f"ERROR: hyphen attached to inline $ in {rel}:{ln_no} -> {line.strip()[:100]}", file=sys.stderr)
                errors += 1
            is_table = line.strip().startswith("|")
            for m in inline_math_re.finditer(line):
                body = m.group(1)
                # GFM strips '\' before ANY ASCII punctuation inside inline $...$, and pairs '*' into italics!
                if re.search(r"\\[^A-Za-z\s]|\*", body):
                    print(
                        f"ERROR: GFM-unsafe backslash-punctuation or '*' in inline math at {rel}:{ln_no} -> ${body}$",
                        file=sys.stderr,
                    )
                    errors += 1
                for tm in re.finditer(r"\\(?:text|texttt|textrm)\{([^}]*)\}", body):
                    if "_" in tm.group(1):
                        print(
                            f"ERROR: '_' inside text macro in inline math at {rel}:{ln_no} -> {tm.group(0)}",
                            file=sys.stderr,
                        )
                        errors += 1
                if is_table and re.search(r"(?<!\\)\|", body):
                    print(f"ERROR: raw '|' in table inline math at {rel}:{ln_no} (use \\mid)", file=sys.stderr)
                    errors += 1
    return errors


def discover_all_method_docs() -> list[pathlib.Path]:
    docs = list(sorted(DOCS_DIR.glob("*.md")))
    workspace = ROOT.parents[1] if ROOT.parent.name == "tmp" else ROOT.parent
    wf = workspace / "python" / "packages" / "jasp-bayes" / "docs" / "WORKFLOWS.md"
    if wf.exists():
        docs.append(wf)
    mods = workspace / "python" / "modules"
    if mods.exists():
        docs.extend(sorted(mods.glob("jasp-*/docs/methods/*.md")))
    return docs


def main() -> int:
    code_tags = collect_code_tags()
    doc_refs = collect_doc_refs()

    errors = 0
    for tag, locs in sorted(code_tags.items()):
        if len(locs) > 1:
            print(f"ERROR: duplicate @method:{tag} definitions: {locs}", file=sys.stderr)
            errors += 1

    for tag, ref_locs in sorted(doc_refs.items()):
        if tag not in code_tags:
            first_f, first_ln = ref_locs[0]
            print(
                f"ERROR: broken @method:{tag} referenced at {first_f}:{first_ln} (not found in crates/jaspbayes-core/src)",
                file=sys.stderr,
            )
            errors += 1
        else:
            src_f, src_ln, fn_name = code_tags[tag][0]
            print(f"  OK  @method:{tag:<32} -> {src_f}:{src_ln} ({fn_name})")

    unreferenced = sorted(set(code_tags) - set(doc_refs))
    for tag in unreferenced:
        src_f, src_ln, fn_name = code_tags[tag][0]
        print(f"  NOTE unreferenced @method:{tag} at {src_f}:{src_ln} ({fn_name})")

    all_docs = discover_all_method_docs()
    errors += lint_github_math(all_docs)

    if errors:
        print(f"\nFAILED: {errors} @method / GitHub MathJax error(s).", file=sys.stderr)
        return 1
    print(f"\nPASSED: {len(doc_refs)} @method reference(s) and {len(all_docs)} GitHub MathJax doc(s) verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
