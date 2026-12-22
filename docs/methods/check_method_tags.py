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

    if errors:
        print(f"\nFAILED: {errors} @method tag error(s).", file=sys.stderr)
        return 1
    print(f"\nPASSED: {len(doc_refs)} @method reference(s) verified against Rust source.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
