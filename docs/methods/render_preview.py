#!/usr/bin/env python3
"""Zero-dependency local HTML + KaTeX previewer for Methods & Formulas Markdown docs.

Protects code blocks and LaTeX math (`$$...$$` and `$...$`) *before* Markdown-to-HTML
conversion so underscores, backslashes, and `\\begin{cases}` are never mangled, resolves
`@method:<id>` references into clickable code badges via `check_method_tags.py`, writes
standalone preview HTML to `/tmp/jaspbayes-methods-preview/`, and opens it in your browser.

Usage:
    python3 docs/methods/render_preview.py                  # render pilot bundle & open 01-ttests
    python3 docs/methods/render_preview.py path/to/file.md  # render any single .md file & open it
    python3 docs/methods/render_preview.py --no-open        # render without launching browser
"""

from __future__ import annotations

import argparse
import html
import pathlib
import re
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
CORE_ROOT = HERE.parents[1]
OUT_DIR = pathlib.Path(tempfile.gettempdir()) / "jaspbayes-methods-preview"

sys.path.insert(0, str(HERE))
import check_method_tags  # noqa: E402

# Default bundle: auto-discovers all Tier 1 chapters, jasp-bayes WORKFLOWS, and all Tier 2 cards
def default_bundle() -> list[tuple[str, pathlib.Path]]:
    items: list[tuple[str, pathlib.Path]] = [("Manual Index", HERE / "README.md")]
    for chap in sorted(HERE.glob("[0-9][0-9]-*.md")):
        # Read first H1 title for nice nav label
        first_h1 = next(
            (ln[2:].strip() for ln in chap.read_text(encoding="utf-8").splitlines() if ln.startswith("# ")),
            chap.stem,
        )
        short = first_h1.replace("Chapter ", "").split("—")
        lbl = f"{short[0].strip()} — {short[1].strip()}" if len(short) >= 2 else first_h1
        if len(lbl) > 30:
            lbl = lbl[:29].rstrip() + "…"
        items.append((lbl, chap))
    workspace = CORE_ROOT.parents[1] if CORE_ROOT.parent.name == "tmp" else CORE_ROOT.parent
    workflows = workspace / "python" / "packages" / "jasp-bayes" / "docs" / "WORKFLOWS.md"
    if workflows.exists():
        items.append(("jasp-bayes Workflows", workflows))
    modules_dir = workspace / "python" / "modules"
    if modules_dir.exists():
        for card in sorted(modules_dir.glob("jasp-*/docs/methods/*.md")):
            items.append((f"Card: {card.stem}", card))
    return [(lbl, p) for lbl, p in items if p.exists()]


def _protect(pattern: re.Pattern[str], text: str, store: list[str], prefix: str) -> str:
    def repl(m: re.Match[str]) -> str:
        idx = len(store)
        store.append(m.group(0))
        return f"\x00{prefix}{idx}\x00"

    return pattern.sub(repl, text)


FENCE_RE = re.compile(r"^```([^\n]*)\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)
DISPLAY_MATH_RE = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
INLINE_MATH_RE = re.compile(r"(?<!\\)\$(?!\s)([^\$\n]+?)(?<!\s)\$")
LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
ITALIC_RE = re.compile(r"(?<!\*)\*([^*\n]+?)\*(?!\*)")
METHOD_TAG_RE = re.compile(r"@method:([a-z0-9][a-z0-9\-_]*)")


def _slug(title: str) -> str:
    s = re.sub(r"\x00[A-Z]+\d+\x00", "", title)
    s = re.sub(r"[^a-zA-Z0-9\s\-]", "", s).strip().lower()
    return re.sub(r"\s+", "-", s)


def _render_inline(
    text: str,
    *,
    code_store: list[str],
    math_store: list[str],
    code_tags: dict[str, list[tuple[pathlib.Path, int, str]]],
    md_to_html: dict[str, str],
) -> str:
    # Escape raw HTML outside protected placeholders
    out = html.escape(text, quote=False)

    # Links [label](href)
    def link_repl(m: re.Match[str]) -> str:
        lbl, href = m.group(1), m.group(2)
        base = pathlib.Path(href.split("#")[0]).name
        if base in md_to_html:
            anchor = f"#{href.split('#')[1]}" if "#" in href else ""
            href = md_to_html[base] + anchor
        return f'<a href="{html.escape(href, quote=True)}">{lbl}</a>'

    out = LINK_RE.sub(link_repl, out)
    out = BOLD_RE.sub(r"<strong>\1</strong>", out)
    out = ITALIC_RE.sub(r"<em>\1</em>", out)

    def render_method_badge(tag: str) -> str:
        locs = code_tags.get(tag)
        if not locs:
            return f'<code class="method-badge missing">@method:{html.escape(tag)}</code>'
        rel_path, line_no, fn_name = locs[0]
        abs_path = (CORE_ROOT / rel_path).resolve()
        href = f"zed://file/{abs_path}:{line_no}"
        tip = f"{rel_path}:{line_no} ({fn_name})"
        return (
            f'<a class="method-badge" href="{html.escape(href, quote=True)}" '
            f'title="{html.escape(tip, quote=True)}">'
            f'@method:{html.escape(tag)}<span class="badge-fn"> · {html.escape(fn_name)}</span></a>'
        )

    # Bare @method:<id> outside backticks (must run BEFORE restore_code so badges aren't re-matched)
    out = METHOD_TAG_RE.sub(lambda m: render_method_badge(m.group(1)), out)

    # Restore inline code (turning `@method:<id>` into rich clickable badges)
    def restore_code(m: re.Match[str]) -> str:
        raw = code_store[int(m.group(1))]
        inner = raw[1:-1]
        mm = METHOD_TAG_RE.fullmatch(inner)
        if mm:
            return render_method_badge(mm.group(1))
        return f"<code>{html.escape(inner)}</code>"

    out = re.sub(r"\x00CODE(\d+)\x00", restore_code, out)

    # Restore inline and embedded display math intact for KaTeX auto-render
    out = re.sub(r"\x00MATH(\d+)\x00", lambda m: html.escape(math_store[int(m.group(1))], quote=False), out)
    out = re.sub(
        r"\x00DMATH(\d+)\x00",
        lambda m: f'<div class="math-block">{html.escape(math_store[int(m.group(1))], quote=False)}</div>',
        out,
    )
    return out


def markdown_to_html(
    md_text: str,
    *,
    code_tags: dict[str, list[tuple[pathlib.Path, int, str]]],
    md_to_html: dict[str, str],
) -> str:
    fence_store: list[str] = []
    code_store: list[str] = []
    math_store: list[str] = []

    # 1. Protect fenced code blocks first, then inline code, then display math, then inline math
    text = _protect(FENCE_RE, md_text, fence_store, "FENCE")
    text = _protect(INLINE_CODE_RE, text, code_store, "CODE")
    text = _protect(DISPLAY_MATH_RE, text, math_store, "DMATH")
    text = _protect(INLINE_MATH_RE, text, math_store, "MATH")

    def inline(s: str) -> str:
        return _render_inline(
            s,
            code_store=code_store,
            math_store=math_store,
            code_tags=code_tags,
            md_to_html=md_to_html,
        )

    lines = text.splitlines()
    n = len(lines)
    i = 0
    parts: list[str] = []

    def is_table_sep(line: str) -> bool:
        s = line.strip()
        if "|" not in s:
            return False
        cells = [c.strip() for c in s.strip("|").split("|")]
        return bool(cells) and all(re.fullmatch(r":?-{3,}:?", c) for c in cells)

    def parse_alignments(line: str) -> list[str]:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        aligns: list[str] = []
        for c in cells:
            if c.startswith(":") and c.endswith(":"):
                aligns.append("center")
            elif c.endswith(":"):
                aligns.append("right")
            else:
                aligns.append("left")
        return aligns

    def split_row(line: str) -> list[str]:
        return [c.strip() for c in line.strip().strip("|").split("|")]

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Fenced code block placeholder (rendering ```math via KaTeX display block)
        fm = re.fullmatch(r"\x00FENCE(\d+)\x00", stripped)
        if fm:
            raw_fence = fence_store[int(fm.group(1))]
            m_f = FENCE_RE.match(raw_fence)
            lang = m_f.group(1).strip() if m_f else ""
            body = m_f.group(2) if m_f else raw_fence
            if lang.lower() == "math":
                parts.append(f'<div class="math-block">$$\n{html.escape(body.strip(), quote=False)}\n$$</div>')
            else:
                cls = f' class="language-{html.escape(lang, quote=True)}"' if lang else ""
                parts.append(f"<pre><code{cls}>{html.escape(body)}</code></pre>")
            i += 1
            continue

        # Standalone display math placeholder
        dm = re.fullmatch(r"\x00DMATH(\d+)\x00", stripped)
        if dm:
            raw_math = math_store[int(dm.group(1))]
            parts.append(f'<div class="math-block">{html.escape(raw_math, quote=False)}</div>')
            i += 1
            continue

        # Horizontal rule
        if re.fullmatch(r"[-*_]{3,}", stripped):
            parts.append("<hr>")
            i += 1
            continue

        # Heading
        hm = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if hm:
            lvl = len(hm.group(1))
            title_raw = hm.group(2)
            sid = _slug(title_raw)
            parts.append(f'<h{lvl} id="{sid}">{inline(title_raw)}</h{lvl}>')
            i += 1
            continue

        # Blockquote
        if stripped.startswith(">"):
            bq_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                bq_lines.append(re.sub(r"^>\s?", "", lines[i].strip()))
                i += 1
            parts.append(f"<blockquote><p>{inline(' '.join(bq_lines))}</p></blockquote>")
            continue

        # GFM Table
        if "|" in stripped and i + 1 < n and is_table_sep(lines[i + 1]):
            headers = split_row(lines[i])
            aligns = parse_alignments(lines[i + 1])
            i += 2
            rows: list[list[str]] = []
            while i < n and "|" in lines[i] and lines[i].strip():
                rows.append(split_row(lines[i]))
                i += 1
            tbl = ['<div class="table-wrap"><table><thead><tr>']
            for ci, cell in enumerate(headers):
                al = aligns[ci] if ci < len(aligns) else "left"
                tbl.append(f'<th style="text-align:{al}">{inline(cell)}</th>')
            tbl.append("</tr></thead><tbody>")
            for row in rows:
                tbl.append("<tr>")
                for ci, cell in enumerate(row):
                    al = aligns[ci] if ci < len(aligns) else "left"
                    tbl.append(f'<td style="text-align:{al}">{inline(cell)}</td>')
                tbl.append("</tr>")
            tbl.append("</tbody></table></div>")
            parts.append("".join(tbl))
            continue

        # Unordered or ordered list (supports simple 1-level nesting)
        if re.match(r"^(\s*)([-*]|\d+\.)\s+", line):
            ordered = bool(re.match(r"^\s*\d+\.\s+", line))
            tag = "ol" if ordered else "ul"
            base_indent = len(line) - len(line.lstrip(" "))
            items_html: list[str] = []
            while i < n and lines[i].strip():
                cur = lines[i]
                cur_indent = len(cur) - len(cur.lstrip(" "))
                m_item = re.match(r"^\s*(?:[-*]|\d+\.)\s+(.*)$", cur)
                if m_item and cur_indent <= base_indent + 1:
                    item_text = [m_item.group(1)]
                    sub_items: list[str] = []
                    i += 1
                    while i < n and lines[i].strip():
                        nxt = lines[i]
                        nxt_indent = len(nxt) - len(nxt.lstrip(" "))
                        m_sub = re.match(r"^\s+[-*]\s+(.*)$", nxt)
                        if m_sub and nxt_indent > base_indent:
                            sub_items.append(f"<li>{inline(m_sub.group(1))}</li>")
                            i += 1
                        elif nxt_indent > base_indent and not re.match(r"^\s*(?:[-*]|\d+\.)\s+", nxt):
                            item_text.append(nxt.strip())
                            i += 1
                        else:
                            break
                    sub_html = f"<ul>{''.join(sub_items)}</ul>" if sub_items else ""
                    items_html.append(f"<li>{inline(' '.join(item_text))}{sub_html}</li>")
                else:
                    break
            parts.append(f"<{tag}>{''.join(items_html)}</{tag}>")
            continue

        # Paragraph (collect consecutive plain lines)
        para: list[str] = []
        while i < n:
            s = lines[i].strip()
            if (
                not s
                or re.fullmatch(r"\x00(?:FENCE|DMATH)\d+\x00", s)
                or re.fullmatch(r"[-*_]{3,}", s)
                or re.match(r"^#{1,6}\s+", s)
                or s.startswith(">")
                or re.match(r"^(?:[-*]|\d+\.)\s+", s)
                or ("|" in s and i + 1 < n and is_table_sep(lines[i + 1]))
            ):
                break
            para.append(s)
            i += 1
        para_html = inline(" ".join(para))
        # Also restore any inline DMATH inside paragraphs
        para_html = re.sub(
            r"\x00DMATH(\d+)\x00",
            lambda m: f'<div class="math-block">{html.escape(math_store[int(m.group(1))], quote=False)}</div>',
            para_html,
        )
        parts.append(f"<p>{para_html}</p>")

    return "\n".join(parts)


PAGE_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} — jaspBayesCore Methods &amp; Formulas</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
  onload="renderMathInElement(document.body, {{
    delimiters: [
      {{left: '$$', right: '$$', display: true}},
      {{left: '$', right: '$', display: false}}
    ],
    throwOnError: false,
    strict: false
  }});"></script>
<style>
  :root {{
    --bg: #ffffff; --fg: #1f2328; --muted: #59636e; --border: #d0d7de;
    --surface: #f6f8fa; --accent: #0969da; --badge-bg: #ddf4ff; --badge-fg: #0550ae;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --bg: #0d1117; --fg: #e6edf3; --muted: #8b949e; --border: #30363d;
      --surface: #161b22; --accent: #58a6ff; --badge-bg: #12263f; --badge-fg: #79c0ff;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; background: var(--bg); color: var(--fg);
    font: 16px/1.65 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }}
  nav.topbar {{
    position: sticky; top: 0; z-index: 10; background: var(--surface);
    border-bottom: 1px solid var(--border); padding: 10px 24px;
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
  }}
  nav.topbar .brand {{ font-weight: 700; margin-right: 12px; color: var(--fg); }}
  nav.topbar a {{
    text-decoration: none; color: var(--muted); padding: 4px 10px; border-radius: 6px; font-size: 14px;
  }}
  nav.topbar a:hover {{ background: var(--border); color: var(--fg); }}
  nav.topbar a.active {{ background: var(--badge-bg); color: var(--badge-fg); font-weight: 600; }}
  main {{ max-width: 980px; margin: 0 auto; padding: 32px 28px 80px; }}
  h1 {{ font-size: 2rem; border-bottom: 1px solid var(--border); padding-bottom: 10px; margin-top: 0; }}
  h2 {{ font-size: 1.45rem; border-bottom: 1px solid var(--border); padding-bottom: 6px; margin-top: 2.2rem; }}
  h3 {{ font-size: 1.15rem; margin-top: 1.6rem; }}
  a {{ color: var(--accent); }}
  hr {{ border: 0; border-top: 1px solid var(--border); margin: 2rem 0; }}
  blockquote {{
    margin: 1rem 0; padding: 10px 16px; border-left: 4px solid var(--accent);
    background: var(--surface); border-radius: 0 6px 6px 0; color: var(--muted);
  }}
  blockquote p {{ margin: 0; }}
  code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.88em; background: var(--surface); padding: 2px 5px; border-radius: 4px;
  }}
  pre {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
    padding: 14px 16px; overflow-x: auto;
  }}
  pre code {{ background: none; padding: 0; font-size: 0.88em; }}
  .table-wrap {{ overflow-x: auto; margin: 1.2rem 0; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 0.93em; }}
  th, td {{ border: 1px solid var(--border); padding: 8px 11px; vertical-align: middle; }}
  th {{ background: var(--surface); font-weight: 600; }}
  tr:nth-child(even) td {{ background: color-mix(in srgb, var(--surface) 45%, transparent); }}
  .math-block {{ overflow-x: auto; margin: 1.1rem 0; padding: 6px 0; }}
  .katex-display {{ margin: 0.4em 0; }}
  a.method-badge, code.method-badge {{
    display: inline-block; text-decoration: none; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.82em; padding: 2px 7px; border-radius: 999px;
    background: var(--badge-bg); color: var(--badge-fg); border: 1px solid color-mix(in srgb, var(--badge-fg) 25%, transparent);
    white-space: nowrap;
  }}
  a.method-badge:hover {{ filter: brightness(0.95); }}
  .badge-fn {{ opacity: 0.78; font-weight: 400; }}
  .src-note {{ font-size: 12px; color: var(--muted); margin-top: 3rem; border-top: 1px solid var(--border); padding-top: 12px; }}
</style>
</head>
<body>
<nav class="topbar">
  <span class="brand">jaspBayesCore Methods &amp; Formulas</span>
  {nav_links}
</nav>
<main>
{body}
<p class="src-note">Source: <code>{source_path}</code> · Click any <code>@method:</code> badge to jump straight to the Rust implementation in Zed.</p>
</main>
</body>
</html>
"""


def render_file(
    src: pathlib.Path,
    out_path: pathlib.Path,
    *,
    nav_items: list[tuple[str, str]],
    active_name: str,
    code_tags: dict[str, list[tuple[pathlib.Path, int, str]]],
    md_to_html: dict[str, str],
) -> None:
    md_text = src.read_text(encoding="utf-8")
    body = markdown_to_html(md_text, code_tags=code_tags, md_to_html=md_to_html)
    nav_links = "\n  ".join(
        f'<a href="{html.escape(href, quote=True)}"{" class=\"active\"" if href == active_name else ""}>'
        f"{html.escape(label)}</a>"
        for label, href in nav_items
    )
    out_path.write_text(
        PAGE_TEMPLATE.format(
            title=html.escape(src.stem),
            nav_links=nav_links,
            body=body,
            source_path=html.escape(str(src.resolve())),
        ),
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Render Methods & Formulas Markdown with KaTeX to HTML.")
    parser.add_argument("files", nargs="*", type=pathlib.Path, help="Optional Markdown file(s) to preview.")
    parser.add_argument("--no-open", action="store_true", help="Write HTML without opening the browser.")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    code_tags = check_method_tags.collect_code_tags()

    if args.files:
        bundle = [(p.stem, p.resolve()) for p in args.files]
        target_name = bundle[0][1].stem + ".html"
    else:
        bundle = default_bundle()
        target_name = "01-ttests.html"

    md_to_html = {p.name: p.stem + ".html" for _, p in bundle}
    nav_items = [(lbl, p.stem + ".html") for lbl, p in bundle]

    for _, src in bundle:
        out_file = OUT_DIR / (src.stem + ".html")
        render_file(
            src,
            out_file,
            nav_items=nav_items,
            active_name=out_file.name,
            code_tags=code_tags,
            md_to_html=md_to_html,
        )
        print(f"Rendered {out_file}")

    target = OUT_DIR / target_name
    if not args.no_open:
        subprocess.Popen(["xdg-open", str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"Opened {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
