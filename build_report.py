"""Render slides/deck.md into 'Data Science Capstone Project Report.pdf'.

Numeric tokens in {{double braces}} are resolved from the JSON artifacts the pipeline
wrote, so the deck cannot drift out of sync with the code that produced it.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DECK = ROOT / "slides" / "deck.md"
PDF = ROOT / "Data Science Capstone Project Report.pdf"

TOKEN = re.compile(r"\{\{(\w+)\}\}")


def load_json(name: str) -> dict:
    path = DATA / name
    if not path.exists():
        print(f"  ! {name} missing — run the pipeline first (bash run_all.sh)")
        return {}
    return json.loads(path.read_text())


def accuracy_table(scores: dict) -> str:
    if not scores:
        return "_Model scores unavailable — run `python src/08_predictive_modeling.py`._"
    header = ("| Model | Best hyperparameters | CV accuracy | Test accuracy | Precision | Recall | F1 |\n"
              "|---|---|---|---|---|---|---|\n")
    rows = []
    champion = scores.get("champion")
    for name, r in scores["results"].items():
        params = ", ".join(f"`{k}={v}`" for k, v in r["best_params"].items())
        star = " ★" if name == champion else ""
        rows.append(
            f"| **{name}**{star} | {params} | {r['cv_accuracy']:.4f} | "
            f"**{r['test_accuracy']:.4f}** | {r['precision']:.3f} | "
            f"{r['recall']:.3f} | {r['f1']:.3f} |"
        )
    return header + "\n".join(rows)


def build_context() -> dict[str, str]:
    api = load_json("api_summary.json")
    wrangle = load_json("wrangling_audit.json")
    sql = load_json("sql_results.json")
    scores = load_json("model_scores.json")

    ctx: dict[str, str] = {"build_date": date.today().strftime("%B %d, %Y")}

    if api:
        ctx["n_launches"] = f"{api['falcon9_rows']:,}"
        lo, hi = api["date_range"]
        ctx["date_range"] = f"{lo} to {hi}"
    if wrangle:
        ctx["payload_mean"] = f"{wrangle['payload_mass_mean_imputed']:,.0f}"
        balance = wrangle["class_balance"]
        failed, landed = balance.get("0", balance.get(0, 0)), balance.get("1", balance.get(1, 0))
        ctx["class_balance"] = f"{landed} landed / {failed} did not"
        ctx["success_rate"] = f"{wrangle['success_rate']:.1%}"
        ctx["n_features"] = str(wrangle["feature_columns"])
    if sql:
        ctx["n_queries"] = str(len(sql))
    if scores:
        champ = scores["champion"]
        r = scores["results"][champ]
        ctx.update(
            champion=champ,
            champion_test_acc=f"{r['test_accuracy']:.1%}",
            champion_precision=f"{r['precision']:.3f}",
            champion_recall=f"{r['recall']:.3f}",
            n_train=str(scores["n_train"]),
            n_test=str(scores["n_test"]),
            accuracy_table=accuracy_table(scores),
        )
    return ctx


def substitute(text: str, ctx: dict[str, str]) -> str:
    missing: set[str] = set()

    def repl(m: re.Match) -> str:
        key = m.group(1)
        if key in ctx:
            return ctx[key]
        missing.add(key)
        return f"<span class='todo'>[{key}]</span>"

    out = TOKEN.sub(repl, text)
    if missing:
        print(f"  ! unresolved tokens: {', '.join(sorted(missing))}")
    return out


FIG_PARA = re.compile(r'(?:<p>\s*<img[^>]*>\s*</p>\s*)+')
ONE_IMG = re.compile(r'<p>\s*<img[^>]*src="([^"]+)"[^>]*>\s*</p>')


def png_aspect(src: str, default: float = 1.6) -> float:
    """Width/height of a PNG, read straight from the IHDR chunk (no Pillow needed)."""
    path = (DECK.parent / src).resolve()
    try:
        with open(path, "rb") as fh:
            head = fh.read(24)
        if head[:8] != b"\x89PNG\r\n\x1a\n":
            return default
        w = int.from_bytes(head[16:20], "big")
        h = int.from_bytes(head[20:24], "big")
        return (w / h) if h else default
    except OSError:
        return default


def group_figures(html: str) -> str:
    """Lay runs of consecutive image paragraphs out side-by-side.

    Stacked full-width figures blow the 7.5in page height as soon as a slide carries
    two of them. Each column's flex-grow is set to its figure's aspect ratio, so a
    wide chart and a squarer one end up the same *height* instead of the same width —
    without that, a near-square figure in a half-width column shrinks to nothing.
    """
    def repl(m: re.Match) -> str:
        block = m.group(0)
        n = block.count("<img")
        if n < 2:
            return block
        sized = ONE_IMG.sub(
            lambda i: f'<p style="flex-grow:{png_aspect(i.group(1)):.3f}">{i.group(0)[3:-4]}</p>',
            block,
        )
        return f'<div class="figrow figrow-{min(n, 3)}">{sized}</div>'

    return FIG_PARA.sub(repl, html)


def resolve_images(html: str) -> str:
    """Point <img src> at absolute file URIs; stub out figures that do not exist yet."""
    def repl(m: re.Match) -> str:
        src = m.group(1)
        path = (DECK.parent / src).resolve()
        if path.exists():
            return m.group(0).replace(src, path.as_uri())
        print(f"  ! figure missing: {path.name}")
        return (f'<div class="missing-figure">figure not yet generated — '
                f'<code>{path.name}</code></div>')

    return re.sub(r'<img[^>]*src="([^"]+)"[^>]*>', repl, html)


CSS = """
@page { size: 13.333in 7.5in; margin: 0.45in 0.6in 0.5in 0.6in; }
* { box-sizing: border-box; }
body { font-family: "Segoe UI", Inter, Helvetica, Arial, sans-serif;
       font-size: 11.5pt; line-height: 1.42; color: #14212b; margin: 0; }
section.slide { page-break-after: always; }
section.slide:last-child { page-break-after: auto; }
h1 { font-size: 30pt; color: #12355b; margin: 0 0 .1em; letter-spacing: -.5px; }
h2 { font-size: 20pt; color: #005f73; margin: 0 0 .5em;
     border-bottom: 2.5px solid #0a9396; padding-bottom: .18em; }
h3 { font-size: 13.5pt; color: #12355b; margin: .9em 0 .3em; }
p, li { margin: .32em 0; }
ul, ol { margin: .3em 0 .3em 1.1em; padding-left: .5em; }
strong { color: #002b3d; }
code { font-family: "JetBrains Mono", Consolas, monospace; font-size: .87em;
       background: #eef3f6; padding: .08em .32em; border-radius: 3px; color: #0a4f63; }
pre { background: #f5f8fa; border-left: 3.5px solid #0a9396; padding: .6em .9em;
      border-radius: 4px; font-size: 8.6pt; line-height: 1.34; overflow: hidden; }
pre code { background: none; padding: 0; color: #14212b; }
table { border-collapse: collapse; width: 100%; margin: .55em 0; font-size: 9.8pt; }
th { background: #005f73; color: #fff; text-align: left; padding: .42em .6em; }
td { border-bottom: 1px solid #dde5ea; padding: .38em .6em; vertical-align: top; }
tr:nth-child(even) td { background: #f4f8fa; }
img { max-width: 100%; max-height: 3.1in; display: block; margin: .35em auto; }
section.slide.one-figure img { max-height: 3.9in; }
/* Side-by-side figure row. Columns are sized from the figrow-N count so two 12x6
   figures land near 3.0in tall and three near 2.0in, inside the height budget. */
.figrow { display: flex; gap: .35em; align-items: flex-start; margin: .35em 0; }
.figrow p { margin: 0; flex-basis: 0; flex-shrink: 1; min-width: 0; }
.figrow img { width: 100%; margin: 0; }
.figrow-2 img { max-height: 2.95in; }
.figrow-3 img { max-height: 2.35in; }
/* Text-dense result slides: trim type and figure height rather than spill to a
   second page. Two tiers, selected in build() from the slide's prose length. */
section.slide.dense { font-size: 10.2pt; line-height: 1.32; }
section.slide.dense h2 { font-size: 17pt; margin-bottom: .35em; }
section.slide.dense h3 { font-size: 11.5pt; margin: .55em 0 .2em; }
section.slide.dense table { font-size: 8.8pt; }
section.slide.dense img { max-height: 2.6in; }
section.slide.dense.one-figure img { max-height: 2.9in; }
section.slide.dense .figrow-2 img { max-height: 2.5in; }

section.slide.packed { font-size: 9.3pt; line-height: 1.26; }
section.slide.packed h2 { font-size: 15.5pt; margin-bottom: .28em; }
section.slide.packed h3 { font-size: 10.5pt; margin: .45em 0 .15em; }
section.slide.packed table { font-size: 8.2pt; }
section.slide.packed p, section.slide.packed li { margin: .2em 0; }
section.slide.packed img { max-height: 1.95in; }
section.slide.packed.one-figure img { max-height: 2.1in; }
section.slide.packed .figrow-2 img { max-height: 2.15in; }
section.slide.packed .src { margin-top: .4em; }
.subtle { color: #5b6b76; font-size: 12pt; margin-top: 1.1em; }
/* Kept in normal flow: absolute positioning inside a paged section is unreliable
   in WeasyPrint and can drop the footer onto the following page. */
.src { font-size: 7.6pt; color: #6d7c86; border-top: 1px solid #dde5ea;
       padding-top: .22em; margin-top: .7em; }
.src code { background: none; font-size: .95em; color: #5b6b76; }
.todo { background: #ffe8a3; padding: 0 .3em; border-radius: 3px; }
.missing-figure { border: 1.5px dashed #b8c4cc; color: #7b8891; text-align: center;
                  padding: 1.1em; margin: .5em 0; border-radius: 5px; font-size: 9.5pt; }
section.title { text-align: center; padding-top: 1.6in; }
section.title h1 { font-size: 38pt; border: none; }
section.title h2 { font-size: 22pt; border: none; color: #0a9396; }
"""


def find_browser() -> str | None:
    """Locate a Chromium-family browser for headless PDF printing."""
    for name in ("msedge", "chrome", "chromium", "chromium-browser", "brave"):
        if found := shutil.which(name):
            return found
    # Windows installs are not on PATH by default.
    for env in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
        base = os.environ.get(env)
        if not base:
            continue
        for rel in (r"Microsoft\Edge\Application\msedge.exe",
                    r"Google\Chrome\Application\chrome.exe"):
            candidate = Path(base) / rel
            if candidate.exists():
                return str(candidate)
    return None


def render_pdf(html: str, html_path: Path) -> bool:
    """Render to PDF via WeasyPrint, falling back to headless Chromium.

    WeasyPrint needs GTK/Pango, which is awkward to install on Windows. Every Windows
    machine ships Edge, and Chromium honours the @page size in this stylesheet, so the
    browser path is the practical fallback rather than a degraded one.
    """
    try:
        from weasyprint import HTML

        HTML(string=html, base_url=str(ROOT)).write_pdf(PDF)
        return True
    except ImportError:
        print("  weasyprint unavailable — trying headless browser")
    except OSError as exc:  # missing GTK/Pango shared libraries
        print(f"  weasyprint failed to load its libraries ({exc}) — trying headless browser")

    browser = find_browser()
    if not browser:
        return False

    print(f"  printing via {Path(browser).name}")
    with tempfile.TemporaryDirectory() as profile:
        cmd = [
            browser, "--headless", "--disable-gpu", "--no-sandbox",
            f"--user-data-dir={profile}", "--no-pdf-header-footer",
            f"--print-to-pdf={PDF}", html_path.resolve().as_uri(),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=180)
        except (subprocess.TimeoutExpired, OSError) as exc:
            print(f"  ! browser print failed: {exc}")
            return False

    if PDF.exists() and PDF.stat().st_size > 1024:
        return True
    print(f"  ! browser exited {proc.returncode}: {proc.stderr.decode()[-300:]}")
    return False


def main() -> int:
    if not DECK.exists():
        print(f"deck not found: {DECK}")
        return 1

    print("Building report")
    ctx = build_context()
    source = substitute(DECK.read_text(encoding="utf-8"), ctx)

    # Drop the HTML comment header, then split on standalone '---' lines.
    source = re.sub(r"^<!--.*?-->\s*", "", source, flags=re.S)
    slides = [s.strip() for s in re.split(r"^---\s*$", source, flags=re.M) if s.strip()]
    print(f"  {len(slides)} slides parsed")
    if len(slides) != 20:
        print(f"  ! expected 20 slides, got {len(slides)}")

    md = markdown.Markdown(extensions=["tables", "fenced_code", "md_in_html"])
    parts = []
    for i, slide in enumerate(slides, start=1):
        md.reset()
        converted = md.convert(slide)
        n_images = converted.count("<img")
        body = resolve_images(group_figures(converted))

        cls = "slide title" if i == 1 else "slide"
        if n_images == 1:
            cls += " one-figure"
        # Vertical-space estimate drives the type/figure scale. Table rows cost far
        # more height than their character count implies, so they carry a fixed
        # weight. Thresholds are empirical: past each one the slide spills to a
        # second page at the previous size.
        prose = len(re.sub(r"<[^>]+>", "", converted))
        # Figures cost roughly a third of the page each, so they carry weight too.
        weight = prose + 90 * converted.count("<tr") + 700 * n_images
        if weight > 2450:
            cls += " packed"
        elif weight > 1550:
            cls += " dense"
        parts.append(f'<section class="{cls}">{body}</section>')

    html = (f'<!doctype html><html><head><meta charset="utf-8">'
            f"<style>{CSS}</style></head><body>{''.join(parts)}</body></html>")
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "outputs" / "deck.html").write_text(html, encoding="utf-8")

    if render_pdf(html, ROOT / "outputs" / "deck.html"):
        print(f"  wrote {PDF.name}")
        return 0

    print("  ! no PDF renderer available; wrote outputs/deck.html only.")
    print("    Open it in a browser and use Print > Save as PDF")
    print("    (set Layout=Landscape, Margins=None, and enable Background graphics).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
