"""Minimal HTML/CSS/table/Plotly helpers for the presentation layer.

Used only by :mod:`foldit.study_report` and :mod:`foldit.protein_viewer`.
No scientific computation belongs here.
"""

from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np


PAGE_CSS = """
* { box-sizing: border-box; }
body { margin: 0; padding: 24px 32px 64px; background: #f6f7f9;
  color: #1c2430; font: 14px/1.5 -apple-system, "Segoe UI", Roboto, sans-serif; }
.page { max-width: 1240px; margin: 0 auto; }
h1 { font-size: 26px; margin: 0 0 4px; }
h2 { font-size: 20px; margin: 32px 0 12px; padding-top: 8px;
  border-top: 1px solid #e2e6ec; }
h3 { margin: 0 0 10px; font-size: 15px; }
.sub { color: #5b6675; margin: 0 0 16px; }
.jump-nav { display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0 18px; }
.jump-nav a { display: inline-block; padding: 4px 10px; border-radius: 999px;
  background: #eef2f7; color: #1b5fbe; text-decoration: none; font-size: 12px; }
.grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 16px; align-items: start; }
.grid-2 > * { min-width: 0; }
.card { background: #fff; border: 1px solid #e2e6ec; border-radius: 10px;
  padding: 16px 18px; margin: 14px 0; overflow-x: auto; }
.grid-2 > .card { margin: 0; }
.card h3 { margin: 0 0 10px; font-size: 15px; }
.fig { margin: 8px 0; }
.plotly-graph-div { max-width: 100%; }
.table-wrap { overflow-x: auto; max-height: 580px; overflow-y: auto; }
table { border-collapse: collapse; width: 100%; font-size: 12.5px; }
th, td { padding: 5px 9px; border-bottom: 1px solid #eceff3; }
th { text-align: left; background: #f2f4f7; font-weight: 600;
  white-space: nowrap; position: sticky; top: 0; z-index: 1; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
.card.compact table { font-size: 11.4px; }
.card.compact th, .card.compact td { padding: 4px 6px; }
.card.compact th { white-space: normal; }
tr:nth-child(even) td { background: #fafbfc; }
tr.highlight td { background: #fff7e6; font-weight: 600; }
.note { color: #6b7684; font-size: 12px; margin-top: 8px; }
.callout ul { margin: 6px 0 0; padding-left: 20px; }
.callout li { margin: 3px 0; }
a { color: #1b5fbe; }
.controls { display: flex; flex-wrap: wrap; gap: 12px; align-items: flex-end;
  margin: 8px 0 12px; }
.control { display: flex; flex-direction: column; gap: 4px; font-size: 12px;
  color: #5b6675; }
.control select { font-size: 13px; padding: 4px 8px; border-radius: 6px;
  border: 1px solid #cbd5e1; background: #fff; color: #1c2430; }
.control label { display: flex; gap: 6px; align-items: center; }
.badge { display: inline-block; padding: 2px 8px; border-radius: 999px;
  background: #eef2f7; color: #3d4754; font-size: 11.5px; margin-right: 6px; }
.case-links { list-style: none; padding: 0; margin: 8px 0 0; }
.case-links li { margin: 6px 0; }
"""

_RESIZE_SCRIPT = """
<script>
(function () {
  function resizePlots(root) {
    if (!window.Plotly || !window.Plotly.Plots) { return; }
    var scope = root || document;
    var plots = scope.querySelectorAll(".plotly-graph-div");
    for (var i = 0; i < plots.length; i++) {
      var el = plots[i];
      if (el.offsetWidth > 0) {
        try { window.Plotly.Plots.resize(el); } catch (err) {}
      }
    }
    addSvgButtons(scope);
  }
  function addSvgButtons(scope) {
    var plots = scope.querySelectorAll(".plotly-graph-div");
    for (var i = 0; i < plots.length; i++) {
      var el = plots[i];
      var bar = el.querySelector(".modebar");
      if (!bar || bar.querySelector(".foldit-svg-btn")) { continue; }
      var title = el.id || ("plot" + i);
      var link = document.createElement("a");
      link.className = "modebar-btn foldit-svg-btn";
      link.title = "Download SVG";
      link.textContent = "SVG";
      link.setAttribute("data-title", title);
      link.href = "#";
      link.onclick = (function (target, name) {
        return function (event) {
          event.preventDefault();
          if (window.Plotly && window.Plotly.downloadImage) {
            window.Plotly.downloadImage(target, {
              format: "svg", width: 1400, height: 900,
              filename: name
            });
          }
        };
      })(el, title);
      bar.appendChild(link);
    }
  }
  function observe() {
    resizePlots(document);
    if (window.ResizeObserver) {
      var ro = new ResizeObserver(function (entries) {
        for (var i = 0; i < entries.length; i++) {
          resizePlots(entries[i].target);
        }
      });
      document.querySelectorAll(".card.fig").forEach(function (card) {
        ro.observe(card);
      });
    }
  }
  window.addEventListener("load", observe);
  document.addEventListener("toggle", function (event) {
    if (event.target && event.target.tagName === "DETAILS"
        && event.target.open) {
      window.setTimeout(function () { resizePlots(event.target); }, 0);
    }
  }, true);
})();
</script>
"""


def resolve_plotlyjs(
    output_dir: Path | str,
    mode: str = "directory",
    *,
    depth: int = 0,
) -> str | bool:
    """Prepare offline Plotly JS for a report directory."""
    if mode == "inline":
        return True
    if mode == "cdn":
        return "cdn"
    if mode != "directory":
        raise ValueError(f"Unknown plotly_js mode: {mode!r}")
    from plotly.offline import get_plotlyjs

    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    js_path = target / "plotly.min.js"
    if not js_path.exists():
        js_path.write_text(get_plotlyjs(), encoding="utf-8")
    return "/".join([".."] * int(depth) + ["plotly.min.js"])


def fmt(value: Any, digits: int = 4) -> str:
    """Format a number to fixed precision, or an em dash when non-finite."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(numeric):
        return "—"
    return f"{numeric:.{digits}f}"


def signed(value: Any, digits: int = 3) -> str:
    """Format a signed number to fixed precision, or an em dash."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(numeric):
        return "—"
    return f"{numeric:+.{digits}f}"


def is_numeric_cell(value: str) -> bool:
    """True when every whitespace-separated token in a cell is numeric."""
    text = value.strip()
    if not text:
        return False
    if text in {"—", "-", "–"}:
        return True
    cleaned = text
    for token in (",", "±", "%", "/", "[", "]", "(", ")", "·", "★"):
        cleaned = cleaned.replace(token, " ")
    parts = cleaned.split()
    if not parts:
        return False
    for part in parts:
        if part in {"—", "-", "–"}:
            continue
        try:
            float(part.replace("−", "-"))
        except ValueError:
            return False
    return True


def render_summary_table(
    title: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    note: str = "",
    raw_html: bool = False,
    highlight_rows: Sequence[int] = (),
    compact: bool = False,
) -> str:
    """Render a titled card with a scrollable, sticky-header table."""
    head = "".join(f"<th>{html.escape(str(item))}</th>" for item in headers)
    highlight = {int(index) for index in highlight_rows}
    body: list[str] = []
    for row_index, row in enumerate(rows):
        cells = []
        for col_index, cell in enumerate(row):
            text = str(cell)
            escaped = text if raw_html else html.escape(text)
            is_num = col_index > 0 and is_numeric_cell(text)
            css = ' class="num"' if is_num else ""
            cells.append(f"<td{css}>{escaped}</td>")
        row_css = ' class="highlight"' if row_index in highlight else ""
        body.append(f"<tr{row_css}>" + "".join(cells) + "</tr>")
    note_html = (
        '<div class="note">'
        + (note if raw_html else html.escape(note))
        + "</div>"
        if note else ""
    )
    title_html = f"<h3>{html.escape(title)}</h3>" if title else ""
    card_class = "card compact" if compact else "card"
    return (
        f'<div class="{card_class}">{title_html}'
        f'<div class="table-wrap">'
        f"<table><thead><tr>{head}</tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table></div>"
        f"{note_html}</div>"
    )


def _nav_href(anchor: str) -> str:
    text = str(anchor)
    if text.startswith("#") or "/" in text or ".html" in text:
        return text
    return f"#{text}"


def render_html_page(
    title: str,
    subtitle: str,
    sections: Sequence[str],
    *,
    plotly_js_src: str | bool | None = None,
    back_link: tuple[str, str] | None = None,
    nav: Sequence[tuple[str, str]] | None = None,
) -> str:
    """Assemble a standalone report page inside a constrained container."""
    if plotly_js_src is True:
        from plotly.offline import get_plotlyjs

        js_tag = f"<script>{get_plotlyjs()}</script>"
    elif isinstance(plotly_js_src, str):
        js_tag = f'<script src="{html.escape(plotly_js_src)}"></script>'
    else:
        js_tag = ""
    back_html = ""
    if back_link:
        href, label = back_link
        text = label or "Back"
        back_html = (
            f'<a class="back" href="{html.escape(str(href))}">'
            f"&larr; {html.escape(str(text))}</a>"
        )
    nav_html = ""
    if nav:
        links = "".join(
            f'<a href="{html.escape(_nav_href(str(anchor)))}">'
            f"{html.escape(str(label))}</a>"
            for anchor, label in nav
        )
        nav_html = f'<nav class="jump-nav">{links}</nav>'
    body = "\n".join(sections)
    resize_script = _RESIZE_SCRIPT if plotly_js_src is not None else ""
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, '
        'initial-scale=1">'
        f"<title>{html.escape(title)}</title>"
        f"<style>{PAGE_CSS}</style>{js_tag}</head><body>"
        '<div class="page">'
        f"{back_html}<h1>{html.escape(title)}</h1>"
        f'<p class="sub">{subtitle}</p>'
        f"{nav_html}{body}</div>"
        f"{resize_script}</body></html>"
    )


def render_section(section_id: str, title: str, content: str) -> str:
    """Render a top-level ``h2`` section with an anchor id."""
    return (
        f'<section id="{html.escape(section_id)}">'
        f"<h2>{html.escape(title)}</h2>{content}</section>"
    )


def render_callout(title: str, body: str | Sequence[str]) -> str:
    """Render a compact takeaway card; ``body`` may be bullets or text."""
    if isinstance(body, str):
        inner = f"<p style=\"margin:0\">{html.escape(body)}</p>"
    else:
        items = "".join(f"<li>{html.escape(str(item))}</li>" for item in body)
        inner = f"<ul>{items}</ul>"
    return (
        '<div class="card callout">'
        f"<h3>{html.escape(title)}</h3>{inner}</div>"
    )


def figure_export_config(div_id: str) -> dict[str, Any]:
    """Plotly config enabling high-resolution PNG and SVG export."""
    return {
        "displaylogo": False,
        "toImageButtonOptions": {
            "format": "png",
            "scale": 3,
            "filename": div_id or "figure",
        },
    }


def figure_html(fig: Any, *, div_id: str) -> str:
    """Serialize a Plotly figure with deterministic id and export config."""
    return fig.to_html(
        include_plotlyjs=False,
        full_html=False,
        div_id=div_id,
        config=figure_export_config(div_id),
    )


def figure_card(
    fig: Any,
    *,
    div_id: str,
    title: str = "",
    note: str = "",
) -> str:
    """Render a Plotly figure in a card with a deterministic ``div_id``."""
    if title:
        fig.update_layout(title_text="")
    heading = f"<h3>{html.escape(title)}</h3>" if title else ""
    note_html = (
        f'<div class="note">{html.escape(note)}</div>' if note else ""
    )
    body = figure_html(fig, div_id=div_id)
    return f'<div class="card fig">{heading}{body}{note_html}</div>'


def log_positive_mask(values: Any) -> np.ndarray:
    """Boolean mask keeping finite strictly-positive values."""
    arr = np.asarray(values, dtype=np.float64)
    return np.isfinite(arr) & (arr > 0.0)
