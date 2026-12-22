"""Shared HTML parsing helpers for report tests."""

from __future__ import annotations

import html
import re

from foldit.reporting import _DEF_GROUPS_RESOLVED

_TERM_ALIASES: dict[str, tuple[str, ...]] = {}
for _group_name, _entries in _DEF_GROUPS_RESOLVED:
    for _canonical, _aliases, _definition in _entries:
        _TERM_ALIASES[_canonical] = (_canonical, *_aliases)


def strip_tags(value: str) -> str:
    return re.sub(r"<[^>]+>", "", value)


def norm_text(value: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(strip_tags(value))).strip()


def find_details(html_text: str, details_id: str) -> str:
    pattern = (
        r'<details\b[^>]*id="'
        + re.escape(details_id)
        + r'"[^>]*>.*?</details>'
    )
    match = re.search(pattern, html_text, re.S)
    return match.group(0) if match else ""


def find_aux_details(html_text: str) -> str:
    return find_details(html_text, "auxiliary")


def find_glossary(html_text: str) -> str:
    return find_details(html_text, "glossary")


def first_table(fragment: str) -> str:
    match = re.search(r"<table\b.*?</table>", fragment, re.S)
    return match.group(0) if match else ""


def table_first_column(table_html: str) -> list[str]:
    body_match = re.search(r"<tbody>(.*?)</tbody>", table_html, re.S)
    body = body_match.group(1) if body_match else table_html
    labels: list[str] = []
    for row in re.findall(r"<tr>(.*?)</tr>", body, re.S):
        cell = re.search(r"<td[^>]*>(.*?)</td>", row, re.S)
        if cell:
            labels.append(norm_text(cell.group(1)))
    return labels


def headline_aux_labels(html_text: str) -> tuple[list[str], list[str]]:
    heading = re.search(r"<h3>Headline[^<]*</h3>", html_text)
    if not heading:
        return [], []
    table_match = re.search(
        r"<table\b.*?</table>", html_text[heading.end():], re.S
    )
    headline_labels = (
        table_first_column(table_match.group(0)) if table_match else []
    )
    aux = find_aux_details(html_text)
    aux_labels = table_first_column(first_table(aux))
    return headline_labels, aux_labels


def tables_with_titles(html_text: str) -> list[tuple[str, str]]:
    tables: list[tuple[str, str]] = []
    for match in re.finditer(r"<table\b.*?</table>", html_text, re.S):
        headings = list(
            re.finditer(r"<h3[^>]*>(.*?)</h3>", html_text[:match.start()], re.S)
        )
        title = norm_text(headings[-1].group(1)) if headings else ""
        tables.append((title, match.group(0)))
    return tables


def table_row_counts(html_text: str) -> list[int]:
    counts: list[int] = []
    for table in re.findall(r"<table\b.*?</table>", html_text, re.S):
        body_match = re.search(r"<tbody>(.*?)</tbody>", table, re.S)
        body = body_match.group(1) if body_match else table
        counts.append(len(re.findall(r"<tr>", body)))
    return counts


def glossary_entries(glossary_html: str) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    items = re.findall(
        r'<p class="glossary-item">(.*?)</p>', glossary_html, re.S
    )
    for item in items:
        term_match = re.search(
            r'<span class="glossary-term">(.*?)</span>', item, re.S
        )
        def_match = re.search(
            r'<span class="glossary-def">(.*?)</span>', item, re.S
        )
        if term_match and def_match:
            entries.append(
                (
                    norm_text(term_match.group(1)),
                    norm_text(def_match.group(1)),
                )
            )
    return entries


def glossary_summary_count(glossary_html: str) -> int | None:
    summary = re.search(r"<summary>(.*?)</summary>", glossary_html, re.S)
    if not summary:
        return None
    text = norm_text(summary.group(1))
    match = re.search(r"\((\d+) terms used on this page\)", text)
    return int(match.group(1)) if match else None


def glossary_groups_nonempty(glossary_html: str) -> bool:
    groups = re.findall(
        r'<div class="glossary-group">(.*?)</div>', glossary_html, re.S
    )
    return bool(groups) and all("glossary-item" in group for group in groups)


def unused_glossary_terms(html_text: str) -> list[str]:
    glossary = find_glossary(html_text)
    if not glossary:
        return []
    page = html_text.replace(glossary, "")
    tip_defs = {
        re.sub(r"\s+", " ", html.unescape(value)).strip()
        for value in re.findall(r'data-tip="([^"]*)"', page)
    }
    visible_html = re.sub(
        r"<(script|style)\b[^>]*>.*?</\1>",
        " ",
        page,
        flags=re.S | re.I,
    )
    visible = norm_text(visible_html)

    def mentioned(term: str) -> bool:
        if not term:
            return False
        if len(term) <= 2:
            pattern = (
                r"(?<![A-Za-z0-9])" + re.escape(term) + r"(?![A-Za-z0-9])"
            )
            return re.search(pattern, visible, re.I) is not None
        return term.casefold() in visible.casefold()

    unused: list[str] = []
    for term, definition in glossary_entries(glossary):
        terms = _TERM_ALIASES.get(term, (term,))
        if definition in tip_defs or any(
            mentioned(candidate) for candidate in terms
        ):
            continue
        unused.append(term)
    return unused
