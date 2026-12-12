"""Output formatting: turn raw model text into Markdown / Plain / HTML / JSON."""

from __future__ import annotations

import html
import json
import re
from typing import Any

FORMATS = ("markdown", "plain", "html", "json")
_FORMAT_ALIASES = {"md": "markdown", "txt": "plain", "text": "plain"}


def normalize_format(fmt: str) -> str:
    f = (fmt or "markdown").strip().lower()
    f = _FORMAT_ALIASES.get(f, f)
    if f not in FORMATS:
        raise ValueError(f"Unknown output format '{fmt}'. Choose: {', '.join(FORMATS)}.")
    return f


def format_output(raw: str, fmt: str = "markdown", *,
                  template_id: str | None = None,
                  metadata: dict[str, Any] | None = None) -> str:
    fmt = normalize_format(fmt)
    if fmt == "markdown":
        return to_markdown(raw)
    if fmt == "plain":
        return to_plain_text(raw)
    if fmt == "html":
        return to_html(raw)
    return to_json(raw, template_id=template_id, metadata=metadata)


def to_markdown(raw: str) -> str:
    return (raw or "").strip() + "\n" if raw else ""


def to_plain_text(raw: str) -> str:
    text = raw or ""
    text = re.sub(r"```(?:\w*)?\n(.*?)```", r"\1", text, flags=re.S)   # code fences
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)               # images
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", text)         # links
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.M)                  # headings
    text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.M)                # bullets
    text = re.sub(r"^\s*\d+\.\s+", "", text, flags=re.M)                # numbered
    text = re.sub(r"(\*\*|__)(.*?)\1", r"\2", text)                     # bold
    text = re.sub(r"(?<!\w)[*_]([^*_]+)[*_](?!\w)", r"\1", text)        # italic
    text = re.sub(r"`([^`]+)`", r"\1", text)                            # inline code
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n" if text.strip() else ""


def to_html(raw: str) -> str:
    """Convert the Markdown subset our templates produce into an HTML snippet."""
    lines = (raw or "").splitlines()
    out: list[str] = []
    in_list = False
    in_code = False
    code_buf: list[str] = []

    def inline(s: str) -> str:
        s = html.escape(s)
        s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
        s = re.sub(r"(?<!\w)\*([^*\n]+)\*(?!\w)", r"<em>\1</em>", s)
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', s)
        return s

    def close_list() -> None:
        nonlocal in_list
        if in_list:
            out.append("</ul>")
            in_list = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            if in_code:
                out.append("<pre><code>" + html.escape("\n".join(code_buf)) + "</code></pre>")
                code_buf = []
                in_code = False
            else:
                close_list()
                in_code = True
            continue
        if in_code:
            code_buf.append(line)
            continue
        if not stripped:
            close_list()
            continue
        heading = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if heading:
            close_list()
            level = len(heading.group(1))
            out.append(f"<h{level}>{inline(heading.group(2))}</h{level}>")
            continue
        bullet = re.match(r"^[-*+]\s+(.*)$", stripped)
        if bullet:
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"  <li>{inline(bullet.group(1))}</li>")
            continue
        numbered = re.match(r"^\d+\.\s+(.*)$", stripped)
        if numbered:
            close_list()
            out.append(f"<p>{inline(stripped)}</p>")
            continue
        close_list()
        out.append(f"<p>{inline(stripped)}</p>")

    if in_code and code_buf:
        out.append("<pre><code>" + html.escape("\n".join(code_buf)) + "</code></pre>")
    close_list()
    return "<article>\n" + "\n".join(out) + "\n</article>\n" if out else ""


def to_json(raw: str, *, template_id: str | None = None,
            metadata: dict[str, Any] | None = None) -> str:
    payload: dict[str, Any] = {
        "template": template_id,
        "format": "json",
        "content": (raw or "").strip(),
        "plain_text": to_plain_text(raw).strip(),
    }
    if metadata:
        payload["metadata"] = metadata
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


# MIME types for downloads in the UI
MIME_TYPES = {
    "markdown": "text/markdown",
    "plain": "text/plain",
    "html": "text/html",
    "json": "application/json",
}
FILE_EXTENSIONS = {"markdown": "md", "plain": "txt", "html": "html", "json": "json"}
