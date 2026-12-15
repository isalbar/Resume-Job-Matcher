"""HTML cleaning and deterministic content hashing for job postings."""

import hashlib
import re
from html.parser import HTMLParser

_BLOCK_TAGS = frozenset(
    {"p", "div", "section", "article", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "ul", "ol"}
)
_SKIP_TAGS = frozenset({"script", "style"})


class _TextExtractor(HTMLParser):
    """Extract readable plain text from HTML while preserving list items as lines."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_lower = tag.lower()
        if tag_lower in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag_lower == "li":
            self._parts.append("\n- ")
        elif tag_lower == "br" or tag_lower in _BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag_lower = tag.lower()
        if tag_lower in _SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._skip_depth:
            return
        if tag_lower == "li" or tag_lower in _BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self._parts.append(data)

    def get_text(self) -> str:
        """Return extracted text with normalized whitespace."""
        raw = "".join(self._parts)
        lines = [re.sub(r"[ \t\r\f\v]+", " ", line).strip() for line in raw.splitlines()]
        non_empty = [line for line in lines if line]
        return "\n".join(non_empty)


def html_to_text(html: str) -> str:
    """Convert an HTML job description into clean plain text with list items on separate lines."""
    if not html:
        return ""
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    return parser.get_text()


def content_hash(title: str, company: str, description: str) -> str:
    """Compute a stable SHA-256 hex digest from title, company, and cleaned description."""
    payload = f"{title.strip()}\n{company.strip()}\n{description.strip()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
