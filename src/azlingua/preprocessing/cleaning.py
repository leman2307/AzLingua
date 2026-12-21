"""Conservative cleaning for review text. Keep raw inputs separately."""

import re
from html.parser import HTMLParser

from .normalization import normalize_unicode

_URL = re.compile(
    r"(?i)\b(?:https?://|www\.)[\w-]+(?:\.[\w-]+)+"
    r"(?::\d+)?(?:[/?#][\w./?&=%+#~:@,;!$*-]*)?"
)
_TAG = re.compile(r"</?[a-zA-Z][^>]*>|<!--")
_BLOCKS = {"br", "div", "p", "li", "hr", "tr", "td", "section", "article"}


class _TextParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = False

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.hidden = True
        if tag in _BLOCKS or self.hidden:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in {"script", "style"}:
            self.hidden = False
        if tag in _BLOCKS:
            self.parts.append(" ")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def strip_html(text: str) -> str:
    """Extract visible text from simple HTML fragments, not a security sanitizer."""
    if not _TAG.search(text):
        return text
    parser = _TextParser()
    parser.feed(text)
    parser.close()
    return "".join(parser.parts)


def remove_urls(text: str) -> str:
    """Remove common web links while keeping trailing sentence punctuation."""
    def replace(match):
        url = match.group()
        suffix = url[len(url.rstrip(".,;:!?")):]
        return suffix or " "

    return _URL.sub(replace, text)


def normalize_whitespace(text: str) -> str:
    """Collapse whitespace and trim both ends."""
    return " ".join(text.split())


def clean_text(text: str, *, html: bool = False, urls: bool = True) -> str:
    """Normalize NFC and spacing. Enable HTML parsing only for marked-up input."""
    value = normalize_unicode(text)
    if html:
        value = strip_html(value)
    if urls:
        value = remove_urls(value)
    return normalize_whitespace(normalize_unicode(value))

