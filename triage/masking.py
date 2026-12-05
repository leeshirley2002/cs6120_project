"""Regex masking that produces the three text views (preliminary report, Appendix A).

raw : the message as logged
m5  : the five placeholders of the proposal (<TIMESTAMP>, <UUID>, <IP>, <PATH>, <HEX>)
m7  : m5 plus <BLK> (HDFS block ids) and <NUM> (free-standing numbers)

Rules are applied in the order of Table 3. Placeholders contain no digits,
so a later rule never re-matches an earlier placeholder.
"""
from __future__ import annotations

import re

PLACEHOLDERS = ["<TIMESTAMP>", "<UUID>", "<IP>", "<PATH>", "<HEX>", "<BLK>", "<NUM>"]
VIEWS = ("raw", "m5", "m7")

_MONTHS = "Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec"

# (placeholder, compiled pattern), in order of application.
_M5_RULES = [
    # <HEX> (1): colon-separated hex-pair chains of >= 4 pairs (MAC-like ids)
    ("<HEX>", re.compile(r"(?<![0-9A-Fa-f:])(?:[0-9A-Fa-f]{2}:){3,}[0-9A-Fa-f]{2}(?![0-9A-Fa-f:])")),
    # <TIMESTAMP>: syslog dates, ISO-like date-times, YYYY.MM.DD dates, clock times
    ("<TIMESTAMP>", re.compile(
        rf"\b(?:{_MONTHS})\s+\d{{1,2}}\s+\d{{2}}:\d{{2}}:\d{{2}}\b"
        r"|\b\d{4}-\d{2}-\d{2}(?:[T \-]\d{2}[:.]\d{2}[:.]\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?(?![\d])"
        r"|\b\d{4}\.\d{2}\.\d{2}\b"
        r"|\b\d{1,2}:\d{2}:\d{2}(?:\.\d+)?\b"
    )),
    # <UUID>: 8-4-4-4-12 hex
    ("<UUID>", re.compile(
        r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")),
    # <IP>: IPv4 with optional leading slash and port; IPv6 (full and ::-compressed)
    ("<IP>", re.compile(
        r"/?(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?(?![\d.]*\d)"
        r"|(?<![\w:])(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}(?![\w:])"
        r"|(?<![\w:])(?:[0-9a-fA-F]{1,4}:){1,6}:(?:[0-9a-fA-F]{1,4}(?::[0-9a-fA-F]{1,4})*)?(?![\w:])"
    )),
    # <PATH>: absolute paths with >= 2 segments; ./ and ../ relative paths
    ("<PATH>", re.compile(
        r"(?<![\w/:.<>])/[\w.\-]+(?:/[\w.\-]+)+/?"
        r"|(?<![\w/])\.\.?/[\w.\-/]+"
    )),
    # <HEX> (2): 0x literals; bare hex blocks of >= 8 chars containing a letter
    ("<HEX>", re.compile(
        r"\b0[xX][0-9a-fA-F]+\b"
        r"|\b(?=[0-9a-fA-F]*[a-fA-F])[0-9a-fA-F]{8,}\b"
    )),
]

_M7_RULES = [
    ("<BLK>", re.compile(r"blk_-?\d+")),
    # <NUM>: free-standing integers and decimals (not glued to letters, e.g. R02-M1-N0 stays).
    # A number after a dot is masked unless a digit precedes the dot (so 1.2.3 stays intact):
    # BGL's "generating core.304" is 36% of all lines and 65,536 distinct numbers; without this
    # BGL has 72,755 M7 messages instead of the report's 7,118.
    ("<NUM>", re.compile(r"(?<![\w\-])(?<!\d\.)-?\d+(?:\.\d+)?(?!\w)(?!\.\d)")),
]

_GROUP_UNIFY = re.compile(r"<HEX>|<NUM>")
_DIGITS = re.compile(r"\d+")
_SPACES = re.compile(r"\s+")


def _apply(text: str, rules) -> str:
    for ph, pat in rules:
        text = pat.sub(ph, text)
    return text


def mask_m5(text: str) -> str:
    return _apply(text, _M5_RULES)


def mask_m7(text: str) -> str:
    return _apply(_apply(text, _M5_RULES), _M7_RULES)


def m7_from_m5(m5_text: str) -> str:
    return _apply(m5_text, _M7_RULES)


def template_group(m7_text: str) -> str:
    """Report's 'template group': unify <HEX>/<NUM>, collapse remaining digit runs.
    Used only to analyse redundancy, never shown to a model."""
    t = _GROUP_UNIFY.sub("<*>", m7_text)
    t = _DIGITS.sub("0", t)
    return _SPACES.sub(" ", t).strip()


def views(text: str) -> tuple[str, str, str]:
    m5 = mask_m5(text)
    return text, m5, m7_from_m5(m5)
