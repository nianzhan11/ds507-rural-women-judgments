"""Helpers for isolating the deciding court's own reasoning (本院认为) from a judgment.

Two sources:
* the 法院认为 field of the search-record spreadsheet, which is split into labelled
  sections such as 【一审法院认为】 / 【二审法院认为】 / 【再审法院认为】 / 【法院认为】;
* the full text of the .docx judgment, used when the spreadsheet field is empty or lacks
  the deciding court's own section.
"""
from __future__ import annotations

import re

import docx

SECTION_RE = re.compile(r"【((?:一审|二审|再审)?法院认为)】")
OWN_SECTION = {"一审": "一审法院认为", "二审": "二审法院认为", "再审": "再审法院认为"}

# Where the reasoning section ends: the operative "judgment as follows" phrase, a line-initial
# 判决依据/判决结果 heading (simplified 要素式 judgments), or the signature block.
END_RE = re.compile(r"(?:判\s*决\s*如\s*下|\n\s*(?:判决依据|判决结果)|审\s*判\s*长|审\s*判\s*员|人民陪审员)")
# Where it starts: 本院认为 and its variants (本院经审理认为, 本院经二审审理认为, 本院经审查认为, ...),
# or the 本院意见 heading used by simplified judgments; at a paragraph start or right after a
# sentence/clause break, so that phrases inside a quoted argument are less likely to match.
START_RE = re.compile(
    r"(?:^|(?<=[\n。；：:\s]))(本院(?:经(?:二审|再审)?审理|经审查|审查|审理后|二审|再审)?认为|本院意见)")
# Fact-finding markers. Courts also write 本院认为 when assessing evidence *before* stating the
# facts; the substantive reasoning comes after the last of these markers.
FACTS_RE = re.compile(r"(?:经审理查明|本院(?:二审|再审)?查明|审理查明|认定(?:事实)?如下|另查明|又查明|再查明)")


def split_sections(field: str) -> dict[str, str]:
    """Split a spreadsheet 法院认为 field into {label: text}."""
    parts = SECTION_RE.split(field or "")
    # parts = [preamble, label1, text1, label2, text2, ...]
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}


def own_reasoning_from_field(field: str | None, procedure: str) -> str | None:
    """Return the deciding court's own section, or None if the field does not contain it."""
    if not isinstance(field, str) or not field.strip():
        return None
    sec = split_sections(field)
    label = OWN_SECTION.get(procedure)
    if label and sec.get(label):
        return sec[label]
    if procedure not in OWN_SECTION and sec.get("法院认为"):
        return sec["法院认为"]
    return None


def lower_court_reasoning_from_field(field: str | None, procedure: str) -> str | None:
    """For appeals, the first-instance court's reasoning as quoted in the appeal judgment."""
    if procedure != "二审" or not isinstance(field, str):
        return None
    return split_sections(field).get("一审法院认为") or None


def docx_text(path: str) -> str:
    d = docx.Document(path)
    paras = [p.text for p in d.paragraphs]
    for t in d.tables:  # a few judgments put body text inside tables
        for row in t.rows:
            paras.extend(c.text for c in row.cells)
    return "\n".join(paras)


def own_reasoning_from_text(text: str) -> str | None:
    """Text from 本院认为 (first one after the last fact-finding marker, if any) up to 判决如下."""
    facts = list(FACTS_RE.finditer(text))
    m = START_RE.search(text, facts[-1].end()) if facts else None
    m = m or START_RE.search(text)
    if not m:
        return None
    start = m.start(1)
    end_m = END_RE.search(text, start)
    body = text[start:end_m.start()] if end_m else text[start:]
    return body.strip() or None


def normalize(s: str | None) -> str:
    """Whitespace- and punctuation-insensitive form, used for comparing texts."""
    return re.sub(r"[\s\W_]+", "", s or "")
