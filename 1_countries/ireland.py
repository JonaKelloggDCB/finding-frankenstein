# %% [markdown]
# # Ireland: Acts of the Oireachtas as enacted (electronic Irish Statute Book)
#
# **Drafting convention.** An Act opens with its long title ("AN ACT TO ...", followed by the date of passing
# in brackets and "BE IT ENACTED BY THE OIREACHTAS AS FOLLOWS:"), then numbered sections ("1.—(1) ..."), grouped
# in Parts and Chapters, each section with a marginal heading. Schedules follow the sections ("FIRST SCHEDULE",
# "SCHEDULE 2"). Amendments of other Acts sit either in sections ("Amendment of section 5 of Act of 1997") or
# in a schedule of consequential amendments.
#
# **Parsing rules.** The eISB XML (its own DTD) has <metadata> (title, number, year, date of enactment), a
# <frontmatter> with the long title, and a <body> of Part/Chapter wrappers around sections (<sect>: number,
# title, paragraphs) and schedules (<schedule>).
# * The long title ("An Act to ...") is kept as a preamble row.
# * Each <sect> is a section "s. N" (its leading "N." removed); numbered paragraphs inside a schedule belong to
#   the schedule. Each <schedule> is "Sch. N" ("FIRST SCHEDULE" -> Sch. 1).
# * Characters are empty elements in the XML (<odq/> for “, <Efada/> for É, <pound/> for £) and are swapped for
#   text before parsing; page markers and footnotes are dropped; an enumerator set on its own line ("(1)") is
#   joined to its text.
#
# **Metadata.** id: "2023-1" (year and number). title: the short title (title case if printed in capitals).
# date: the date of enactment (signature by the President). citation: "No. 1 of 2023". doc_type: act.
# Collected: public Acts from 1922 (private Acts are skipped).

# %%
import re
import sys
import unicodedata
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.build import main  # noqa: E402
from common.download import BaseScraper, LegalDocument, SkipDocument  # noqa: E402

COUNTRY, LANGUAGE = "ireland", "en"
SETTINGS = {"base_url": "https://www.irishstatutebook.ie/", "min_interval_seconds": 2.0}

# %% [markdown]
# ## 1. Download and parse
# A year's page on the eISB lists its public Acts; each Act's XML is fetched as enacted.

# %%
BASE = "https://www.irishstatutebook.ie/eli/"
CHARS = {"odq": "“", "cdq": "”", "osq": "‘", "csq": "’", "emdash": "—", "endash": "–",
         "pound": "£", "euro": "€", "hr1": "", "hr2": "", "nbsp": " ", "ellipsis": "…",
         "degree": "°", "section": "§", "middot": "·", "times": "×", "copy": "©"}
CHAR_RE = re.compile(r"<([A-Za-z]+)\s*/>")
FADA_RE = re.compile(r"^([A-Za-z])fada$")
LONG_TITLE_RE = re.compile(r"\b(AN ACT (?:TO|FOR)\b.*?)(?:\[\d{1,2}(?:st|nd|rd|th)? \w+,? \d{4}\]|BE IT ENACTED|$)",
                           re.S | re.I)
SECT_NUM_RE = re.compile(r"^\s*\d+[A-Z]*\.\s*")
ENUM_ONLY_RE = re.compile(r"^\((?:[a-z]{1,4}|[A-Z]{1,3}|\d{1,3}[A-Z]?)\)$")


def _char(m: re.Match) -> str:
    name = m.group(1)
    if name in CHARS:
        return CHARS[name]
    fada = FADA_RE.match(name)
    if fada:      # <Efada/> -> É (letter + combining acute accent)
        return unicodedata.normalize("NFC", fada.group(1) + "́")
    return m.group(0)   # a real empty element (<graphic/>, <page/> ...): leave it


class Scraper(BaseScraper):
    jurisdiction, source, doc_type = COUNTRY, "statute_book", "act"

    def discover(self, ids: list[str] | None = None, year: int | None = None, **_) -> Iterable[dict]:
        if ids:
            for ref in ids:
                y, n = ref.split("/")
                yield self._ref(int(y), int(n))
            return
        year = year or date.today().year
        page = self.fetcher.get(f"{BASE}{year}/act/", use_cache=False).text
        # newer pages link the PDF (en.act.<year>.<nnnn>.pdf); pre-1996 pages only the HTML
        # (en/act/pub/<nnnn>/index.html). "pub" = public Acts; private Acts ("prv") are skipped.
        numbers = sorted({int(n) for n in re.findall(rf"en\.act\.{year}\.(\d{{4}})\.pdf", page)}
                         | {int(n) for n in re.findall(r"en/act/pub/(\d{4})/index\.html", page)})
        for n in numbers:
            yield self._ref(year, n)

    @staticmethod
    def _ref(year: int, number: int) -> dict:
        return {"id": f"{year}/{number}", "year": year, "number": number,
                "url": f"{BASE}{year}/act/{number}/enacted/en/xml"}

    def fetch(self, ref: dict) -> tuple[Any, str]:
        return self.fetcher.get(ref["url"]).content, "xml"

    def parse(self, ref: dict, raw: Any) -> LegalDocument:
        from lxml import etree
        xml = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
        if "<act" not in xml[:500]:
            raise SkipDocument("no XML for this act")
        xml = re.sub(r"<!DOCTYPE[^>]*>", "", CHAR_RE.sub(_char, xml))
        root = etree.fromstring(xml.encode("utf-8"), etree.XMLParser(recover=True, huge_tree=True))
        title = _clean(root.findtext("metadata/title") or "")
        enacted = (root.findtext("metadata/dateofenactment") or "").strip()
        doc_date = f"{enacted[:4]}-{enacted[4:6]}-{enacted[6:8]}" if re.fullmatch(r"\d{8}", enacted) else ""

        provisions: list[dict[str, str]] = []
        front = root.find("frontmatter")
        if front is not None:
            m = LONG_TITLE_RE.search(_text(front))
            if m:
                provisions.append({"label": "Long title", "heading": "", "text": _clean(m.group(1))})
        units = [el for part in ("body", "backmatter") if root.find(part) is not None
                 for el in root.find(part).iter("sect", "schedule")]
        for el in units:
            if el.tag == "sect":
                if any(a.tag == "schedule" for a in el.iterancestors()):
                    continue   # numbered paragraphs inside a schedule belong to the schedule
                num = (el.findtext("number") or "").strip().rstrip(".")
                heading = _clean(_text(el.find("title"))) if el.find("title") is not None else ""
                block = SECT_NUM_RE.sub("", "\n".join(_text(p) for p in el if p.tag not in ("number", "title")))
                provisions.append({"label": f"s. {num}", "heading": heading, "text": _clean(block)})
            else:
                head = el.find("title")
                head_lines = [_clean(_text(p)) for p in head] if head is not None else []
                label = head_lines[0] if head_lines else el.get("id", "Schedule")
                block = "\n".join(_text(p) for p in el if p.tag not in ("title", "sectionreference"))
                provisions.append({"label": f"Sch. {_schedule_no(label, el.get('id', ''))}",
                                   "heading": " ".join(head_lines[1:]), "text": _clean(block)})
        provisions = [p for p in provisions if p["text"]]
        if not provisions:
            raise SkipDocument("no sections")
        year, number = ref["year"], ref["number"]
        return LegalDocument(
            jurisdiction=self.jurisdiction, source=self.source, doc_type=self.doc_type,
            identifier=f"{year}-{number}", title=_title_case(title), citation=f"No. {number} of {year}",
            date=doc_date or str(year), language="en", url=f"{BASE}{year}/act/{number}/enacted/en/html",
            text="\n\n".join(f"{p['label']} {p['heading']}".strip() + "\n" + p["text"] for p in provisions),
            provisions=provisions, metadata={"year": year, "number": number})


def _text(el) -> str:
    """Block text, one line per <p>/<tr>; page markers and footnotes dropped."""
    if el is None:
        return ""
    parts = []
    for p in (el.iter("p") if el.tag != "p" else [el]):
        if any(a.tag == "fn" for a in p.iterancestors()):
            continue
        parts.append("".join(t for t in p.itertext()))
    if not parts:
        parts = ["".join(el.itertext())]
    return "\n".join(parts)


def _clean(text: str) -> str:
    """Collapse spacing; drop lone dashes; rejoin an enumerator set on its own line ("(1)")."""
    out: list[str] = []
    for line in text.split("\n"):
        line = re.sub(r"[ \t ]+", " ", line).strip().lstrip("—").strip()
        if not line:
            continue
        if out and ENUM_ONLY_RE.match(out[-1]):
            out[-1] = f"{out[-1]} {line}"
        else:
            out.append(line)
    return "\n".join(out)


def _schedule_no(label: str, sid: str) -> str:
    words = {"FIRST": 1, "SECOND": 2, "THIRD": 3, "FOURTH": 4, "FIFTH": 5, "SIXTH": 6, "SEVENTH": 7,
             "EIGHTH": 8, "NINTH": 9, "TENTH": 10, "ELEVENTH": 11, "TWELFTH": 12}
    m = re.search(r"SCHEDULE\s+(\d+|[A-Z])\b", label, re.I)
    if m:
        return m.group(1)
    first = label.split()[0].upper() if label.split() else ""
    if first in words:
        return str(words[first])
    m = re.search(r"(\d+)$", sid)
    return m.group(1) if m else "1"


def _title_case(title: str) -> str:
    if not title.isupper():
        return title
    small = {"of", "and", "the", "to", "for", "in", "on", "at", "by", "a", "an", "or", "as"}
    words = title.lower().split()
    titled = " ".join(w if (i and w in small) else w[:1].upper() + w[1:] for i, w in enumerate(words))
    return re.sub(r"\((\w)", lambda m: "(" + m.group(1).upper(), titled)


# %% [markdown]
# ## 2. From provisions to sections and units
# As in the UK and Australia: subsections merge into "s. 3", schedule paragraphs into "Sch. 1".

# %%
SCHEDULE_ITEM = re.compile(r"^(Sch\.(?: [\w]+)?) para\.")
SUBSECTION = re.compile(r"^(s\. ?\*?[\dA-Z.]+?\*?)(\(.*)?$")


def section_key(label: str) -> tuple[str, str]:
    m = SCHEDULE_ITEM.match(label)
    if m or label.startswith("Sch"):
        return (m.group(1) if m else label.split(" para")[0]), "schedule"
    m = SUBSECTION.match(label)
    return (m.group(1).replace("*", "") if m else label), "section"


# %%
if __name__ == "__main__":
    main(sys.modules[__name__])
