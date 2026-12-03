# %% [markdown]
# # United Kingdom: Acts as enacted (legislation.gov.uk, The National Archives)
#
# **Drafting convention.** An Act of Parliament opens with its long title ("An Act to make provision about ...")
# and the enacting formula, then runs in numbered sections, each with a heading and numbered subsections ("3 (1)
# ...", "(2) ..."), grouped in Parts and Chapters. Schedules follow the sections and often hold a large share of
# the text (41% of UK legislative words): consequential amendments, repeals, the detail of new bodies. Amendments to
# other Acts quote the inserted text as a block ("after section 30 insert— “30A ...”").
#
# **Parsing rules.** legislation.gov.uk serves every Act as CLML XML; the *enacted* version (the text as passed)
# is used, not the revised one.
# * Each P1 (a section, or a paragraph of a Schedule) is a provision, split into its subsections (P2): "s. 3(2)",
#   "Sch. 2 para. 4(1)"; sections merge them into "s. 3" and "Sch. 2". The P1group title is the heading.
# * Sections quoted inside an amendment (BlockAmendment) belong to the provision that inserts them, and their
#   text is kept in quotation marks with its own numbering.
# * Lower levels (P3-P7) and list items go on their own lines; footnotes, commentaries, margin notes and images
#   are dropped. The long title is kept as a preamble row.
#
# **Metadata.** id: "ukpga/2024/25" (type, year, number). title: the short title. date: the date of Royal Assent
# (enactment). citation: the id. doc_type: statute. Types collected: UK Public General Acts (ukpga), Acts of the
# Scottish Parliament (asp), of Senedd Cymru (asc, and anaw before 2020) and of the Northern Ireland Assembly (nia),
# from 1988. The paper's topic coding and its applications use Westminster Acts only (in_topic_scope below); the
# disjointedness measures cover all five legislatures. robots.txt asks for 5 s between requests.

# %%
import re
import sys
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.build import main  # noqa: E402
from common.download import BaseScraper, LegalDocument, normalize_text  # noqa: E402

COUNTRY, LANGUAGE = "uk", "en"
SETTINGS = {"base_url": "https://www.legislation.gov.uk/", "min_interval_seconds": 5.0}
LEGISLATURES = ("ukpga", "asp", "asc", "anaw", "nia")

# %% [markdown]
# ## 1. Download and parse
# An Atom feed lists each type's items of a year; each item's enacted CLML is fetched.

# %%
BASE = "https://www.legislation.gov.uk/"
ATOM = "{http://www.w3.org/2005/Atom}"
SUB_LEVELS = {"P2", "P3", "P4", "P5", "P6", "P7"}          # levels below a section; each starts a line "(label) text"
SKIP = {"Pnumber", "Title", "Footnote", "FootnoteRef", "CommentaryRef", "Commentary",   # editorial apparatus
        "Footnotes", "Commentaries", "MarginNote", "MarginNoteRef", "Image", "Figure"}
ITEM_ID_RE = re.compile(r"/id/([a-z]+/\d{4}/\d+)")


def _local(el) -> str:
    from lxml import etree
    return etree.QName(el).localname if isinstance(el.tag, str) else ""


def _text(el) -> str:
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def _pnumber(el) -> str:
    for child in el:
        if _local(child) == "Pnumber":
            return _text(child)
    return ""


def _inside(el, names: set[str], stop=None) -> bool:
    parent = el.getparent()
    while parent is not None and parent is not stop:
        if _local(parent) in names:
            return True
        parent = parent.getparent()
    return False


class Scraper(BaseScraper):
    jurisdiction, source, doc_type = COUNTRY, "legislation_gov_uk", "statute"

    def discover(self, ids: list[str] | None = None, year: int | None = None, leg_type: str | None = None,
                 **_) -> Iterable[dict]:
        from lxml import etree
        if ids:
            for item in ids:
                item = item.strip("/")
                yield {"id": item, "url": f"{BASE}{item}/enacted/data.xml"}
            return
        year = year or date.today().year
        for kind in ([leg_type] if leg_type else LEGISLATURES):
            page = 1
            while True:
                resp = self.fetcher.get(f"{BASE}{kind}/{year}/data.feed", params={"page": page})
                feed = etree.fromstring(resp.content)
                entries = feed.findall(f"{ATOM}entry")
                for entry in entries:
                    m = ITEM_ID_RE.search(entry.findtext(f"{ATOM}id") or "")
                    if m:
                        yield {"id": m.group(1), "url": f"{BASE}{m.group(1)}/enacted/data.xml",
                               "title": entry.findtext(f"{ATOM}title") or ""}
                if not entries or not any(link.get("rel") == "next" for link in feed.findall(f"{ATOM}link")):
                    break
                page += 1

    def parse(self, ref: dict, raw: Any) -> LegalDocument:
        from lxml import etree
        root = etree.fromstring(raw if isinstance(raw, (bytes, bytearray)) else raw.encode())

        def meta(name: str) -> str:
            el = root.find(f".//{{*}}{name}")
            return _text(el) if el is not None else ""

        enacted, made = root.find(".//{*}EnactmentDate"), root.find(".//{*}Made")
        doc_date = (enacted.get("Date") if enacted is not None else "") or (made.get("Date") if made is not None else "")
        provisions = self._provisions(root)
        text = "\n\n".join(f"{p['label']} {p['heading']}".strip() + "\n" + p["text"] for p in provisions)
        long_title = meta("LongTitle")
        if long_title:
            provisions.insert(0, {"label": "Long title", "heading": "", "text": long_title})
            text = long_title + "\n\n" + text
        return LegalDocument(
            jurisdiction=self.jurisdiction, source=self.source,
            doc_type="statutory_instrument" if ref["id"].split("/")[0].endswith("si") else "statute",
            identifier=ref["id"], title=meta("title") or ref.get("title", ""), citation=ref["id"], date=doc_date,
            language="en", url=f"{BASE}{ref['id']}/enacted", text=normalize_text(text), provisions=provisions,
            metadata={"long_title": long_title, "version": "enacted"})

    def _provisions(self, root) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        for p1 in root.iter("{*}P1"):
            if _inside(p1, {"BlockAmendment", "P1"}):
                continue      # sections quoted inside amendments belong to the amending provision
            num = _pnumber(p1)
            schedule = self._schedule_label(p1)
            base = f"{schedule} para. {num}" if schedule else f"s. {num}"
            heading = ""
            parent = p1.getparent()
            if parent is not None and _local(parent) == "P1group":
                title = parent.find("{*}Title")
                heading = _text(title) if title is not None else ""
            subs = [el for el in p1.iter("{*}P2") if not _inside(el, {"BlockAmendment"}, stop=p1)]
            if subs:
                for p2 in subs:
                    body = self._render(p2)
                    if body:
                        out.append({"label": f"{base}({_pnumber(p2)})", "heading": heading, "text": body})
            else:
                body = self._render(p1)
                if body:
                    out.append({"label": base, "heading": heading, "text": body})
        return out

    @staticmethod
    def _schedule_label(el) -> str:
        parent = el.getparent()
        while parent is not None:
            if _local(parent) == "Schedule":
                number = parent.find("{*}Number")
                label = _text(number) if number is not None else "Schedule"
                return re.sub(r"(?i)^schedule\s*", "Sch. ", label).strip()
            parent = parent.getparent()
        return ""

    def _render(self, el) -> str:
        """Flatten one provision to text, one enumerated item per line."""
        lines = [""]
        self._walk(el, lines)
        return "\n".join(line.strip() for line in lines if line.strip())

    def _walk(self, el, lines: list[str], quoted: bool = False) -> None:
        for child in el:
            name = _local(child)
            if quoted and name == "P1":          # a whole section being inserted: "30A (1) ..."
                lines.append(f"{_pnumber(child)} ")
                self._walk(child, lines, quoted)
                continue
            if quoted and name == "Title":
                lines.append(_text(child))
                lines.append("")
                continue
            if not name or name in SKIP:
                continue
            if name in SUB_LEVELS:
                lines.append(f"({_pnumber(child)}) ")
                self._walk(child, lines, quoted)
            elif name == "BlockAmendment":       # quoted text inserted into another Act; keep its item structure
                lines.append("“")
                self._walk(child, lines, quoted=True)
                lines[-1] = lines[-1].rstrip() + "”"
            elif name in ("Text", "AppendText"):
                lines[-1] += ("" if name == "AppendText" else " ") + _text(child)
            elif name == "ListItem":
                lines.append("")
                self._walk(child, lines, quoted)
            else:
                self._walk(child, lines, quoted)


# %% [markdown]
# ## 2. From provisions to sections and units

# %%
SCHEDULE_ITEM = re.compile(r"^(Sch\.(?: [\w]+)?) para\.")       # "Sch. 2 para. 4(1)" -> "Sch. 2"
SUBSECTION = re.compile(r"^(s\. ?\*?[\dA-Z.]+?\*?)(\(.*)?$")      # "s. 3(2)" -> "s. 3"


def section_key(label: str) -> tuple[str, str]:
    m = SCHEDULE_ITEM.match(label)
    if m or label.startswith("Sch"):
        return (m.group(1) if m else label.split(" para")[0]), "schedule"
    m = SUBSECTION.match(label)
    return (m.group(1).replace("*", "") if m else label), "section"


def in_topic_scope(doc_id: str) -> bool:
    """Topic codes (and the paper's applications) cover Westminster Acts only: the devolved legislatures'
    Acts are not the national legislature's output."""
    return ".ukpga-" in doc_id


# %%
if __name__ == "__main__":
    main(sys.modules[__name__])
