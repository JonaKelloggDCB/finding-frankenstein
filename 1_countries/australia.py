# %% [markdown]
# # Australia: Commonwealth Acts as made (Federal Register of Legislation)
#
# **Drafting convention.** An Act opens with its long title ("An Act to ...") and the enacting words ("The
# Parliament of Australia enacts:"), then numbered sections grouped in Parts and Divisions. Changes to existing
# law sit in Schedules at the end: an amending Act is often ss. 1-3 (short title, commencement, "Schedules")
# plus Schedule 1, whose numbered items amend one Act after another, each under the amended Act's name
# ("Therapeutic Goods Act 1989", then "1  Subsection 5(1) ..."). Acts drafted before the Word templates are
# plain paragraphs: "12. " starts a section, under a short marginal heading ("Short title.").
#
# **Parsing rules.**
# * Modern Acts (Word paragraph classes): p.ActHead5 starts a section ("3  Schedules"), p.ActHead6 a schedule
#   ("Schedule 1—Amendments"), p.ItemHead a schedule item ("1  Subsection 5(1)"). Inside a schedule an ActHead5
#   is inserted text, not a new section. The table of contents, second-reading notes and endnotes are dropped.
# * Older Acts: "12. " at the start of a paragraph (outside quotation marks) starts s. 12, under the preceding
#   short line ending in "." as its heading; a "SCHEDULE" line starts the schedules.
# * Provisions are "s. 3" and "Sch. 1 para. 4"; sections merge subsections into "s. 3" and items into "Sch. 1".
# * Units: Schedules hold 68% of Australian legislative text, so a schedule is split at each amended Act's name
#   and at Part / Chapter / Division / Schedule headings. One row per schedule would hide what it bundles.
#
# **Metadata.** id: the register's id (C2015A00115). title: the Act's name. date: making date (assent).
# citation: "No. 115 of 2015". doc_type: principal-act or amending-act, the register's own flag, which also
# makes the law "amending". Collected: Acts as made from 1985 (the register goes back to 1901).

# %%
import re
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.build import main  # noqa: E402
from common.download import BaseScraper, LegalDocument, SkipDocument  # noqa: E402

COUNTRY, LANGUAGE = "australia", "en"
SETTINGS = {"base_url": "https://www.legislation.gov.au/", "min_interval_seconds": 1.0}   # robots.txt: 10 s on www

# %% [markdown]
# ## 1. Download and parse
# The register's API lists the Acts of a year; the text is the HTML inside the as-made EPUB.

# %%
API = "https://api.prod.legislation.gov.au/v1/titles"
TEXT = "https://www.legislation.gov.au/{id}/asmade/{day}/text/original/epub/OEBPS/document_1/document_1.html"
PAGE = "https://www.legislation.gov.au/{id}/asmade/text"
ENACT_RE = re.compile(r"^(?:BE IT ENACTED|The Parliament of Australia enacts)", re.I)
OLD_SEC_RE = re.compile(r"^(\d+[A-Z]{0,3})\.\s*(?:\(1\)\s*)?\S")
OLD_SCHED_RE = re.compile(r"^(?:THE\s+)?(?:FIRST|SECOND|THIRD|FOURTH|FIFTH)?\s*SCHEDULE\b\s*(\d+|[A-Z])?", re.I)
END_RE = re.compile(r"^(?:\[Minister.s second reading speech|NOTES?$|Endnotes?$|ENDNOTES?$)")
SCHED_NO_RE = re.compile(r"^Schedule\s+(\d+[A-Z]?)", re.I)
QUOTES = ("“", "\"", "‘", "'")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("\xa0", " ")).strip()


class Scraper(BaseScraper):
    jurisdiction, source, doc_type = COUNTRY, "frl", "act"

    def discover(self, ids: list[str] | None = None, year: int | None = None, **_) -> Iterable[dict]:
        if ids:
            for i in ids:
                yield {"id": i, "meta": self.fetcher.get(f"{API}('{i}')", use_cache=False).json()}
            return
        if year is None:
            raise ValueError("australia needs --years or --ids")
        skip = 0
        while True:
            data = self.fetcher.get(API, params={
                "$filter": f"collection eq 'Act' and year eq {year}", "$top": "100", "$skip": str(skip),
                "$orderby": "number", "$select": "id,name,makingDate,asMadeRegisteredAt,isPrincipal,number"},
                use_cache=False).json()
            rows = data.get("value") or []
            for t in rows:
                if t.get("asMadeRegisteredAt"):
                    yield {"id": t["id"], "meta": t}
            if len(rows) < 100:
                break
            skip += 100

    def fetch(self, ref: dict) -> tuple[Any, str]:
        day = ref["meta"]["asMadeRegisteredAt"][:10]
        return self.fetcher.get(TEXT.format(id=ref["id"], day=day)).content, "html"

    def parse(self, ref: dict, raw: Any) -> LegalDocument:
        from lxml import html as lhtml
        text = re.sub(r"^\s*<\?xml[^>]*\?>", "", raw.decode("utf-8", "replace"))
        root = lhtml.fromstring(text)
        paras = []
        for p in root.iter("p"):
            cls = p.get("class") or ""
            if cls.startswith("TOC") or cls in ("Header", "Footer"):
                continue
            t = _norm(p.text_content())
            if t:
                no = p.xpath(".//span[@class='CharSectno' or @class='CharAmSchNo' or @class='CharItemNo']")
                paras.append((cls, t, _norm(no[0].text_content()) if no else ""))
        if not paras:
            raise SkipDocument("empty document")
        modern = any(c == "ActHead5" for c, _, _ in paras)
        provisions = _modern(paras) if modern else _old(paras)
        if not any(p["label"].startswith(("s.", "Sch.")) for p in provisions):
            raise SkipDocument("no sections")
        meta = ref["meta"]
        return LegalDocument(
            jurisdiction=self.jurisdiction, source=self.source,
            doc_type="principal-act" if meta.get("isPrincipal") else "amending-act",
            identifier=ref["id"], title=_norm(meta.get("name", "")),
            citation=f"No. {meta.get('number')} of {(meta.get('makingDate') or '')[:4]}",
            date=(meta.get("makingDate") or "")[:10], language="en", url=PAGE.format(id=ref["id"]),
            text="\n\n".join(f"{p['label']} {p['heading']}".strip() + "\n" + p["text"] for p in provisions),
            provisions=provisions,
            metadata={"principal": bool(meta.get("isPrincipal")), "registered": meta.get("asMadeRegisteredAt", ""),
                      "style": "modern" if modern else "older"})


class _Builder:
    """Collects lines under the current label; start() closes the previous provision."""

    def __init__(self):
        self.out: list[dict[str, str]] = []
        self.label, self.heading, self.lines = "Preamble", "", []

    def start(self, label: str, heading: str = ""):
        self.flush()
        self.label, self.heading = label, heading

    def add(self, line: str):
        self.lines.append(line)

    def flush(self):
        if self.lines:
            self.out.append({"label": self.label, "heading": self.heading, "text": "\n".join(self.lines)})
        self.lines = []


def _modern(paras: list[tuple[str, str, str]]) -> list[dict[str, str]]:
    b = _Builder()
    started, sched = False, None
    for cls, t, no in paras:
        if not started:
            if cls == "ActHead5" or ENACT_RE.match(t):
                started = True
                if ENACT_RE.match(t):
                    b.add(t)
                    continue
            else:
                if (cls in ("LongT", "Page1") or t.startswith("An Act")) and t not in b.lines:
                    b.add(t)
                continue
        if cls == "2ndRd" or END_RE.match(t) or cls.startswith("ENotes"):
            break
        if cls == "ActHead6":
            m = SCHED_NO_RE.match(t) or SCHED_NO_RE.match(no)
            sched = m.group(1) if m else str(sum(1 for p in b.out if p["label"].startswith("Sch.")) + 1)
            b.start(f"Sch. {sched}", re.sub(r"^Schedule\s+\S+\s*[—-]\s*", "", t))
            continue
        if sched is None and cls == "ActHead5":
            n = no or t.split(" ")[0]
            b.start(f"s. {n}", _norm(t[len(n):]) if t.startswith(n) else t)
            continue
        if sched is not None and cls == "ItemHead":
            n = no or (t.split(" ")[0] if t[:1].isdigit() else "")
            b.start(f"Sch. {sched} para. {n}" if n else f"Sch. {sched}", _norm(t[len(n):]) if n else t)
            continue
        if cls.startswith("ActHead") and sched is None:
            continue   # Part / Division headings of the Act itself
        b.add(t)
    b.flush()
    return b.out


def _old(paras: list[tuple[str, str, str]]) -> list[dict[str, str]]:
    b = _Builder()
    started, sched, pending = False, None, ""
    for _cls, t, _no in paras:
        if not started:
            b.add(t)
            if ENACT_RE.match(t):
                started = True
            continue
        if END_RE.match(t):
            break
        m = OLD_SCHED_RE.match(t)
        if m and len(t) < 80:
            sched = m.group(1) or str(sum(1 for p in b.out if p["label"].startswith("Sch.")) + 1)
            b.start(f"Sch. {sched}")
            continue
        if sched is None and not t.startswith(QUOTES):
            m = OLD_SEC_RE.match(t)
            if m:
                b.start(f"s. {m.group(1)}", pending.rstrip("."))
                pending = ""
                b.add(t)
                continue
            if len(t) < 120 and not t[:1].isdigit() and not t.startswith("(") and t[:1].isupper() \
                    and t.endswith(".") and len(t.split()) <= 14:
                pending = t       # marginal heading of the next section
                continue
        if pending:
            b.add(pending)
            pending = ""
        b.add(t)
    b.flush()
    return b.out


# %% [markdown]
# ## 2. From provisions to sections and units

# %%
SCHEDULE_ITEM = re.compile(r"^(Sch\.(?: [\w]+)?) para\.")       # "Sch. 1 para. 4" -> "Sch. 1"
SUBSECTION = re.compile(r"^(s\. ?\*?[\dA-Z.]+?\*?)(\(.*)?$")      # "s. 3(2)" -> "s. 3"


def section_key(label: str) -> tuple[str, str]:
    m = SCHEDULE_ITEM.match(label)
    if m or label.startswith("Sch"):
        return (m.group(1) if m else label.split(" para")[0]), "schedule"
    m = SUBSECTION.match(label)
    return (m.group(1).replace("*", "") if m else label), "section"


AMENDING_DOC_TYPES = {"amending-act"}
# A schedule is cut at each amended Act's name ("Therapeutic Goods Act 1989", not an "Omit"/"Insert" line) and at
# Part / Chapter / Division / Schedule headings, including those of inserted text.
UNIT_SPLIT = ("schedule", re.compile(
    r"^(?=(?:(?:Part|Chapter|Division|Schedule) \d+[A-Z]?\s*[—–-]"
    r"|(?!Insert|Omit|Repeal|Add|After|Before|Substitute|Note)[A-Z][^\n]{2,160}?\b"
    r"(?:Act|Regulations?|Rules|Ordinance|Determination|Instrument|Code)(?: \(No\. ?\d+\))? \d{4}"
    r"(?: \([^)\n]{1,40}\))?\s*$))", re.M))

# %%
if __name__ == "__main__":
    main(sys.modules[__name__])
