# %% [markdown]
# # United States: public laws as enacted (GovInfo, Government Publishing Office)
#
# **Drafting convention.** A public law (slip law) opens with its number, the bill it enacted and its long title
# ("An Act To ..."), then the enacting clause ("Be it enacted by the Senate and House of Representatives of the
# United States of America in Congress assembled,"). It runs in sections ("SECTION 1. SHORT TITLE.", "SEC. 2.
# ..."), each with a heading in capitals, grouped in titles and subtitles; large laws are divided into divisions
# (DIVISION A ...), each with its own section numbering, and open with a table of contents. Appropriations and
# joint resolutions write sections in mixed case ("Sec. 101."). Large omnibus laws bundle many bills into one.
#
# **Parsing rules.** The text is GovInfo's official HTML rendering of the slip law: one <pre> block.
# * Editorial notes (<<NOTE: ...>>), page markers and the legislative-history appendix are removed; the approval
#   date is read from the note next to the long title before notes are stripped.
# * A section starts at "SECTION N." or "SEC. N." (the rest of the line, and its upper-case continuation lines, is
#   the heading); a mixed-case "Sec. N." starts a section only when it runs on into a paragraph, not when it is a
#   table-of-contents entry. Sections in a division are labelled "Div. A, Sec. 101".
# * Paragraphs follow the slip law's hanging layout: a line indented deeper than the last, or opening with "(a)",
#   starts a new paragraph. Upper-case banners (TITLE I, Subtitle A) and the approval line are dropped.
# * A law without a "SEC. 1" (joint resolutions, older appropriations) carries its first operative text after the
#   enacting clause; that text becomes an "Unnumbered" section (postprocess_sections below).
#
# **Metadata.** id: the package id (PLAW-118publ5). title: GovInfo's title (the short title, or for about a fifth
# of laws, the Inflation Reduction Act among them, the long title). date: date of approval. citation: "Pub. L.
# 118-5". doc_type: statute. Collected: public laws from the 104th Congress (1995); private laws (named
# individuals) are skipped. Discovery uses the GovInfo API when GOVINFO_API_KEY is set (free at api.data.gov);
# without a key it walks the keyless bulk-data listing of each Congress.

# %%
import html as htmllib
import re
import sys
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.build import main  # noqa: E402
from common.download import BaseScraper, LegalDocument, SkipDocument, normalize_text  # noqa: E402

COUNTRY, LANGUAGE = "us", "en"
SETTINGS = {"base_url": "https://api.govinfo.gov/", "min_interval_seconds": 1.0, "auth_env": "GOVINFO_API_KEY"}

# %% [markdown]
# ## 1. Download and parse

# %%
API = "https://api.govinfo.gov/"
CONTENT = "https://www.govinfo.gov/content/pkg/"
SHORT_ID_RE = re.compile(r"^(\d{2,3})-(\d+)$")
SECTION_RE = re.compile(r"^(?:SECTION|SEC\.)\s+(\d+[A-Za-z]*)\.\s*(.*)$")
DIVISION_RE = re.compile(r"^\s*DIVISION\s+([A-Z]+)\b")
TOC_LINE_RE = re.compile(r"^\s*Sec\.\s+\d+[A-Za-z]*\.")
MIXED_SECTION_RE = re.compile(r"^Sec\.\s+(\d+[A-Za-z]*)\.\s*(.*)$")
NOTE_RE = re.compile(r"<<NOTE:.*?>>", re.DOTALL)
ENUM_RE = re.compile(r"^\((?:[a-z]{1,4}|[A-Z]{1,3}|\d{1,3})\)\s")
PAGE_RE = re.compile(r"\[\[Page [^\]]*\]\]")


class Scraper(BaseScraper):
    jurisdiction, source, doc_type = COUNTRY, "govinfo", "statute"

    @property
    def api_key(self) -> str:
        return self.config.get("auth_token") or "DEMO_KEY"

    def discover(self, ids: list[str] | None = None, year: int | None = None, **_) -> Iterable[dict]:
        if ids:
            for raw_id in ids:
                m = SHORT_ID_RE.match(raw_id)
                yield self._ref(f"PLAW-{m.group(1)}publ{m.group(2)}" if m else raw_id)
            return
        year = year or date.today().year
        if not self.config.get("auth_token"):
            yield from self._discover_bulk(year)
            return
        url = f"{API}published/{year}-01-01/{year}-12-31"
        params = {"collection": "PLAW", "pageSize": 100, "offsetMark": "*", "api_key": self.api_key}
        while url:
            data = self.fetcher.get(url, params=params, use_cache=False).json()
            for pkg in data.get("packages", []):
                if "publ" not in pkg["packageId"]:
                    continue  # private law
                yield self._ref(pkg["packageId"], title=pkg.get("title", ""), date_issued=pkg.get("dateIssued", ""))
            url = data.get("nextPage")
            params = {"api_key": self.api_key}   # nextPage carries offsetMark/pageSize; only the key is re-added

    def _discover_bulk(self, year: int) -> Iterable[dict]:
        congress = (year - 1789) // 2 + 1
        if congress < 113:
            # the bulk listing starts at the 113th Congress; before that, walk the law numbers until several in a
            # row don't exist
            yield from self._discover_probe(congress, year)
            return
        listing = self.fetcher.get(f"https://www.govinfo.gov/bulkdata/json/PLAW/{congress}/public",
                                   headers={"Accept": "application/json"}, use_cache=False).json()
        names = [f["name"][:-4] for f in listing.get("files", []) if f["name"].endswith(".xml")]
        names.sort(key=lambda n: int(re.sub(r"\D", "", n.split("publ")[-1]) or 0))
        for pkg in names:      # a Congress spans two years; parse() dates each law and drops the other year
            yield self._ref(pkg, filter_year=str(year))

    def _discover_probe(self, congress: int, year: int, max_misses: int = 6) -> Iterable[dict]:
        import httpx
        misses, n = 0, 0
        while misses < max_misses:
            n += 1
            ref = self._ref(f"PLAW-{congress}publ{n}", filter_year=str(year))
            try:
                resp = self.fetcher.get(ref["url"])  # cached: the other year of this Congress reuses it
            except httpx.HTTPStatusError:
                misses += 1
                continue
            if not _is_slip_law(resp.content):     # missing packages redirect to a 200 "Page Not Found" page
                misses += 1
                continue
            misses = 0
            yield {**ref, "payload": resp.content}

    def fetch(self, ref: dict) -> tuple[Any, str]:
        if "payload" in ref:          # already downloaded while probing
            return ref["payload"], "htm"
        return super().fetch(ref)

    @staticmethod
    def _ref(pkg: str, **extra) -> dict:
        return {"id": pkg, "url": f"{CONTENT}{pkg}/html/{pkg}.htm", **extra}

    def parse(self, ref: dict, raw: Any) -> LegalDocument:
        page = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
        if not _is_slip_law(page):
            raise ValueError("not a slip law (GovInfo 'Page Not Found')")
        m = re.search(r"<pre>(.*)</pre>", page, re.DOTALL | re.IGNORECASE)
        body = htmllib.unescape(m.group(1) if m else re.sub(r"<[^>]+>", "", page))
        # the approval date sits in an editorial note next to the long title: "<<NOTE: July 11, 2026 - [H.R. 6644]>>"
        note_date = re.search(r"<<NOTE:\s*([A-Z][a-z]+\.?\s+\d{1,2},\s+\d{4})\s*-", body)
        body = PAGE_RE.sub("", NOTE_RE.sub("", body))
        body = body.replace("``", "“").replace("''", "”")
        body = re.split(r"\n\s*LEGISLATIVE HISTORY--", body)[0]    # not enacted text
        pkg = ref["id"]
        num = re.match(r"PLAW-(\d+)publ(\d+)", pkg)
        citation = f"Pub. L. {num.group(1)}-{num.group(2)}" if num else pkg
        title = ref.get("title") or self._title_from_text(body) or citation
        approved = re.search(r"Approved\s+([A-Z][a-z]+\.? \d{1,2}, \d{4})", body)
        doc_date = (ref.get("date_issued", "")
                    or (_iso(re.sub(r"\s+", " ", note_date.group(1))) if note_date else "")
                    or (_iso(approved.group(1)) if approved else ""))
        if ref.get("filter_year") and doc_date[:4] and doc_date[:4] != ref["filter_year"]:
            raise SkipDocument(f"approved {doc_date}, outside {ref['filter_year']}")
        provisions = self._provisions(body)
        return LegalDocument(
            jurisdiction=self.jurisdiction, source=self.source, doc_type=self.doc_type, identifier=pkg, title=title,
            citation=citation, date=doc_date, language="en", url=f"https://www.govinfo.gov/app/details/{pkg}",
            text=normalize_text("\n\n".join(f"{p['label']} {p['heading']}".strip() + "\n" + p["text"]
                                            for p in provisions)),
            provisions=provisions, metadata={"approved": approved.group(1) if approved else ""})

    @staticmethod
    def _title_from_text(body: str) -> str:
        short = re.search(r"may be cited as (?:the )?“([^”]{3,200})”", re.sub(r"\s+", " ", body))
        if short:
            return short.group(1)
        flat = re.sub(r"\s+", " ", body)      # otherwise the long title: "An Act To designate ..."
        long_title = re.search(r"\b(?:An Act|Joint Resolution)\s+((?:To|Making|Relating|Providing|Proposing|"
                               r"Authorizing|Designating|Approving|Disapproving|Extending|Amending)\b[^.]{3,300}\.)",
                               flat)
        return long_title.group(1) if long_title else ""

    def _provisions(self, body: str) -> list[dict[str, str]]:
        """Split the slip law into sections; paragraphs become lines."""
        out: list[dict[str, str]] = []
        label, heading, division = "Preamble", "", ""
        paragraphs: list[str] = []
        current: list[str] = []

        def flush_paragraph():
            if current:
                paragraphs.append(" ".join(current))
                current.clear()

        def flush_section():
            flush_paragraph()
            text = "\n".join(p for p in paragraphs if p)
            if text:
                out.append({"label": label, "heading": heading, "text": text})
            paragraphs.clear()

        heading_open = in_toc = False
        prev_indent = 0
        lines = body.splitlines()
        recent: list[str] = []   # last few non-blank lines, to spot a "table of contents" lead-in
        for i, line in enumerate(lines):
            stripped = line.strip()
            indent = len(line) - len(line.lstrip(" "))
            sec = SECTION_RE.match(stripped)
            if not sec and TOC_LINE_RE.match(line) and _is_body_section(lines, i, in_toc, recent):
                # joint resolutions and appropriations write body sections as "Sec. 2." in mixed case, like
                # table-of-contents entries: a body section runs on into a hanging paragraph, a TOC entry is
                # followed by another entry
                sec = MIXED_SECTION_RE.match(stripped)
            if stripped:
                recent = (recent + [stripped])[-3:]
            div = DIVISION_RE.match(line)
            if sec and sec.re is MIXED_SECTION_RE:
                flush_section()
                prefix = f"Div. {division}, " if division else ""
                label, heading, heading_open, in_toc = f"{prefix}Sec. {sec.group(1)}", "", False, False
                current.append(sec.group(2).strip())
                prev_indent = indent
            elif sec:
                flush_section()
                prefix = f"Div. {division}, " if division else ""
                label, heading = f"{prefix}Sec. {sec.group(1)}", sec.group(2).strip()
                heading_open, in_toc = not heading.endswith("."), False
                heading = heading.rstrip(".").title()
            elif heading_open and stripped:
                heading = f"{heading} {stripped.rstrip('.').title()}"   # headings wrap onto upper-case lines
                heading_open = not stripped.endswith(".")
            elif div and not in_toc:
                flush_section()
                division = div.group(1)
                label, heading = f"Div. {division}", stripped
            elif not stripped:
                flush_paragraph()
            elif TOC_LINE_RE.match(line):
                in_toc = True
                flush_paragraph()
            elif in_toc and indent >= 10:
                continue  # wrapped table-of-contents entry
            elif _is_structural_heading(stripped) or stripped.startswith("Approved "):
                flush_paragraph()   # TITLE/Subtitle banners, approval line
            else:
                # hanging layout: the first line of a paragraph is indented deeper than its continuations and
                # usually opens with "(a)"
                if current and (ENUM_RE.match(stripped) or indent > prev_indent):
                    flush_paragraph()
                current.append(stripped)
                prev_indent = indent
        flush_section()
        # drop the header block ("[118th Congress Public Law 5]" ... "An Act") from the preamble
        if out and out[0]["label"] == "Preamble":
            kept = [ln for ln in out[0]["text"].split("\n")
                    if not ln.startswith("[") and not re.match(r"^(Public Law|\d+\w* Congress|An Act)\b", ln)
                    and not ln.isupper()]
            out[0]["text"] = "\n".join(kept)
            if not out[0]["text"]:
                out.pop(0)
        return out


def _is_slip_law(content: bytes | str) -> bool:
    head = content[:3000]
    if isinstance(head, bytes):
        head = head.decode("utf-8", errors="replace")
    return "Public Law" in head or "PUBLIC LAW" in head


def _is_body_section(lines: list[str], i: int, in_toc: bool, recent: list[str]) -> bool:
    """Is the mixed-case "Sec. N." line at `i` a section of the law, not a table-of-contents entry?"""
    if any("table of contents" in r.lower() for r in recent):
        return False
    nxt = next((ln for ln in lines[i + 1:i + 4] if ln.strip()), "")
    if TOC_LINE_RE.match(nxt):
        return False            # a run of entries
    blank_after = i + 1 < len(lines) and not lines[i + 1].strip()
    nxt_indent = len(nxt) - len(nxt.lstrip(" "))
    if in_toc and (blank_after or nxt_indent >= 10):
        return False            # last entry of a TOC, or a wrapped entry
    return True


def _is_structural_heading(line: str) -> bool:
    letters = re.sub(r"[^A-Za-z]", "", line)
    return bool(letters) and line.upper() == line and len(line) < 160 and not line.endswith(".")


def _iso(human: str) -> str:
    from datetime import datetime
    for fmt in ("%B %d, %Y", "%b. %d, %Y", "%b %d, %Y"):
        try:
            return datetime.strptime(human, fmt).date().isoformat()
        except ValueError:
            continue
    return ""


# %% [markdown]
# ## 2. From provisions to sections and units
# Every "Sec." (and "Div. A, Sec. 101") is a section; a division banner with text of its own is one too.

# %%
def section_key(label: str) -> tuple[str, str]:
    return label, "section"


ENACTING_RE = re.compile(r"(?:Be it enacted|Resolved) by the Senate and House of Representatives"
                         r".*?(?:assembled|Congress),?\s*", re.S)


def postprocess_sections(rows: list[dict]) -> list[dict]:
    """Slip laws without a "Sec. 1" carry their first operative text in the preamble, after the enacting clause:
    that text becomes an "Unnumbered" section (if it has at least ten words)."""
    if not rows or rows[0]["kind"] != "preamble":
        return rows
    pre = rows[0]
    m = ENACTING_RE.search(pre["text"])
    if not m:
        return rows
    rest = pre["text"][m.end():].strip()
    if len(rest.split()) < 10:
        return rows
    head = pre["text"][:m.end()].strip()
    body = {**pre, "section_label": "Unnumbered", "kind": "section", "text": rest, "n_words": len(rest.split())}
    return [{**pre, "text": head, "n_words": len(head.split())}, body] + rows[1:]


# %%
if __name__ == "__main__":
    main(sys.modules[__name__])
