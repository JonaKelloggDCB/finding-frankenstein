# %% [markdown]
# # Switzerland: federal Acts (Bundesgesetze) as published in the official compilation (AS, Fedlex)
#
# **Drafting convention.** A new federal Act opens with the enacting clause ("Die Bundesversammlung der
# Schweizerischen Eidgenossenschaft, ... beschliesst:") and runs in articles ("Art. 5  Heading"), each divided into
# numbered paragraphs ("1 Der Bundesrat ...", "2 ..."). An amending Act is divided into Roman-numeral parts: I
# amends the main law, II amends other laws (often in an Anhang), III sets the referendum and commencement. A
# referendum clause ("Dieses Gesetz untersteht dem fakultativen Referendum") closes most Acts.
#
# **Parsing rules.** The text is the PDF of the official compilation (structured XML exists only from mid-2022,
# so PDFs are used for every year to keep the corpus comparable). German version.
# * Running headers (lines repeated on half the pages or more), page numbers and footnotes ("1 BBl 2009 ...") are
#   removed; lines are re-flowed (a numbered paragraph or list item starts a new line; hyphenation is undone).
# * Everything up to "beschliesst:" is the preamble.
# * If a Roman numeral (I, II, ...) comes before the first article, the parts are the sections ("Teil I"), and
#   the Act is an amending Act; otherwise its articles are ("Art. 5", the rest of the line its heading).
# * An "Anhang" starts an annex. Inside an annex, "Art. N" lines are articles of the other Acts it amends, so they
#   stay in the annex.
#
# **Metadata.** id: "oc-2010-813" (from the ELI eli/oc/2010/813). title: the German title. date: publication date
# in the AS. citation: "AS 2010 813". doc_type: aenderungsgesetz (Roman-numeral parts) or bundesgesetz, which makes
# the law "amending". Collected: 1998 on. Switzerland has no head of government, so it is not in the paper's
# left-green test, but it is in every other measure.

# %%
import io
import re
import sys
from collections import Counter
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.build import main  # noqa: E402
from common.download import BaseScraper, LegalDocument, SkipDocument  # noqa: E402

COUNTRY, LANGUAGE = "switzerland", "de"
SETTINGS = {"base_url": "https://fedlex.data.admin.ch/", "min_interval_seconds": 1.0}

# %% [markdown]
# ## 1. Download and parse
# A SPARQL query lists a year's federal Acts (resource type 21) with the PDF of their German version.

# %%
SPARQL = "https://fedlex.data.admin.ch/sparqlendpoint"
QUERY = """PREFIX jolux: <http://data.legilux.public.lu/resource/ontology/jolux#>
SELECT ?act ?d ?title ?file ?fmt WHERE {{
  ?act a jolux:Act ; jolux:typeDocument <https://fedlex.data.admin.ch/vocabulary/resource-type/21> ;
       jolux:publicationDate ?d ; jolux:isRealizedBy ?e .
  ?e jolux:language <http://publications.europa.eu/resource/authority/language/DEU> ;
     jolux:title ?title ; jolux:isEmbodiedBy ?m .
  ?m jolux:format ?fmt ; jolux:isExemplifiedBy ?file .
  FILTER(?d >= "{y}-01-01"^^xsd:date && ?d <= "{y}-12-31"^^xsd:date)
  FILTER(STRSTARTS(STR(?act), "https://fedlex.data.admin.ch/eli/oc/"))
  FILTER(STRENDS(STR(?fmt), "PDF") || STRENDS(STR(?fmt), "PDFA") || STRENDS(STR(?fmt), "PDFX"))
}}"""
ROMAN_RE = re.compile(r"^(I|II|III|IV|V|VI|VII|VIII|IX|X|XI|XII)$")
ART_RE = re.compile(r"^Art\.\s*(\d+[a-z]*)\s*(.*)$")
FOOTNOTE_RE = re.compile(r"^\d{1,2}\s+(BBl|AS|SR|SDR|ABl|BG|Fassung|Eingefügt|Aufgehoben)\b")
NOISE_RE = re.compile(r"^(\d{1,5}|AS \d{4}|BG|[0-9]{4}-[0-9]{3,5}(\s+\d+)?)$")
ANNEX_RE = re.compile(r"^Anhang(?: \d+)?$")
START_RE = re.compile(r"\bbeschliesst\s*:?\s*$", re.I)


class Scraper(BaseScraper):
    jurisdiction, source, doc_type = COUNTRY, "fedlex", "bundesgesetz"

    def discover(self, ids: list[str] | None = None, year: int | None = None, **_) -> Iterable[dict]:
        years = [int(i.split("/")[2]) for i in ids] if ids else [year or date.today().year]
        wanted = {i.strip("/") for i in ids or []}
        for y in sorted(set(years)):
            rows = self.fetcher.get(SPARQL, params={"query": QUERY.format(y=y)},
                                    headers={"Accept": "application/sparql-results+json"},
                                    use_cache=False).json()["results"]["bindings"]
            acts: dict[str, dict] = {}
            for r in rows:
                eli = r["act"]["value"].split("fedlex.data.admin.ch/")[1]
                if wanted and eli not in wanted:
                    continue
                fmt = r["fmt"]["value"].rsplit("/", 1)[-1]
                ref = acts.setdefault(eli, {"id": eli, "date": r["d"]["value"], "title": r["title"]["value"]})
                rank = {"PDFA": 0, "PDF": 1, "PDFX": 2}.get(fmt, 3)     # prefer PDF/A, then PDF, then PDF/X
                if rank < ref.get("rank", 9):
                    ref.update(url=r["file"]["value"], rank=rank)
            yield from acts.values()

    def fetch(self, ref: dict) -> tuple[Any, str]:
        return self.fetcher.get(ref["url"]).content, "pdf"

    def parse(self, ref: dict, raw: Any) -> LegalDocument:
        import pypdf
        try:
            pages = [p.extract_text() or "" for p in pypdf.PdfReader(io.BytesIO(raw)).pages]
        except Exception as exc:  # noqa: BLE001
            raise SkipDocument(f"unreadable PDF: {exc}") from exc
        lines = _clean_pages(pages)
        start = next((i for i, ln in enumerate(lines) if START_RE.search(ln)), None)
        preamble = lines[:start + 1] if start is not None else []
        body = lines[start + 1:] if start is not None else lines
        roman_first = next((i for i, ln in enumerate(body) if ROMAN_RE.match(ln)), None)
        art_first = next((i for i, ln in enumerate(body) if ART_RE.match(ln)), None)
        roman_mode = roman_first is not None and (art_first is None or roman_first < art_first)

        provisions: list[dict[str, str]] = []
        if preamble:
            provisions.append({"label": "Preamble", "heading": "", "text": "\n".join(preamble)})
        label, heading, buf = None, "", []

        def flush():
            if label and buf:
                provisions.append({"label": label, "heading": heading, "text": _join(buf)})
            buf.clear()

        for line in body:
            if ANNEX_RE.match(line):
                flush()
                label, heading = line, ""
                continue
            if roman_mode and ROMAN_RE.match(line):
                flush()
                label, heading = f"Teil {line}", ""
                continue
            # inside an Anhang, "Art. N" lines are articles of the *other* acts it amends: keep them in the annex
            in_annex = bool(label) and label.startswith("Anhang")
            m = None if roman_mode or in_annex else ART_RE.match(line)
            if m:
                flush()
                label, heading = f"Art. {m.group(1)}", m.group(2)
                continue
            if label:
                buf.append(line)
        flush()
        if not any(p["label"] != "Preamble" for p in provisions):
            raise SkipDocument("no articles found")
        num = ref["id"].split("/")
        return LegalDocument(
            jurisdiction=self.jurisdiction, source=self.source,
            doc_type="aenderungsgesetz" if roman_mode else "bundesgesetz",
            identifier="-".join(num[1:]), title=re.sub(r"\s+", " ", ref.get("title", "")).strip(),
            citation=f"AS {num[2]} {num[3]}" if len(num) > 3 else ref["id"], date=ref.get("date", ""), language="de",
            url=f"https://www.fedlex.admin.ch/{ref['id']}/de",
            text="\n\n".join(f"{p['label']} {p['heading']}".strip() + "\n" + p["text"] for p in provisions),
            provisions=provisions, metadata={"pdf": ref.get("url", "")})


def _clean_pages(pages: list[str]) -> list[str]:
    """Drop running headers (lines repeated on several pages), page numbers, footnotes."""
    per_page = [[re.sub(r"\s+", " ", ln).strip() for ln in p.split("\n")] for p in pages]
    strip_tail = lambda ln: re.sub(r"\s+AS \d{4}$", "", ln).strip()  # noqa: E731
    counts = Counter(strip_tail(ln) for page in per_page for ln in set(page) if ln)
    out = []
    for page in per_page:
        for ln in page:
            core = strip_tail(ln)
            if not core or NOISE_RE.match(core) or FOOTNOTE_RE.match(core):
                continue
            if len(pages) > 2 and counts[core] >= max(2, len(pages) // 2) and len(core) < 120:
                continue
            out.append(core)
    return out


def _join(lines: list[str]) -> str:
    """Re-flow PDF lines: a numbered paragraph ("2 Der Bundesrat ...") or list item starts a new line; everything
    else continues the previous one (hyphenation undone)."""
    out: list[str] = []
    for ln in lines:
        new = re.match(r"^(\d{1,2}[a-z]?\s+[A-ZÄÖÜ]|[a-z]\.\s|\d+\.\s|–\s)", ln) or not out
        if new:
            out.append(ln)
        elif out[-1].endswith("-") and ln[:1].islower():
            out[-1] = out[-1][:-1] + ln
        else:
            out[-1] = f"{out[-1]} {ln}"
    return "\n".join(out)


# %% [markdown]
# ## 2. From provisions to sections and units
# Articles and Roman-numeral parts are sections; "Anhang" is an annex (shared rule).

# %%
def section_key(label: str) -> tuple[str, str]:
    return label, "section"


AMENDING_DOC_TYPES = {"aenderungsgesetz"}
TITLE_DESIGNATION = re.compile(r"^Bundesgesetz\s+", re.I)     # "Bundesgesetz über die ..." -> "über die ..."

# %%
if __name__ == "__main__":
    main(sys.modules[__name__])
