# %% [markdown]
# # European Union: regulations and directives of Parliament and Council (Publications Office, Cellar)
#
# **Drafting convention.** An act opens with its title ("Regulation (EU) 2024/1689 of the European Parliament
# and of the Council of 13 June 2024 laying down ..."), the citations ("Having regard to ...") and the numbered
# recitals ("(12) ..."), then the enacting formula ("HAVE ADOPTED THIS REGULATION:"). The operative part is a
# run of articles, each with a title ("Article 5 / Prohibited AI practices") and numbered paragraphs ("1.",
# "2."); annexes (ANNEX I, ...) follow, and can be long (technical lists, tables, whole accounting systems).
#
# **Parsing rules.**
# * Acts with ELI markup (roughly 2014 on): recitals are div#rct_N, articles div#art_N with their paragraphs as
#   div#00N.00K, annexes div#anx_X. An annex whose div holds only a contents list takes the following sibling
#   divs until the next unit (e.g. the ESA 2010 regulation). Footnotes are dropped.
# * Older acts come as plain text: recitals are "(N) ..." or "Whereas ..." lines before the enacting formula;
#   articles start at "Article N" (the next short line is the article's title); "1. " starts a paragraph;
#   "Done at Brussels" ends the act. Old Official Journal typesetting spaces punctuation out, which is undone.
# * Provisions are "Recital 12", "Art. 5(1)" and "Annex I"; sections merge the paragraphs into "Art. 5".
#
# **Metadata.** id: the CELEX number (32024R1689). title: the full title; acts stored with only their
# designation get the official English title from the Publications Office afterwards (after_download below).
# date: the date of the act. doc_type: regulation, directive or decision (from the CELEX letter). Only acts by
# the EU's legislators are collected: authored by the European Parliament and/or the Council (without that
# filter the 1990s alone add about 3,000 Commission regulations a year). An act the Council adopted alone is
# tagged enacted_by "council", so it is not comparable with acts of a legislature. Collected: 1980 on.
# EUR-Lex itself now sits behind a JavaScript challenge, so the text comes from Cellar, the repository behind it.

# %%
import json
import re
import sys
import warnings
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.build import main  # noqa: E402
from common.download import DATA, BaseScraper, LegalDocument, html_to_text  # noqa: E402

COUNTRY, LANGUAGE = "eu", "en"
SETTINGS = {"base_url": "http://publications.europa.eu/", "min_interval_seconds": 1.0}

# %% [markdown]
# ## 1. Download and parse
# A SPARQL query lists a year's regulations and directives by Parliament and/or Council; Cellar serves each act's
# XHTML by content negotiation (`--ids 32024R1689` fetches single acts).

# %%
SPARQL = "https://publications.europa.eu/webapi/rdf/sparql"
CELLAR = "http://publications.europa.eu/resource/celex/"
CORPORATE_BODY = "http://publications.europa.eu/resource/authority/corporate-body/"
RESOURCE_TYPE = "http://publications.europa.eu/resource/authority/resource-type/"
QUERY = """PREFIX cdm: <http://publications.europa.eu/ontology/cdm#>
SELECT DISTINCT ?celex ?date ?type WHERE {{
  ?w cdm:resource_legal_id_celex ?celex ;
     cdm:work_date_document ?date ;
     cdm:work_has_resource-type ?type .
  VALUES ?type {{ {types} }}
  {author_clause}
  FILTER(?date >= "{start}"^^xsd:date && ?date <= "{end}"^^xsd:date)
  FILTER(REGEX(STR(?celex), "^3[0-9]{{4}}[RLD][0-9]{{4}}$"))
}} ORDER BY ?date ?celex"""
LABEL_CELL_RE = re.compile(r"^(\(?[0-9a-zA-Z]{1,5}\)|[0-9]{1,3}\.|—|–|-|•)$")
PARA_NUM_RE = re.compile(r"^\d{1,3}\.\s+")
DATE_RE = re.compile(r"\bof (\d{1,2} [A-Z][a-z]+ \d{4})")
UNIT_ID_RE = re.compile(r"^(rct_\d+|art_\d+[a-z]?|anx_[A-Z0-9]+)$")


class Scraper(BaseScraper):
    jurisdiction, source, doc_type = COUNTRY, "cellar", "legislation"

    def discover(self, ids: list[str] | None = None, year: int | None = None,
                 types: str | list[str] = "REG,DIR", authors: str = "EP,CONSIL", **_) -> Iterable[dict]:
        if ids:
            for celex in ids:
                yield {"id": celex, "url": f"{CELLAR}{celex}"}
            return
        year = year or date.today().year
        if isinstance(types, str):
            types = [t.strip().upper() for t in types.split(",") if t.strip()]
        author_clause = ""
        if authors and authors.upper() != "ALL":
            bodies = " ".join(f"<{CORPORATE_BODY}{a.strip().upper()}>" for a in authors.split(","))
            author_clause = f"?w cdm:work_created_by_agent ?author . VALUES ?author {{ {bodies} }}"
        query = QUERY.format(types=" ".join(f"<{RESOURCE_TYPE}{t}>" for t in types), author_clause=author_clause,
                             start=f"{year}-01-01", end=f"{year}-12-31")
        resp = self.fetcher.get(SPARQL, params={"query": query},
                                headers={"Accept": "application/sparql-results+json"}, use_cache=False)
        seen: set[str] = set()
        for row in resp.json()["results"]["bindings"]:
            celex = row["celex"]["value"]
            if celex in seen:
                continue
            seen.add(celex)
            yield {"id": celex, "url": f"{CELLAR}{celex}", "date": row["date"]["value"],
                   "resource_type": row["type"]["value"].rsplit("/", 1)[-1]}

    def fetch(self, ref: dict) -> tuple[Any, str]:
        resp = self.fetcher.get(ref["url"], headers={"Accept": "application/xhtml+xml, text/html;q=0.9",
                                                     "Accept-Language": "eng"})
        return resp.content, "xhtml"

    def parse(self, ref: dict, raw: Any) -> LegalDocument:
        from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
        warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)   # Cellar serves XHTML
        html = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
        soup = BeautifulSoup(html, "lxml")
        for note in soup.select(".oj-note-tag, .oj-note, script, style"):
            note.decompose()
        title_parts = [p.get_text(" ", strip=True) for p in soup.select(".eli-main-title p")]
        title = " ".join(title_parts) or (soup.title.get_text(strip=True) if soup.title else "")
        title = re.sub(r"\s+", " ", title)
        date_match = DATE_RE.search(title)

        provisions = _provisions(soup)
        if not provisions:
            # older acts (roughly pre-2014) come as plain HTML without ELI markup
            flat = html_to_text(html)
            provisions = _provisions_from_text(flat)
            date_match = date_match or DATE_RE.search(flat[:3000])
            if not title_parts or title.startswith("EUR-Lex"):
                # the first line naming the act carries the full title:
                # "Council Regulation (EC) No 2579/2000 of 17 November 2000 amending ..."
                heading = re.search(
                    r"^((?:Commission |Council |European Parliament and Council )?"
                    r"(?:Regulation|Directive|Decision)\b.{10,}\bof \d{1,2} \w+ \d{4}\b.*)$", flat, re.M | re.I)
                if heading:
                    title = heading.group(1).strip()
        text = "\n\n".join(f"{p['label']} {p['heading']}".strip() + "\n" + p["text"]
                           for p in provisions) or html_to_text(html)
        celex = ref["id"]
        return LegalDocument(
            jurisdiction=self.jurisdiction, source=self.source,
            doc_type={"R": "regulation", "L": "directive", "D": "decision"}.get(celex[5:6] if len(celex) > 5 else "",
                                                                                 "legislation"),
            identifier=celex, title=title, citation=f"CELEX:{celex}",
            date=ref.get("date") or (_iso(date_match.group(1)) if date_match else ""), language="en",
            url=f"https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:{celex}",
            text=text, provisions=provisions, metadata={"celex": celex, "resource_type": ref.get("resource_type", "")})


def _provisions(soup) -> list[dict[str, str]]:
    """Recitals, article paragraphs and annexes from the ELI markup."""
    out: list[dict[str, str]] = []
    for unit in soup.find_all("div", id=re.compile(r"^(rct_\d+|art_\d+[a-z]?|anx_[A-Z0-9]+)$")):
        uid = unit["id"]
        if uid.startswith("rct_"):
            text = _render(unit)
            if text:   # a recital opens with its own number "(12)": that is the label
                out.append({"label": f"Recital {uid[4:]}", "heading": "", "text": re.sub(r"^\(\d+\)\s*", "", text)})
        elif uid.startswith("art_"):
            num = uid[4:]
            sti = unit.select_one(".oj-sti-art")
            heading = sti.get_text(" ", strip=True) if sti else ""
            for t in unit.select(".oj-ti-art, .oj-sti-art"):
                t.decompose()
            paras = unit.find_all("div", id=re.compile(r"^\d{3}\.\d{3}$"), recursive=False)
            if paras:
                for para in paras:
                    k = str(int(para["id"].split(".")[1]))
                    text = PARA_NUM_RE.sub("", _render(para))
                    if text:
                        out.append({"label": f"Art. {num}({k})", "heading": heading, "text": text})
            else:
                text = _render(unit)
                if text:
                    out.append({"label": f"Art. {num}", "heading": heading, "text": text})
        else:
            text = "\n".join(t for t in [_render(unit)] + [_render(x) for x in _annex_tail(unit)] if t)
            if text:
                first, _, rest = text.partition("\n")   # "ANNEX I" \n title \n body
                heading, _, body = rest.partition("\n")
                out.append({"label": f"Annex {uid[4:]}", "heading": heading, "text": body or rest or first})
    return out


def _annex_tail(unit) -> list:
    """Very long annexes (e.g. ESA 2010, 32013R0549) put only a contents list in the anx_ div; the chapters follow
    as sibling divs, which belong to the annex until the next recital/article/annex unit."""
    tail = []
    for sib in unit.find_next_siblings():
        if sib.name != "div" or UNIT_ID_RE.match(sib.get("id", "")) or sib.find("div", id=UNIT_ID_RE):
            break
        tail.append(sib)
    return tail


# Pre-1990s acts are typeset in capitals: "ARTICLE 1", "WHEREAS ...", "DONE AT BRUSSELS".
ARTICLE_RE = re.compile(r"^Article\s+(\d+[a-z]?)\s*$", re.I)
WHEREAS_RE = re.compile(r"^whereas\b", re.I)
# some 1980s renderings run the article number into its first line: "Article 1 1. The volume ..."
ARTICLE_INLINE_RE = re.compile(r"^Article\s+(\d+[a-z]?)\s+((?:\d{1,3}\.\s|[A-Z]).*)$")
RECITAL_RE = re.compile(r"^\((\d+)\)\s+(.*)$")
ADOPTED_RE = re.compile(r"\bHA(S|VE) ADOPTED THIS\b|\bHAS DECIDED AS FOLLOWS\b")


def _provisions_from_text(flat: str) -> list[dict[str, str]]:
    """Recitals and articles from the plain-text rendering of an older act."""
    out: list[dict[str, str]] = []
    lines = [ln.strip() for ln in flat.split("\n") if ln.strip()]
    has_formula = any(ADOPTED_RE.search(ln) for ln in lines)
    in_articles = False
    art, heading, para, buf = None, "", "", []

    def flush():
        if art and buf:
            out.append({"label": f"Art. {art}({para})" if para else f"Art. {art}", "heading": heading,
                        "text": "\n".join(buf)})
        buf.clear()

    for i, line in enumerate(lines):
        if not in_articles:
            if ADOPTED_RE.search(line):
                in_articles = True
                continue
            if not has_formula and ARTICLE_INLINE_RE.match(line):
                in_articles = True   # no enacting formula in this rendering; articles start here
            else:
                m = RECITAL_RE.match(line)
                if m and (m.group(2)[:1].isupper() or m.group(2).lower().startswith("whereas")):
                    out.append({"label": f"Recital {m.group(1)}", "heading": "", "text": m.group(2)})
                elif WHEREAS_RE.match(line):     # unnumbered recitals, one "Whereas ..." clause per line
                    n = sum(o["label"].startswith("Recital") for o in out) + 1
                    out.append({"label": f"Recital {n}", "heading": "", "text": line})
                continue
        if line.lower().startswith("done at "):
            break
        m = ARTICLE_RE.match(line)
        inline = None if m else ARTICLE_INLINE_RE.match(line)
        if inline:
            flush()
            art, para, heading = inline.group(1), "", ""
            line = inline.group(2)
        elif m:
            flush()
            art, para, heading = m.group(1), "", ""
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            if nxt and len(nxt) < 120 and not nxt.endswith((".", ":", ";")) and not ARTICLE_RE.match(nxt):
                heading = nxt
            continue
        if art is None or line == heading or re.match(r"^(CHAPTER|SECTION|TITLE|PART)\b", line, re.I):
            continue
        line = _tidy(line)
        pm = re.match(r"^(\d{1,3}) ?\.\s+(.*)$", line)
        if pm:
            flush()
            para, line = pm.group(1), pm.group(2)
        buf.append(line)
    flush()
    return out


def _tidy(line: str) -> str:
    """Old OJ typesetting spaces punctuation out: "MARKET , ( 3 ) OF" -> "MARKET, (3) OF"."""
    line = re.sub(r"\s+([,.;:)])", r"\1", line)
    return re.sub(r"\(\s+", "(", line)


def _render(el) -> str:
    """One line per paragraph; a point's "(a)" label cell is prefixed to its text."""
    lines: list[str] = []
    pending_label = ""
    for p in el.find_all("p"):
        text = re.sub(r"\s+", " ", p.get_text(" ", strip=True)).strip()
        text = re.sub(r"\s+([,.;:)])", r"\1", text).replace("( ", "(")
        if not text:
            continue
        cell = p.find_parent("td")
        if cell is not None and LABEL_CELL_RE.match(text) and cell.find_next_sibling("td") is not None:
            pending_label = text
            continue
        lines.append(f"{pending_label} {text}".strip() if pending_label else text)
        pending_label = ""
    return "\n".join(lines)


def _iso(human: str) -> str:
    from datetime import datetime
    try:
        return datetime.strptime(human, "%d %B %Y").date().isoformat()
    except ValueError:
        return ""


TITLE_QUERY = """PREFIX cdm: <http://publications.europa.eu/ontology/cdm#>
SELECT ?celex ?t WHERE {{
 VALUES ?celex {{ {values} }}
 ?w cdm:resource_legal_id_celex ?celex .
 ?e cdm:expression_belongs_to_work ?w ;
    cdm:expression_uses_language <http://publications.europa.eu/resource/authority/language/ENG> ;
    cdm:expression_title ?t . }}"""


def after_download(data_dir: Path = DATA) -> None:
    """Acts whose stored title is only the designation ("COUNCIL DIRECTIVE", "REGULATION (EC) No 852/2004 OF THE
    ...") get the official English title from the Publications Office (the old title is kept in metadata)."""
    from common.download import Fetcher, Storage
    has_purpose = re.compile(r"\bof \d{1,2} \w+ \d{4}\b.{8,}", re.I)
    todo: dict[str, Path] = {}
    for path in sorted((Path(data_dir) / "processed/eu/cellar").glob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        if not has_purpose.search(d.get("title", "")):
            todo[d["identifier"]] = path
    storage, fetcher, ids, fixed = Storage(data_dir), Fetcher(cache_enabled=False), list(todo), 0
    for i in range(0, len(ids), 150):
        values = " ".join(f'"{c}"^^xsd:string' for c in ids[i:i + 150])
        rows = fetcher.get(SPARQL, params={"query": TITLE_QUERY.format(values=values)},
                           headers={"Accept": "application/sparql-results+json"}).json()
        for b in rows["results"]["bindings"]:
            d = json.loads(todo[b["celex"]["value"]].read_text(encoding="utf-8"))
            d.pop("doc_id", None)
            doc = LegalDocument(**d)
            doc.metadata = {**doc.metadata, "stored_title": doc.title}
            doc.title = re.sub(r"\s+", " ", b["t"]["value"]).strip()
            storage.save_document(doc)
            fixed += 1
    fetcher.close()
    print(f"eu titles: {fixed} of {len(todo)} acts without a descriptive title filled in")


# %% [markdown]
# ## 2. From provisions to sections and units

# %%
ARTICLE_PARAGRAPH = re.compile(r"^(Art\. [^()]+?)(\(.*)?$")      # "Art. 5(1)" -> "Art. 5"


def section_key(label: str) -> tuple[str, str]:
    if label.startswith("Annex"):
        return label, "annex"
    m = ARTICLE_PARAGRAPH.match(label)
    return (m.group(1) if m else label), "section"


# "Regulation (EU) 2024/1689 of the European Parliament and of the Council of 13 June 2024 laying down ..."
# -> "laying down ..."
TITLE_DESIGNATION = re.compile(r"^.*?\bof \d{1,2} \w+ \d{4}\s*", re.I)
# only the purpose decides whether an act amends: "... and repealing Directive X" is a new act
AMENDING_TEST_ON = "purpose"


def enacted_by(doc_type: str, title: str) -> str:
    """Acts adopted by the Council alone (no "European Parliament" in the title) are not a legislature's acts."""
    return "legislature" if re.search(r"European Parliament", title or "", re.I) else "council"


# %%
if __name__ == "__main__":
    main(sys.modules[__name__])
