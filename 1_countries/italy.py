# %% [markdown]
# # Italy: primary legislation in its original published text (Normattiva)
#
# **Drafting convention.** An Italian act is a run of articles ("Art. 1"), each divided into numbered commi
# ("1.", "2.", ...), often with a heading in brackets. Attachments follow (Allegato, Tabella, Elenco). Much of
# Italian legislation is made by the government and converted or authorised by Parliament: a decree-law
# (decreto-legge) has force at once and must be converted into law within 60 days; the conversion law is one
# article plus an annex (Allegato) listing every change Parliament made to the decree, article by article
# ("All'articolo 3: al comma 1, le parole ... sono sostituite dalle seguenti: ..."). Ratification laws print the
# treaty after the law.
#
# **Parsing rules.** Normattiva exports each act as Akoma Ntoso; the "@originale" version is the text as published
# in the Gazzetta Ufficiale.
# * Each comma is a provision "Art. 5(2)" (an article without commi is "Art. 5"); sections merge commi into
#   articles. The article's place in the book/part/title/chapter hierarchy goes into `part`.
# * Attachments are kept as annexes ("Allegato 1"), except the treaty printed after a ratification law, which
#   is labelled "Treaty: ..." (kind "treaty": not the law's own text, so not scored). Footnotes are dropped;
#   pre-formatted Gazzetta text splits at blank lines; a lone "a)" or "1." prefixes the line after it.
# * Units: a conversion annex is split at each "All'articolo N" (the changes to one article of the decree) and
#   at article headings ("Art. N" in treaties and codes), so that one row does not hide the whole conversion.
#
# **Metadata.** id: "legge:2015-12-28;208" (type, date, number). title: the act's title (ELI), its redaction code
# removed. date: date of the act (emanazione). citation: "LEGGE 28 dicembre 2015, n. 208". doc_type: legge,
# legge-costituzionale, decreto-legge or decreto-legislativo. Decree-laws and legislative decrees are made by the
# government (enacted_by "executive"), so they are not comparable with acts of a legislature; conversion laws are.
# Kept in `metadata`: URN, ELI, redaction code, Gazzetta date, number and supplement. Collected: 1948 on.
# The export follows the act opened in the session, so each act takes two requests: its page, then the export.

# %%
import html as htmllib
import re
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.build import main  # noqa: E402
from common.download import BaseScraper, LegalDocument, SkipDocument  # noqa: E402

COUNTRY, LANGUAGE = "italy", "it"
SETTINGS = {"base_url": "https://www.normattiva.it/", "min_interval_seconds": 1.0}

# %% [markdown]
# ## 1. Download and parse
# The open-data search lists a year's acts by type (100 a page); each act's page links its Akoma Ntoso export.

# %%
SEARCH = "https://api.normattiva.it/t/normattiva.api/bff-opendata/v1/api/v1/ricerca/avanzata"
PAGE = "https://www.normattiva.it/uri-res/N2Ls?urn:nir:stato:{urn}@originale"
EXPORT = "https://www.normattiva.it/do/atto/caricaAKN?"
AKN_LINK_RE = re.compile(r'caricaAKN\?([^"\']+)')
TYPES = {"LEGGE": "legge", "LEGGE COSTITUZIONALE": "legge.costituzionale",      # search denomination -> URN type
         "DECRETO-LEGGE": "decreto.legge", "DECRETO LEGISLATIVO": "decreto.legislativo"}
CITATION = {"legge": "Legge", "legge.costituzionale": "Legge costituzionale",
            "decreto.legge": "Decreto-legge", "decreto.legislativo": "Decreto legislativo"}
ID_RE = re.compile(r"^([a-z.]+):(\d{4}-\d{2}-\d{2});(\d+\w*)$")
ART_NUM_RE = re.compile(r"^Art(?:icolo|\.)?\s*(.+?)\.?$", re.I)
RATIFICATION_RE = re.compile(r"^(?:Ratifica|Adesione|Approvazione|Esecuzione)\b", re.I)
TITLE_CODE_RE = re.compile(r"\s*\(\d{2}[A-Z]\w{5,6}\)\s*$")   # "(15G00222)" redaction code
# block elements start a new line; a lone "a)" / "1." line prefixes the next one
BLOCK = {"p", "intro", "point", "list", "wrapUp", "tr", "blockList", "item", "alinea",
         "paragraph", "subparagraph", "heading", "num", "formula", "blockContainer"}
SKIP = {"authorialNote", "eol", "eop"}
LONE_NUM_RE = re.compile(r"^[\w\-]{1,10}[.)]$")
BLANK_LINE_RE = re.compile(r"\n[ \t\xa0]*\n")
MONTHS = "gennaio febbraio marzo aprile maggio giugno luglio agosto settembre ottobre novembre dicembre".split()
HIER = {"book", "part", "title", "chapter", "section", "subsection"}


def _local(el) -> str:
    from lxml import etree
    return etree.QName(el).localname if isinstance(el.tag, str) else ""


class Scraper(BaseScraper):
    jurisdiction, source, doc_type = COUNTRY, "normattiva", "legge"

    def discover(self, ids: list[str] | None = None, year: int | None = None, **_) -> Iterable[dict]:
        if ids:
            for i in ids:
                if not ID_RE.match(i):
                    raise ValueError(f"expected an id like legge:2015-12-28;208, got {i!r}")
                yield {"id": i}
            return
        if year is None:
            raise ValueError("italy needs --years or --ids")
        for denom, urn_type in TYPES.items():
            page = 1
            while True:
                data = self.fetcher.post(SEARCH, json={
                    "denominazioneAtto": denom, "annoProvvedimento": str(year), "orderType": "vecchio",
                    "paginazione": {"paginaCorrente": page, "numeroElementiPerPagina": 100}}).json()
                for a in data.get("listaAtti") or []:
                    if a.get("denominazioneAtto") != denom:
                        continue
                    m = re.match(r"\d+\w*", a.get("numeroAttoAlfanumerico") or "")   # "1 (Raccolta 2026)" -> 1
                    num = m.group(0) if m else a.get("numeroProvvedimento")
                    yield {"id": f"{urn_type}:{a['dataEmanazione'][:10]};{num}", "meta": a}
                if page >= int(data.get("numeroPagine") or 0):
                    break
                page += 1

    def fetch(self, ref: dict) -> tuple[Any, str]:
        page = self.fetcher.get(PAGE.format(urn=ref["id"]), use_cache=False).text
        m = AKN_LINK_RE.search(page)
        if not m:
            raise SkipDocument("no AKN export on the act page")
        resp = self.fetcher.get(EXPORT + htmllib.unescape(m.group(1)), use_cache=False)
        if not resp.content.lstrip().startswith(b"<?xml"):
            raise ValueError("AKN export returned an error page")
        return resp.content, "xml"

    def parse(self, ref: dict, raw: Any) -> LegalDocument:
        from lxml import etree
        root = etree.fromstring(raw, etree.XMLParser(recover=True, huge_tree=True))
        if root is None:
            raise SkipDocument("empty XML")
        act = root[0]
        if "ORIGINAL" not in " ".join(a.get("value", "") for a in act.iter("{*}FRBRalias")):
            raise ValueError("export is not the original version")
        provisions: list[dict[str, str]] = []
        pre = [ln for f in _children(act, "preamble") for ln in _lines(f)]
        if pre:
            provisions.append({"label": "Preamble", "heading": "", "text": "\n".join(pre)})
        body = next(iter(_children(act, "body")), None)
        if body is not None:
            for art in body.iter("{*}article"):
                provisions += _article(art)
        urn_type, date, num = ID_RE.match(ref["id"]).groups()
        meta = ref.get("meta") or {}
        title = _eli(act, "eli:title") or (meta.get("titoloAtto") or "").strip("[] ")
        title = TITLE_CODE_RE.sub("", _norm(title))
        treaty = urn_type == "legge" and RATIFICATION_RE.match(title)
        seen: dict[str, int] = {}
        for att in act.iter("{*}attachment"):
            doc = next((c for c in att if _local(c) == "doc"), None)
            if doc is None:
                continue
            label = _norm(doc.get("name") or "Allegato")
            seen[label] = seen.get(label, 0) + 1
            if seen[label] > 1:
                label = f"{label} [{seen[label]}]"
            main_body = next((c for c in doc if _local(c) == "mainBody"), doc)
            text = "\n".join(_lines(main_body))
            if text:
                provisions.append({"label": f"Treaty: {label}" if treaty else label, "heading": "", "text": text})
        if not any(p["label"].startswith("Art.") for p in provisions):
            raise SkipDocument("no articles")
        return LegalDocument(
            jurisdiction=self.jurisdiction, source=self.source, doc_type=urn_type.replace(".", "-"),
            identifier=ref["id"], title=title,
            citation=_norm(meta.get("descrizioneAtto", "")) or _citation(urn_type, date, num),
            date=date, language="it", url=PAGE.format(urn=ref["id"]),
            text="\n\n".join(f"{p['label']} {p['heading']}".strip() + "\n" + p["text"] for p in provisions),
            provisions=provisions,
            metadata={"urn": f"urn:nir:stato:{ref['id']}", "eli": _eli_uri(act),
                      "redaction_code": _eli(act, "eli:id_local") or meta.get("codiceRedazionale", ""),
                      "gu_date": meta.get("dataGU", ""), "gu_number": meta.get("numeroGU", ""),
                      "gu_supplement": meta.get("numeroSupplemento", "")})


def _article(art) -> list[dict[str, str]]:
    label, heading = "", ""
    for c in art:
        tag = _local(c)
        if tag == "num" and not label:
            n = _norm("".join(c.itertext()))
            m = ART_NUM_RE.match(n)
            label = f"Art. {m.group(1) if m else n.rstrip('.')}"
        elif tag == "heading" and not heading:
            heading = _norm("".join(c.itertext())).strip("() ")
    label = label or "Art. [?]"
    part = " > ".join(_norm("".join(h.itertext())) for a in reversed(list(art.iterancestors()))
                      if _local(a) in HIER for h in a if _local(h) in ("num", "heading"))
    out: list[dict[str, str]] = []
    paras = [c for c in art if _local(c) == "paragraph"]
    if not paras:
        rest = [ln for c in art if _local(c) not in ("num", "heading") for ln in _lines(c)]
        if rest:
            out.append({"label": label, "heading": heading, "part": part, "text": "\n".join(rest)})
        return out
    for k, p in enumerate(paras, 1):
        num = next((_norm("".join(c.itertext())) for c in p if _local(c) == "num"), "")
        num = num.rstrip(".") or (str(k) if len(paras) > 1 else "")
        lines = [ln for c in p if _local(c) != "num" for ln in _lines(c)]
        if lines:
            out.append({"label": f"{label}({num})" if num else label, "heading": heading, "part": part,
                        "text": "\n".join(lines)})
    return out


def _lines(el) -> list[str]:
    """Element -> text lines: one per paragraph / list item / table row, footnotes dropped."""
    lines: list[str] = []
    buf: list[str] = []
    pending = [""]

    def flush():
        # attachments are often pre-formatted Gazzetta text: blank line = new paragraph
        chunks = [_norm(c) for c in BLANK_LINE_RE.split("".join(buf))]
        buf.clear()
        for line in chunks:
            if not line:
                continue
            if LONE_NUM_RE.match(line):
                pending[0] += line + " "
                continue
            lines.append(pending[0] + line)
            pending[0] = ""

    def walk(e, top=False):
        tag = _local(e)
        if not tag or tag in SKIP:
            if not top:
                buf.append(e.tail or "")
            return
        block = tag in BLOCK
        if block:
            flush()
        buf.append(e.text or "")
        for c in e:
            walk(c)
        if tag in ("td", "th"):
            buf.append(" ")
        if block:
            flush()
        if not top:
            buf.append(e.tail or "")

    walk(el, top=True)
    flush()
    if pending[0].strip():
        lines.append(pending[0].strip())
    return lines


def _citation(urn_type: str, date: str, num: str) -> str:
    y, m, d = (int(x) for x in date.split("-"))
    return f"{CITATION[urn_type].upper()} {d} {MONTHS[m - 1]} {y}, n. {num}"


def _children(act, name: str) -> list:
    return [c for c in act if _local(c) == name]


def _eli(act, prop: str) -> str:
    for el in act.iter("{*}span"):
        if el.get("property") == prop and el.get("content"):
            return el.get("content")
    return ""


def _eli_uri(act) -> str:
    for el in act.iter("{*}FRBRalias"):
        if el.get("value", "").startswith("eli/"):
            return "https://www.normattiva.it/" + el.get("value")
    return ""


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("\xa0", " ")).strip()


# %% [markdown]
# ## 2. From provisions to sections and units

# %%
ARTICLE_COMMA = re.compile(r"^(Art\. [^()]+?)(\(.*)?$")      # "Art. 5(2)" -> "Art. 5"


def section_key(label: str) -> tuple[str, str]:
    if label.startswith("Treaty: "):
        return label, "treaty"   # the treaty printed after a ratification law: not the law's own sections
    m = ARTICLE_COMMA.match(label)
    return (m.group(1), "section") if m else (label, "annex")    # Allegato / Tabella / Elenco


EXECUTIVE_DOC_TYPES = {"decreto-legge", "decreto-legislativo"}
# conversion laws: keep what the converted decree-law is about
# "Conversione in legge, con modificazioni, del decreto-legge 4 luglio 2006, n. 223, recante disposizioni ..." ->
# "disposizioni ..."
TITLE_DESIGNATION = re.compile(r"^Conversione in legge,?(?: con modificazioni,)? del decreto-legge \d{1,2}\S* \w+ \d{4},"
                               r" n\. \d+\w*,\s*(?:recante\s+)?", re.I)
# a conversion annex is cut at each "All'articolo N" and at article headings "Art. N" / "Articolo N"
UNIT_SPLIT = ("annex", re.compile(r"(?:(?<=[.;:»\"\n] )|(?<=\n)|^)(?=All['’]articolo \d+[\w-]*\s*[,:]?)"
                                  r"|^(?=\s*Art(?:icolo|\.)\s*\d+[\w-]*\b)", re.M))

# %%
if __name__ == "__main__":
    main(sys.modules[__name__])
