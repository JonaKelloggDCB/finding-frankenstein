# %% [markdown]
# # Austria: federal laws as promulgated in the Bundesgesetzblatt I (RIS open data)
#
# **Drafting convention.** A new federal law is a run of paragraphs ("§ 1.", "§ 2.", ...). A law that changes
# several laws at once (a Sammelgesetz) is divided into Artikel, one per law it amends ("Artikel 1  Änderung des
# Einkommensteuergesetzes 1988"), each opening with "Das ... wird wie folgt geändert:" and then numbered
# amendment instructions ("1. § 5 Abs. 3 lautet:"), followed by the new wording in quotation marks („...").
# A law that amends a single act has only the numbered instructions.
#
# **Parsing rules.** The RIS XML is a flat run of headings (<ueberschrift>) and paragraphs (<absatz>), each with
# a `typ`. Sections are taken in this order of preference:
# * "Artikel N" headings, when the law has any (omnibus laws: one unit per amended law);
# * otherwise "§ N." paragraphs (a new law);
# * otherwise the numbered amendment instructions (typ novao...: "Z 1", "Z 2", ...).
# Quoted text („...) is the wording being inserted and stays with the unit that inserts it. Lists, tables and
# table-of-contents entries belong to the unit before them. The signature block ends the law.
#
# **Metadata.** id: the RIS document id (BGBLA_2023_I_152). title: the official title (its BGBl. number
# removed). date: the issue date of the Bundesgesetzblatt. citation: "BGBl. I Nr. 152/2023". doc_type:
# bundesgesetz or bundesverfassungsgesetz. Kept in `metadata`: short title, dates of the Nationalrat and
# Bundesrat votes, the government bill or initiative behind the law, CELEX numbers of EU acts it transposes.
# Collected: 2004 on (the authentic electronic BGBl starts in 2004).

# %%
import re
import sys
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.build import main  # noqa: E402
from common.download import BaseScraper, LegalDocument, SkipDocument  # noqa: E402

COUNTRY, LANGUAGE = "austria", "de"
SETTINGS = {"base_url": "https://data.bka.gv.at/ris/api/v2.6/", "min_interval_seconds": 1.0}

# %% [markdown]
# ## 1. Download and parse
# The RIS search API lists a year's Bundesgesetzblatt I documents; each law is one XML file.

# %%
API = "https://data.bka.gv.at/ris/api/v2.6/Bundesrecht"
DOC = "https://ogd.ris.bka.gv.at/Dokumente/BgblAuth/{id}/{id}.xml"
TYPES = ("Bundesgesetz", "Bundesverfassungsgesetz")
ART_RE = re.compile(r"^Artikel\s+(\d+[a-z]?|[IVXLC]+)$")
PARA_RE = re.compile(r"^(§\s*\d+[a-z]?)\.\s*(.*)$")
NOVA_RE = re.compile(r"^(\d+[a-z]?)\.\s+(.*)$")
# promkleinlsatz is kept: besides "Der Nationalrat hat beschlossen:" (preamble) it is the per-Artikel lead-in of
# omnibus laws ("Das X, BGBl. Nr. …, wird wie folgt geändert:")
SKIP_TYPES = {"kz", "fz", "bdgesblatt", "repoesterr", "kurztitel", "titel", "erltext"}
QUOTE = ("„", "\"")
BLOCK_TAGS = ("liste", "table", "inhaltsvz")


class Scraper(BaseScraper):
    jurisdiction, source, doc_type = COUNTRY, "ris", "bundesgesetz"

    def discover(self, ids: list[str] | None = None, year: int | None = None, **_) -> Iterable[dict]:
        if ids:
            for i in ids:
                yield {"id": i, "url": DOC.format(id=i)}
            return
        year = year or date.today().year
        page = 1
        while True:
            data = self.fetcher.get(API, params={
                "Applikation": "BgblAuth", "Teil": "1",
                "Kundmachungsdatum.Von": f"{year}-01-01", "Kundmachungsdatum.Bis": f"{year}-12-31",
                "Seitennummer": page, "DokumenteProSeite": "OneHundred"}, use_cache=False).json()
            res = data["OgdSearchResult"].get("OgdDocumentResults") or {}
            refs = res.get("OgdDocumentReference") or []
            refs = refs if isinstance(refs, list) else [refs]
            for r in refs:
                meta = r["Data"]["Metadaten"]
                auth = meta.get("Bundesrecht", {}).get("BgblAuth", {})
                if auth.get("Typ") not in TYPES or auth.get("Teil") != "Teil1":
                    continue
                did = meta["Technisch"]["ID"]
                yield {"id": did, "url": DOC.format(id=did), "meta": meta.get("Bundesrecht", {})}
            hits = int(res.get("Hits", {}).get("#text", 0)) if res else 0
            if not refs or page * 100 >= hits:
                break
            page += 1

    def fetch(self, ref: dict) -> tuple[Any, str]:
        return self.fetcher.get(ref["url"]).content, "xml"

    def parse(self, ref: dict, raw: Any) -> LegalDocument:
        from lxml import etree
        root = etree.fromstring(raw, etree.XMLParser(recover=True, huge_tree=True))
        if root is None:
            raise SkipDocument("empty XML")
        blocks = []   # (tag, typ, text)
        for el in root.iter("{*}ueberschrift", "{*}absatz", "{*}unterschrift", *(f"{{*}}{t}" for t in BLOCK_TAGS)):
            tag = etree.QName(el).localname
            if tag == "unterschrift":
                break
            if any(etree.QName(a).localname in ("absatz", "ueberschrift", *BLOCK_TAGS) for a in el.iterancestors()):
                continue
            typ = el.get("typ", "")
            # list items, tables and table-of-contents entries sit beside <absatz>, not inside it; they belong to
            # whatever unit precedes them (e.g. "(1) … :" followed by Z 1, Z 2 …)
            text = _norm((" " if tag in BLOCK_TAGS else "").join(el.itertext()))
            if typ in SKIP_TYPES or not text or typ.startswith("tab") and not text.strip():
                continue
            blocks.append((tag, typ, text))

        title = _norm(_first(root, "titel") or ref.get("meta", {}).get("Titel", ""))
        title = re.sub(r"^\d+\.\s*", "", title)
        quoted = lambda t: t.startswith(QUOTE)  # noqa: E731
        has_art = any(tag == "ueberschrift" and ART_RE.match(t) for tag, _, t in blocks)
        has_para = not has_art and any(PARA_RE.match(t) for tag, _, t in blocks if tag == "absatz")
        provisions: list[dict[str, str]] = []
        label, heading, lines, expect_heading = "Preamble", "", [], False

        def flush():
            body = "\n".join(lines)
            if body:
                provisions.append({"label": label, "heading": heading, "text": body})
            lines.clear()

        for tag, typ, text in blocks:
            if has_art and tag == "ueberschrift" and ART_RE.match(text):
                flush()
                label, heading, expect_heading = f"Art. {ART_RE.match(text).group(1)}", "", True
                continue
            if expect_heading and tag == "ueberschrift" and not quoted(text):
                heading, expect_heading = text, False
                continue
            expect_heading = False
            if has_para and tag == "absatz" and not quoted(text) and PARA_RE.match(text):
                flush()
                m = PARA_RE.match(text)
                label, heading = m.group(1), ""
                text = m.group(2)
            elif (not has_art and not has_para and typ.startswith("novao") and not quoted(text)
                  and NOVA_RE.match(text)):
                flush()
                label, heading = f"Z {NOVA_RE.match(text).group(1)}", ""
            elif tag == "ueberschrift" and not quoted(text) and has_para:
                if not lines:
                    heading = text   # heading above a §
                continue
            if label == "Preamble" and (typ.startswith("tab") or tag == "ueberschrift"):
                continue   # table of contents and banners before the first section
            if text:
                lines.append(text)
        flush()
        if not any(p["label"] != "Preamble" for p in provisions):
            raise SkipDocument("no sections")

        meta = ref.get("meta", {})
        auth = meta.get("BgblAuth", {})
        m = re.match(r"BGBLA_(\d{4})_I_(\d+)", ref["id"])
        return LegalDocument(
            jurisdiction=self.jurisdiction, source=self.source,
            doc_type=(auth.get("Typ") or "Bundesgesetz").lower(),
            identifier=ref["id"], title=title or meta.get("Kurztitel", ""),
            citation=auth.get("Bgblnummer") or (f"BGBl. I Nr. {m.group(2)}/{m.group(1)}" if m else ref["id"]),
            date=auth.get("Ausgabedatum", ""), language="de",
            url=meta.get("Eli") or f"https://www.ris.bka.gv.at/Dokumente/BgblAuth/{ref['id']}/{ref['id']}.html",
            text="\n\n".join(f"{p['label']} {p['heading']}".strip() + "\n" + p["text"] for p in provisions),
            provisions=provisions,
            metadata={"short_title": meta.get("Kurztitel", ""),
                      "date_nationalrat": auth.get("DatumNationalrat", ""),
                      "date_bundesrat": auth.get("DatumBundesrat", ""),
                      "initiative": _items(auth.get("Initiativantrag")),
                      "government_bill": _items(auth.get("Regierungsvorlage")),
                      "celex": _items(auth.get("CelexNummer")),
                      "legislative_period": auth.get("Gesetzgebungsperiode", "")})


def _first(root, typ: str) -> str:
    for el in root.iter("{*}ueberschrift"):
        if el.get("typ") == typ:
            return "".join(el.itertext())
    return ""


def _items(x) -> str:
    if not x:
        return ""
    item = x.get("item") if isinstance(x, dict) else x
    return ", ".join(item) if isinstance(item, list) else str(item)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


# %% [markdown]
# ## 2. From provisions to sections and units
# Every provision ("Art. 3", "§ 5", "Z 12") is a section; "Anhang" is an annex (shared rule).

# %%
def section_key(label: str) -> tuple[str, str]:
    return label, "section"


# "Bundesgesetz, mit dem das X-Gesetz geändert wird" -> "das X-Gesetz geändert wird"
TITLE_DESIGNATION = re.compile(r"^\d*\.?\s*Bundes(?:verfassungs)?gesetz,?\s*(?:mit dem\s+)?", re.I)
# "Bundesgesetz, mit dem X erlassen und Y geändert wird" enacts a new law, even though it also amends
NEW_IF_TITLE = re.compile(r"\berlassen\b", re.I)

# %%
if __name__ == "__main__":
    main(sys.modules[__name__])
