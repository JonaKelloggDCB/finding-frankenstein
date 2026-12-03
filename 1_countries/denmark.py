# %% [markdown]
# # Denmark: Acts as published in Lovtidende A (retsinformation.dk)
#
# **Drafting convention.** A new Act is a run of paragraphs ("§ 1.", "§ 2.", ...), sometimes in chapters with a
# heading over a group of paragraphs. An amending Act is a run of centred paragraphs, each amending one law
# ("§ 1. I lov nr. 623 af 8. juni 2016 ... foretages følgende ændringer:"), followed by numbered changes that
# quote the new wording, and a centred commencement paragraph. Annexes (Bilag) follow the Act.
#
# **Parsing rules.** The LexDania XML marks each unit:
# * a section is a <Paragraf> (new Act) or a centred <AendringCentreretParagraf> (one amended law),
#   <IkraftCentreretParagraf> (commencement) or <CentreretParagraf>;
# * paragraphs quoted inside an amendment (<Aendring...>) belong to the § that inserts them;
# * a group heading (<ParagrafGruppe><Rubrica>) is the heading of the group's first §;
# * annexes (<Bilag>) sit beside the body and become "Bilag N" annexes.
#
# **Metadata.** id: "lta-2023-1799" (Lovtidende A, year, number). title: the Act's title. date: the date of
# signature (DiesSigni). citation: "LOV nr 1799 af 2023-12-28". doc_type: lov (new Act, LOVH) or aendringslov
# (amending Act, LOVC), the source's own classification, which also makes the law "amending". Kept in
# `metadata`: ministry, accession number, EU directives referred to. Collected: 2008 on (Acts before 2008 carry
# metadata only, no text); consolidations (LBK) and orders (BEK) are left out.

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

COUNTRY, LANGUAGE = "denmark", "da"
SETTINGS = {"base_url": "https://www.retsinformation.dk/", "min_interval_seconds": 1.0}

# %% [markdown]
# ## 1. Download and parse
# The search API lists every document of a year; only Acts are kept (LOVH new, LOVC amending).

# %%
BASE = "https://www.retsinformation.dk"
SEARCH = BASE + "/api/documentsearch"
ACT_CODES = {"LOVH": "lov", "LOVC": "aendringslov"}
UNIT_TAGS = {"Paragraf", "AendringCentreretParagraf", "IkraftCentreretParagraf", "CentreretParagraf"}


class Scraper(BaseScraper):
    jurisdiction, source, doc_type = COUNTRY, "retsinformation", "lov"

    def discover(self, ids: list[str] | None = None, year: int | None = None, **_) -> Iterable[dict]:
        if ids:
            for i in ids:
                i = i.strip("/").replace("eli/", "")
                yield {"id": i, "url": f"{BASE}/eli/{i}/xml"}
            return
        year = year or date.today().year
        page, seen = 1, set()
        while True:
            data = self.fetcher.get(SEARCH, params={"yl": year, "yh": year, "o": 40, "ps": 100, "page": page},
                                    use_cache=False).json()
            docs = data.get("documents") or []
            for d in docs:
                code = d.get("documentTypeEliCode")
                link = (d.get("retsinfoLink") or "").strip("/")
                if code not in ACT_CODES or not link.startswith("eli/lta/") or link in seen:
                    continue
                seen.add(link)
                yield {"id": link[4:], "url": f"{BASE}/{link}/xml", "kind": ACT_CODES[code],
                       "ministry": d.get("ressortName", "")}
            if not docs or page >= int(data.get("pageCount") or 0):
                break
            page += 1

    def fetch(self, ref: dict) -> tuple[Any, str]:
        return self.fetcher.get(ref["url"]).content, "xml"

    def parse(self, ref: dict, raw: Any) -> LegalDocument:
        from lxml import etree
        root = etree.fromstring(raw, etree.XMLParser(recover=True, huge_tree=True))
        if root is None or root.find("Meta") is None:
            raise SkipDocument("no LexDania document")
        meta = root.find("Meta")
        doc_type = (meta.findtext("DocumentType") or "")
        # newer XML: "LOV H#..." / "LOV C#..."; older (pre-~2005): "Lov" / "Ændringslov"
        if not (doc_type.upper().startswith("LOV") or doc_type in ("Ændringslov", "Lov")):
            raise SkipDocument(f"not an Act: {doc_type}")
        title = _norm(meta.findtext("DocumentTitle") or "")
        content = root.find("DokumentIndhold")
        if content is None:
            raise SkipDocument("no body")

        provisions: list[dict[str, str]] = []
        for el in content.iter(*UNIT_TAGS):
            if any(a.tag in UNIT_TAGS or a.tag.startswith("Aendring") and a.tag not in UNIT_TAGS
                   for a in el.iterancestors()):
                continue
            label = _norm(el.findtext("Explicatus") or "").rstrip(".")
            heading = ""
            group = el.getparent()
            if group is not None and group.tag == "ParagrafGruppe" and group.find("Rubrica") is not None \
                    and next(group.iter(*UNIT_TAGS), None) is el:
                heading = _norm("".join(group.find("Rubrica").itertext()))
            lines = [_norm("".join(ln.itertext())) for ln in el.iter("Linea")]
            provisions.append({"label": label or f"§ [{len(provisions) + 1}]", "heading": heading,
                               "text": "\n".join(ln for ln in lines if ln)})
        for k, bilag in enumerate(root.iter("Bilag"), 1):      # annexes sit beside <DokumentIndhold>
            lines = [_norm("".join(ln.itertext())) for ln in bilag.iter("Linea")]
            lines = [ln for ln in lines if ln]
            label = lines.pop(0) if lines and re.match(r"^Bilag\b", lines[0]) else f"Bilag {k}"
            provisions.append({"label": label[:40], "heading": "", "text": "\n".join(lines)})
        provisions = [p for p in provisions if p["text"]]
        if not provisions:
            raise SkipDocument("no paragraphs")

        y, n = (ref["id"].split("/")[1:3] + ["", ""])[:2]
        signed = meta.findtext("DiesSigni") or ""
        return LegalDocument(
            jurisdiction=self.jurisdiction, source=self.source,
            doc_type=ref.get("kind") or ("aendringslov" if re.match(r"LOV\s*C|Ændringslov", doc_type) else "lov"),
            identifier=ref["id"].replace("/", "-"), title=title,
            citation=f"LOV nr {meta.findtext('Number') or n} af {signed}", date=signed, language="da",
            url=f"{BASE}/eli/{ref['id']}",
            text="\n\n".join(f"{p['label']} {p['heading']}".strip() + "\n" + p["text"] for p in provisions),
            provisions=provisions,
            metadata={"ministry": ref.get("ministry", ""), "accession": meta.findtext("AccessionNumber") or "",
                      "eu_references": [e.text for e in meta.findall("EuReferences") if e.text]})


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


# %% [markdown]
# ## 2. From provisions to sections and units

# %%
def section_key(label: str) -> tuple[str, str]:
    return label, ("annex" if label.startswith("Bilag") else "section")


AMENDING_DOC_TYPES = {"aendringslov"}
TITLE_DESIGNATION = re.compile(r"^lov\s+(?=om\b)", re.I)      # "Lov om ændring af ..." -> "om ændring af ..."

# %%
if __name__ == "__main__":
    main(sys.modules[__name__])
