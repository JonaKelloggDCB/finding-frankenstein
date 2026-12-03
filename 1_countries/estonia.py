# %% [markdown]
# # Estonia: Acts in their original published text (Riigi Teataja)
#
# **Drafting convention.** An Act (seadus) runs in sections ("§ 1."), each with a heading, divided into
# subsections (lõige) and points (punkt); chapters (peatükk) and divisions (jagu) group them. An amending Act
# amends several Acts in turn, one § per amended Act ("§ 1. Riigilõivuseaduse muutmine"), whose lead-in
# ("... tehakse järgmised muudatused:") is followed by numbered changes quoting the new wording in «...».
#
# **Parsing rules.** The text used is the original published text (algtekst, as enacted in Riigi Teataja I).
# Two XML forms exist:
# * structured, from about 2010: each <paragrahv> is a section, with its number and heading; its subsections
#   and points are one line each; chapter headings go into `part`;
# * older Acts, migrated as HTML: a section starts at a bold "§ N." outside «quotation marks» (quoted text is
#   the wording inserted into another Act). A short amending Act with no § at all is one unnumbered section.
#
# **Metadata.** id: Riigi Teataja's global id (110025). title: the Act's title. date: the date of the Act
# (aktikuupäev). citation: the RT reference ("RT I 2023, 5"). doc_type: seadus. Kept in `metadata`: text type
# and publication date. The list has no year filter: one pass collects all Acts issued by the Riigikogu (about
# 5,000, mostly 2002 on).

# %%
import re
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.build import main  # noqa: E402
from common.download import BaseScraper, LegalDocument, SkipDocument  # noqa: E402

COUNTRY, LANGUAGE = "estonia", "et"
SETTINGS = {"base_url": "https://www.riigiteataja.ee/", "min_interval_seconds": 1.0}

# %% [markdown]
# ## 1. Download and parse

# %%
LIST = "https://www.riigiteataja.ee/api/oigusakt_otsing/1/otsi"
XML = "https://www.riigiteataja.ee/public-api/api/v1/akt/{id}/blob-xml"
SITE = "https://www.riigiteataja.ee/akt/{id}"
PARA_RE = re.compile(r"^§\s*(\d+\s*\w{0,3})\s*\.\s*(.*)$", re.S)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("\xa0", " ")).strip()


def _local(el) -> str:
    from lxml import etree
    return etree.QName(el).localname if isinstance(el.tag, str) else ""


class Scraper(BaseScraper):
    jurisdiction, source, doc_type = COUNTRY, "riigiteataja", "seadus"

    def discover(self, ids: list[str] | None = None, year: int | None = None, **_) -> Iterable[dict]:
        if ids:
            for i in ids:
                yield {"id": str(i)}
            return
        page = 1
        while True:
            data = self.fetcher.get(LIST, params={"leht": page, "limiit": 500, "valjaandja": "Riigikogu",
                                                  "tekst": "algtekst"}, use_cache=False).json()
            acts = data.get("aktid") or []
            for a in acts:
                # algtekst: as published; algtekst-terviktekst: an original never amended (also as enacted)
                if a.get("liik") != "seadus" or a.get("tekst") not in ("algtekst", "algtekst-terviktekst"):
                    continue
                if year and (a.get("kehtivus") or {}).get("algus", "")[:4] not in (str(year), str(year + 1)):
                    continue   # rough pre-filter on entry into force; the act's own date comes from the XML
                yield {"id": str(a["globaalID"]), "meta": a}
            if len(acts) < 500:
                break
            page += 1

    def fetch(self, ref: dict) -> tuple[Any, str]:
        return self.fetcher.get(XML.format(id=ref["id"])).content, "xml"

    def parse(self, ref: dict, raw: Any) -> LegalDocument:
        from lxml import etree
        root = etree.fromstring(raw, etree.XMLParser(recover=True, huge_tree=True))
        if root is None:
            raise SkipDocument("empty XML")
        meta = {(_local(e)): (e.text or "").strip() for e in root.iter() if _local(e) and len(e) == 0}
        if meta.get("dokumentLiik") != "seadus":
            raise SkipDocument(f"not an Act: {meta.get('dokumentLiik')}")
        sisu = next((e for e in root.iter() if _local(e) == "sisu"), None)
        if sisu is None:
            raise SkipDocument("no body")
        provisions = _structured(sisu) if any(_local(e) == "paragrahv" for e in sisu.iter()) else _legacy(sisu)
        if not any(p["label"].startswith(("§", "Text")) for p in provisions):
            raise SkipDocument("no sections")
        title = _norm(" ".join(e.text or "" for e in root.iter() if _local(e) == "pealkiri")[:500])
        rt = " ".join(x for x in (meta.get("RTosa"), meta.get("avaldamineKuupaev", "")[:4],
                                  meta.get("RTnr"), meta.get("RTartikkel")) if x)
        return LegalDocument(
            jurisdiction=self.jurisdiction, source=self.source, doc_type="seadus",
            identifier=ref["id"], title=title, citation=rt or ref["id"], date=meta.get("aktikuupaev", "")[:10],
            language="et", url=SITE.format(id=ref["id"]),
            text="\n\n".join(f"{p['label']} {p['heading']}".strip() + "\n" + p["text"] for p in provisions),
            provisions=provisions,
            metadata={"text_type": meta.get("tekstiliik", ""), "published": meta.get("avaldamineKuupaev", "")[:10],
                      "rt": rt})


def _structured(sisu) -> list[dict[str, str]]:
    out = []
    for para in (e for e in sisu.iter() if _local(e) == "paragrahv"):
        if any(_local(a) == "paragrahv" for a in para.iterancestors()):
            continue
        nr = next((_norm(c.text) for c in para if _local(c) == "paragrahvNr"), "")
        head = next((_norm("".join(c.itertext())) for c in para if _local(c) == "paragrahvPealkiri"), "")
        part = " > ".join(_norm("".join(h.itertext())) for a in reversed(list(para.iterancestors()))
                          if _local(a) in ("osa", "peatykk", "jagu", "jaotis")
                          for h in a if _local(h).endswith("Pealkiri"))
        lines = []
        for unit in para.iter():
            if _local(unit) not in ("loige", "alampunkt", "punkt"):
                continue
            num = next((_norm("".join(c.itertext())) for c in unit if _local(c) == "kuvatavNr"), "")
            text = _bodies_text(unit)
            if text:
                lines.append(f"{num} {text}".strip())
        if not lines:   # a § with its text directly under it
            if text := _bodies_text(para):
                lines.append(text)
        if lines:
            out.append({"label": f"§ {nr}" if nr else "§ [?]", "heading": head, "part": part, "text": "\n".join(lines)})
    return out


def _bodies_text(unit) -> str:
    """All <sisuTekst> children: an amending § has its lead-in ("… tehakse järgmised muudatused:") in the first
    and the amendment points in the next."""
    return _norm(" ".join(_body_text(c) for c in unit if _local(c) == "sisuTekst"))


def _body_text(body) -> str:
    from lxml import html as lhtml
    parts = []
    for e in body.iter():
        name = _local(e)
        if name == "tavatekst":
            parts.append("".join(e.itertext()))
        elif name == "HTMLKonteiner":
            parts.append(" ".join(lhtml.fromstring(f"<div>{e.text or ''}</div>").itertext()))
    return _norm(" ".join(parts))


def _legacy(sisu) -> list[dict[str, str]]:
    """Body migrated as HTML: one block per <p>, sections at a bold "§ N." outside «...»."""
    from lxml import html as lhtml
    html = "".join((e.text or "") for e in sisu.iter() if _local(e) == "HTMLKonteiner")
    if not html.strip():
        return []
    doc = lhtml.fromstring(f"<div>{html}</div>")
    out, label, heading, lines, depth = [], "Preamble", "", [], 0

    def flush():
        if lines:
            out.append({"label": label, "heading": heading, "text": "\n".join(lines)})
        lines.clear()

    for p in doc.iter("p"):
        if p.xpath("ancestor::table"):
            continue
        t = _norm(p.text_content())
        if not t:
            continue
        m = PARA_RE.match(t)
        strong = p.xpath(".//b | .//strong")      # older texts use <strong>
        bold = bool(strong) and _norm(strong[0].text_content()).startswith("§")
        if m and bold and depth == 0:
            flush()
            label, heading = f"§ {m.group(1).replace(' ', '')}", m.group(2)
        else:
            lines.append(t)
        depth = max(0, depth + t.count("«") - t.count("»"))
    flush()
    if out and all(p["label"] == "Preamble" for p in out):
        out[-1]["label"] = "Text"   # short amending Act with no § at all: one unnumbered section
    return out


# %% [markdown]
# ## 2. From provisions to sections and units
# Every § is a section. Estonian titles carry no designation to strip ("Riigilõivuseaduse muutmise seadus").

# %%
def section_key(label: str) -> tuple[str, str]:
    return label, "section"


# %%
if __name__ == "__main__":
    main(sys.modules[__name__])
