# %% [markdown]
# # Spain: state laws as published in the Boletín Oficial del Estado (BOE)
#
# **Drafting convention.** A Spanish law opens with a preamble (exposición de motivos), then runs in articles
# ("Artículo 3. Objeto."), grouped in titles and chapters, followed by the additional, transitional, repealing
# and final provisions ("Disposición adicional primera. ..."), which often amend other laws, and annexes (ANEXO).
# The closing formula and the King's and minister's signatures end the text. Royal decree-laws (Real
# Decreto-ley) are government acts with force of law that the Congress must validate within 30 days.
#
# **Parsing rules.** The BOE page is a flat run of paragraphs with a class.
# * A section starts at each class="articulo" paragraph: an article or a disposición; older laws carry no
#   article markup, so "Artículo primero. ..." is recognised in ordinary paragraphs. The text after the number
#   is the heading.
# * Everything before the first article is the preamble; annexes start at class="anexo_num"; structural headings
#   (título, capítulo, sección, libro) are dropped; the signatures end the text.
# * Wording an amending law inserts elsewhere (inside a blockquote) stays with the article that inserts it, and
#   inserted annexes («Anexo III») stay with their section (shared rule).
#
# **Metadata.** id: the BOE id (BOE-A-2023-12203). title: the official title. date: date of the law (from its
# title, "de 28 de junio"). citation: "Ley 11/2023". doc_type: ley, ley_organica or real_decreto_ley. Decree-laws
# are tagged enacted_by "executive", so they are not comparable with acts of a legislature. Kept in `metadata`:
# rank, official number, publication date. Discovery reads each day's BOE summary and keeps Section I items of the
# Jefatura del Estado titled "Ley", "Ley Orgánica" or "Real Decreto-ley" (the consolidated-legislation API lists
# only laws later consolidated). The text comes from the HTML page; the XML endpoint is disallowed by robots.txt.

# %%
import logging
import re
import sys
from collections.abc import Iterable
from datetime import date, timedelta
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.build import main  # noqa: E402
from common.download import BaseScraper, LegalDocument, SkipDocument  # noqa: E402

COUNTRY, LANGUAGE = "spain", "es"
SETTINGS = {"base_url": "https://www.boe.es/", "min_interval_seconds": 1.0}
log = logging.getLogger(__name__)

# %% [markdown]
# ## 1. Download and parse

# %%
SUMARIO = "https://www.boe.es/datosabiertos/api/boe/sumario/{}"
DOC = "https://www.boe.es/diario_boe/txt.php?id={}"
MONTHS = {m: i for i, m in enumerate("enero febrero marzo abril mayo junio julio agosto septiembre "
                                     "octubre noviembre diciembre".split(), 1)}
KINDS = (("Ley Orgánica", "ley_organica"), ("Real Decreto-ley", "real_decreto_ley"), ("Ley", "ley"))
ART_RE = re.compile(r"^((?:Artículo|Art\.)\s+[\w.]+(?:\s+(?:bis|ter|quater))?|"
                    r"Disposici[oó]n\s+(?:adicional|transitoria|derogatoria|final)(?:\s+\w+)?)\.?\s*(.*)$", re.I)
END_CLASSES = {"firma_rey", "firma_ministro", "firma"}


class Scraper(BaseScraper):
    jurisdiction, source, doc_type = COUNTRY, "boe", "ley"

    def discover(self, ids: list[str] | None = None, year: int | None = None, **_) -> Iterable[dict]:
        if ids:
            for i in ids:
                yield {"id": i, "url": DOC.format(i)}
            return
        year = year or date.today().year
        day = date(year, 1, 1)
        while day.year == year and day <= date.today():
            try:
                resp = self.fetcher.get(SUMARIO.format(day.strftime("%Y%m%d")), headers={"Accept": "application/json"})
                data = resp.json().get("data", {})
            except Exception as exc:   # noqa: BLE001
                # 404 = no issue that day (Sundays, holidays). Anything else loses every law published that day.
                if getattr(getattr(exc, "response", None), "status_code", None) != 404:
                    log.warning("BOE sumario %s failed (%s): laws of that day not discovered", day, exc)
                data = {}
            for item in _law_items(data):
                yield {"id": item["identificador"], "url": DOC.format(item["identificador"]),
                       "title": item.get("titulo", ""), "published": day.isoformat()}
            day += timedelta(days=1)

    def fetch(self, ref: dict) -> tuple[Any, str]:
        return self.fetcher.get(ref["url"]).content, "html"

    def parse(self, ref: dict, raw: Any) -> LegalDocument:
        from lxml import etree
        if raw.lstrip()[:5] == b"<?xml":      # stored/legacy XML (xml.php)
            root = etree.fromstring(raw, etree.XMLParser(recover=True, huge_tree=True))
            meta = root.find("metadatos")
            if meta is None:
                raise SkipDocument("no metadata")
            title = _norm(meta.findtext("titulo") or ref.get("title", ""))
            rango = _norm(meta.findtext("rango") or "")
            num = _norm(meta.findtext("numero_oficial") or "")
            d = (meta.findtext("fecha_disposicion") or "").strip()
            signed = f"{d[:4]}-{d[4:6]}-{d[6:8]}" if len(d) == 8 else ""
            published = meta.findtext("fecha_publicacion") or ""
            texto = root.find("texto")
        else:                                  # txt.php HTML
            root = etree.HTML(raw)
            texto = next((el for el in (root.find(".//div[@id='textoxslt']"), root.find(".//div[@id='DOdocText']"))
                          if el is not None), None) if root is not None else None
            head = root.find(".//*[@class='documento-tit']") if root is not None else None
            title = _norm("".join(head.itertext()) if head is not None else ref.get("title", ""))
            title = re.sub(r"\s*Ver texto consolidado\s*$", "", title)
            rango = next((name for name, _ in KINDS if title.startswith(name + " ")), "")
            m = re.search(r"\b(\d+/(\d{4}))\b", title)
            num = m.group(1) if m else ""
            dm = re.search(r"\bde (\d{1,2}) de (\w+)", title)
            signed = (f"{m.group(2)}-{MONTHS[dm.group(2).lower()]:02d}-{int(dm.group(1)):02d}"
                      if m and dm and dm.group(2).lower() in MONTHS else "")
            published = ref.get("published", "")
        doc_type = next((code for name, code in KINDS if rango == name or title.startswith(name)), "ley")
        if texto is None:
            raise SkipDocument("no text")
        provisions: list[dict[str, str]] = []
        label, heading, lines = "Preamble", "", []

        def flush():
            body = "\n".join(ln for ln in lines if ln)
            if body:
                provisions.append({"label": label, "heading": heading, "text": body})
            lines.clear()

        blocks = list(texto.iter("p", "h3", "h4", "h5", "h6"))   # the HTML page uses <h5 class="articulo">
        marked = any(b.get("class") == "articulo" for b in blocks)   # older laws carry no article markup
        for p in blocks:
            cls = p.get("class", "")
            text = _norm("".join(p.itertext()))
            if not text:
                continue
            if cls in END_CLASSES:
                break
            if any(a.tag == "blockquote" for a in p.iterancestors()):
                lines.append(text)   # wording an amending law inserts elsewhere ("Artículo 12. …")
                continue
            m = ART_RE.match(text) if (cls == "articulo" or not marked) else None
            if m:
                flush()
                label, heading = _label(m.group(1)), m.group(2).rstrip(".")
            elif cls == "anexo_num" or (cls.startswith("anexo") and text.upper().startswith("ANEXO")):
                flush()
                label, heading = _norm(text).title(), ""
            elif cls.endswith(("_num", "_tit")) and cls.split("_")[0] in ("titulo", "capitulo", "seccion", "libro"):
                continue   # structural headings
            else:
                lines.append(text)
        flush()
        if not any(p["label"] != "Preamble" for p in provisions):
            raise SkipDocument("no articles")
        return LegalDocument(
            jurisdiction=self.jurisdiction, source=self.source, doc_type=doc_type, identifier=ref["id"], title=title,
            citation=f"{rango} {num}".strip(), date=signed, language="es",
            url=f"https://www.boe.es/diario_boe/txt.php?id={ref['id']}",
            text="\n\n".join(f"{p['label']} {p['heading']}".strip() + "\n" + p["text"] for p in provisions),
            provisions=provisions, metadata={"rango": rango, "numero_oficial": num, "fecha_publicacion": published})


def _law_items(data: dict) -> Iterable[dict]:
    """Section I items from the Jefatura del Estado that are laws or decree-laws."""
    for diario in _list(data.get("sumario", {}).get("diario")):
        for sec in _list(diario.get("seccion")):
            if str(sec.get("codigo")) != "1":
                continue
            for dep in _list(sec.get("departamento")):
                if "JEFATURA DEL ESTADO" not in (dep.get("nombre") or "").upper():
                    continue
                # some days wrap the entries in "texto": departamento > texto > epigrafe/item
                inner = dep.get("texto") if isinstance(dep.get("texto"), dict) else {}
                groups = (_list(dep.get("epigrafe")) or _list(inner.get("epigrafe"))
                          or ([inner] if inner.get("item") else [dep]))
                for ep in groups:
                    for item in _list(ep.get("item")):
                        title = item.get("titulo") or ""
                        if any(title.startswith(name + " ") for name, _ in KINDS):
                            yield item


def _list(x) -> list:
    return x if isinstance(x, list) else ([x] if x else [])


def _label(raw: str) -> str:
    raw = _norm(raw).rstrip(".")
    m = re.match(r"(?:Artículo|Art\.)\s+(.+)$", raw, re.I)
    return f"Art. {m.group(1)}" if m else raw[:1].upper() + raw[1:]


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


# %% [markdown]
# ## 2. From provisions to sections and units

# %%
def section_key(label: str) -> tuple[str, str]:
    return label, ("annex" if label.startswith(("Anexo", "Anejo")) else "section")


EXECUTIVE_DOC_TYPES = {"real_decreto_ley"}
# "Ley 11/2023, de 8 de mayo, de trasposición de ..." -> "de trasposición de ..."
TITLE_DESIGNATION = re.compile(r"^.*?\bde \d{1,2} de \w+(?: de \d{4})?,?\s*", re.I)

# %%
if __name__ == "__main__":
    main(sys.modules[__name__])
