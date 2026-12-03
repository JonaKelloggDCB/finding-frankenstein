# %% [markdown]
# # Norway: Acts as published in Norsk Lovtidend, avd. I (Lovdata open data)
#
# **Drafting convention.** A new Act runs in sections ("§ 1", "§ 2", ...), each with a title, often in chapters.
# An amending Act ("Lov om endringer i ...") has no sections of its own: it is divided into Roman-numbered parts
# (I, II, III, ...), each amending one Act and quoting the sections it inserts or rewrites; the last part usually
# sets the commencement.
#
# **Parsing rules.** Lovdata publishes the gazette as yearly archives of HTML-in-XML files: "nl-*" files are Acts
# (lover), "sf-*" regulations (forskrifter, skipped).
# * For a new Act, a section is each § (article.legalArticle), with its title as heading.
# * For an amending Act, the sections are its top-level Roman-numeral parts ("Del I", "Del II", ...), each
#   keeping the paragraphs it quotes.
# * Text is one line per paragraph or list item, each with only its own text, so a lead-in that wraps a nested
#   list ("§ 12 ... skal lyde: ...") is kept; headings are dropped from the text.
#
# **Metadata.** id: "lov-2026-02-06-3" (date and number). title: the Act's title. date: date of the Act.
# citation: "LOV-2026-02-06-3". doc_type: endringslov (title "Lov om endring...") or lov, which makes the law
# "amending". Kept in `metadata`: ministry, short title, legislative history (proposition and recommendation),
# Acts it amends. Collected: 2001 on (the archives start in 2001). Licence: NLOD 2.0.

# %%
import re
import sys
import tarfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.build import main  # noqa: E402
from common.download import DATA, BaseScraper, LegalDocument, SkipDocument  # noqa: E402

COUNTRY, LANGUAGE = "norway", "no"
SETTINGS = {"base_url": "https://api.lovdata.no/", "min_interval_seconds": 1.0}
BULK_DIR = DATA / "bulk" / "lovdata"     # lovtidend-avd1-<years>.tar.bz2, downloaded if missing

# %% [markdown]
# ## 1. Download and parse

# %%
LIST = "https://api.lovdata.no/v1/publicData/list"
GET = "https://api.lovdata.no/v1/publicData/get/{}"
LEGACY_RE = re.compile(r"LOV-(\d{4})-(\d{2})-(\d{2})-(\d+)")


class Scraper(BaseScraper):
    jurisdiction, source, doc_type = COUNTRY, "lovdata", "lov"
    bulk_dir = BULK_DIR

    def discover(self, ids: list[str] | None = None, year: int | None = None, **_) -> Iterable[dict]:
        self._download_missing()
        wanted = {i.replace("lov/", "") for i in ids or []}
        for archive in sorted(self.bulk_dir.glob("lovtidend-avd1-*.tar.bz2")):
            with tarfile.open(archive, "r:bz2") as tar:
                for member in tar:
                    name = member.name.rsplit("/", 1)[-1]
                    if not (member.isfile() and name.startswith("nl-") and name.endswith(".xml")):
                        continue
                    if year and not name.startswith(f"nl-{year}"):
                        continue
                    payload = tar.extractfile(member).read()
                    if wanted:
                        m = LEGACY_RE.search(payload[:3000].decode("utf-8", "replace"))
                        if not m or f"{m.group(1)}-{m.group(2)}-{m.group(3)}-{m.group(4)}" not in wanted:
                            continue
                    yield {"id": name[:-4], "payload": payload}

    def _download_missing(self) -> None:
        self.bulk_dir.mkdir(parents=True, exist_ok=True)
        try:
            files = self.fetcher.get(LIST, use_cache=False).json()
        except Exception:   # noqa: BLE001 - offline: use whatever archives are on disk
            return
        for f in files:
            name = f["filename"]
            if not name.startswith("lovtidend-avd1-"):
                continue
            path = self.bulk_dir / name
            if path.exists() and path.stat().st_size == int(f.get("sizeBytes", 0)):
                continue
            path.write_bytes(self.fetcher.get(GET.format(name), use_cache=False).content)

    def fetch(self, ref: dict) -> tuple[Any, str]:
        return ref["payload"], "xml"

    def parse(self, ref: dict, raw: Any) -> LegalDocument:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(raw, "lxml")
        head = soup.find("header", class_="documentHeader")
        main_el = soup.find("main")
        if head is None or main_el is None:
            raise SkipDocument("no document body")

        def dd(cls: str) -> str:
            el = head.find("dd", class_=cls)
            return el.get_text(" ", strip=True) if el else ""

        legacy = LEGACY_RE.search(dd("legacyID"))
        if not legacy:
            raise SkipDocument("not an Act")
        y, mo, d, n = legacy.groups()
        title = dd("title") or (soup.title.get_text(strip=True) if soup.title else "")
        provisions: list[dict[str, str]] = []
        paragraphs = list(main_el.find_all("article", class_="legalArticle"))
        if paragraphs:
            for art in paragraphs:
                value = art.find(class_="legalArticleValue")
                label = value.get_text(" ", strip=True) if value else art.get("data-name", "§")
                heading = art.find(class_="legalArticleTitle")
                provisions.append({"label": label.strip(), "heading": heading.get_text(" ", strip=True) if heading else "",
                                   "text": _lines(art)})
        else:      # amending Act: its Roman-numeral parts are the sections
            for k, sec in enumerate(main_el.find_all("section", recursive=False), 1):
                h = sec.find(["h2", "h3"])
                label = h.get_text(" ", strip=True) if h else str(k)
                provisions.append({"label": f"Del {label}"[:40], "heading": "", "text": _lines(sec)})
        provisions = [p for p in provisions if p["text"]]
        if not provisions:
            raise SkipDocument("no text")
        return LegalDocument(
            jurisdiction=self.jurisdiction, source=self.source,
            doc_type="endringslov" if re.match(r"Lov om endring", title, re.I) else "lov",
            identifier=f"lov-{y}-{mo}-{d}-{n}", title=title, citation=f"LOV-{y}-{mo}-{d}-{n}", date=f"{y}-{mo}-{d}",
            language="no", url=f"https://lovdata.no/dokument/LTI/lov/{y}-{mo}-{d}-{n}",
            text="\n\n".join(f"{p['label']} {p['heading']}".strip() + "\n" + p["text"] for p in provisions),
            provisions=provisions,
            metadata={"ministry": dd("ministry"), "short_title": dd("titleShort"),
                      "legislative_history": dd("miscInformation"), "amends": dd("changesToDocuments")})


def _lines(unit) -> str:
    """One line per <article> block (paragraph, list item), each with only its own text, so a lead-in that wraps a
    nested list ("§ 12 … skal lyde: <ul>…") is kept; headers skipped."""
    for h in unit.find_all(["h2", "h3", "h4"]):
        h.extract()
    blocks = unit.find_all("article") or [unit]
    out = []
    for b in blocks:
        own = [t for t in b.find_all(string=True)
               if (t.find_parent("article") or unit) is b or (b is unit and not t.find_parent("article"))]
        text = re.sub(r"\s+", " ", " ".join(own)).strip()
        if text:
            out.append(text)
    return "\n".join(out)


# %% [markdown]
# ## 2. From provisions to sections and units

# %%
def section_key(label: str) -> tuple[str, str]:
    return label, "section"


AMENDING_DOC_TYPES = {"endringslov"}
# "Lov 6. februar 2026 nr. 3 om endringer i ..." -> "om endringer i ..."
TITLE_DESIGNATION = re.compile(r"^lov(?:\s+\d{1,2}\.\s*\w+\s+\d{4})?(?:\s+nr\.?\s*\d+)?\s*", re.I)

# %%
if __name__ == "__main__":
    main(sys.modules[__name__])
