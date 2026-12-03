# %% [markdown]
# # Poland: statutes (ustawy) as published in the Dziennik Ustaw (Sejm ELI API)
#
# **Drafting convention.** A Polish statute runs in articles ("Art. 1."), each divided into paragraphs (ust.
# "1."), points (pkt "1)") and letters (lit. "a)"), often grouped in chapters (Rozdział). An amending statute
# amends one law per article ("Art. 1. W ustawie z dnia ... wprowadza się następujące zmiany: 1) art. 5
# otrzymuje brzmienie: „Art. 5. ..."), quoting the new wording; its last articles set transitional rules and
# entry into force. Annexes (Załącznik) follow, often budget tables printed only in the PDF.
#
# **Parsing rules.** The Sejm's HTML marks articles as div.unit_arti with nested units for paragraphs, points
# and letters.
# * Each top-level article is a section "Art. N"; the unit numbers ("1.", "2)", "a)") are kept at the start of
#   their lines.
# * Quoted amending text sits inside .cite-box and stays with the article that inserts it (its own "Art." units
#   are not new sections).
# * A few acts carry article numbers only as text ("Art. 1. W ustawie ..."); those are split on that pattern.
# * Footnotes, glosses, hidden spans and the table of contents are dropped. Annexes are kept, with table rows as
#   "cell | cell" lines; an annex that only points to the PDF ("patrz oryginał") is flagged formal later.
#
# **Metadata.** id: the ELI path ("DU/2020/2419": Dziennik Ustaw, year, position). title: the act's title ("Ustawa
# z dnia 19 listopada 2020 r. o zmianie ustawy ..."). date: announcement date. citation: "Dz.U. 2020 poz. 2419".
# doc_type: ustawa. Kept in `metadata`: ISAP address, promulgation date, status. Collected: 1980 on (HTML before
# about 1980 is a placeholder pointing to the PDF). Consolidated re-publications (tekst jednolity, published as
# an Obwieszczenie) are a different type and are not collected.

# %%
import re
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.build import main  # noqa: E402
from common.download import BaseScraper, LegalDocument, SkipDocument  # noqa: E402

COUNTRY, LANGUAGE = "poland", "pl"
SETTINGS = {"base_url": "https://api.sejm.gov.pl/eli/", "min_interval_seconds": 1.0}

# %% [markdown]
# ## 1. Download and parse

# %%
API = "https://api.sejm.gov.pl/eli/acts/DU/{year}"
TEXT = "https://api.sejm.gov.pl/eli/acts/{eli}/text.html"
SITE = "https://isap.sejm.gov.pl/isap.nsf/DocDetails.xsp?id={address}"
ART_TEXT_RE = re.compile(r"^Art\.\s*(\d+[a-z]*)\.\s*(.*)$", re.S)
DROP_CLASS = ("xHidden", "gloss", "footnote", "toc", "tooltip")


def _cls(el) -> str:
    return el.get("class") or el.get("CLASS") or ""


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("\xa0", " ")).strip()


class Scraper(BaseScraper):
    jurisdiction, source, doc_type = COUNTRY, "sejm", "ustawa"

    def discover(self, ids: list[str] | None = None, year: int | None = None, **_) -> Iterable[dict]:
        if ids:
            for i in ids:
                yield {"id": i, "meta": self.fetcher.get(f"https://api.sejm.gov.pl/eli/acts/{i}", use_cache=False).json()}
            return
        if year is None:
            raise ValueError("poland needs --years or --ids")
        data = self.fetcher.get(API.format(year=year), use_cache=False).json()
        for a in data.get("items", []):
            if a.get("type") == "Ustawa" and a.get("textHTML"):
                yield {"id": a["ELI"], "meta": a}

    def fetch(self, ref: dict) -> tuple[Any, str]:
        return self.fetcher.get(TEXT.format(eli=ref["id"])).content, "html"

    def parse(self, ref: dict, raw: Any) -> LegalDocument:
        from lxml import html as lhtml
        if not raw.strip():
            raise SkipDocument("empty text")
        if b"patrz orygina" in raw[:20000] and b"unit_arti" not in raw:
            raise SkipDocument("no text (placeholder pointing to the PDF)")
        root = lhtml.fromstring(raw.decode("utf-8", "replace"))   # its meta charset is malformed
        for el in list(root.iter()):
            if not isinstance(el.tag, str):
                continue
            if el.tag in ("script", "style") or any(c in _cls(el) for c in DROP_CLASS) or el.get("id") == "toc":
                el.drop_tree()
        sections = root.xpath("//section[starts-with(@id,'part_')]")
        if not sections:
            raise SkipDocument("no text sections")
        provisions = _body(sections[0])
        for k, sec in enumerate(sections[1:], 2):
            h2 = sec.xpath(".//h2")
            name = _norm(h2[0].text_content()) if h2 else ""
            name = re.sub(r"\s*-\s*$", "", name) or f"Załącznik [{k - 1}]"
            lines = _lines(sec)
            if lines and _norm(lines[0]) == name:
                lines = lines[1:]
            if lines:
                provisions.append({"label": name if name.startswith("Załącznik") else f"Załącznik: {name}",
                                   "heading": "", "text": "\n".join(lines)})
        if not any(p["label"].startswith("Art.") for p in provisions):
            raise SkipDocument("no articles")
        meta = ref.get("meta") or {}
        return LegalDocument(
            jurisdiction=self.jurisdiction, source=self.source, doc_type="ustawa",
            identifier=ref["id"], title=_norm(meta.get("title", "")), citation=meta.get("displayAddress", ref["id"]),
            date=meta.get("announcementDate") or meta.get("promulgation", ""), language="pl",
            url=SITE.format(address=meta.get("address", "")) if meta.get("address") else TEXT.format(eli=ref["id"]),
            text="\n\n".join(f"{p['label']} {p['heading']}".strip() + "\n" + p["text"] for p in provisions),
            provisions=provisions,
            metadata={"address": meta.get("address", ""), "promulgation": meta.get("promulgation", ""),
                      "status": meta.get("status", "")})


def _in_cite(el) -> bool:
    return any("cite" in _cls(a) for a in el.iterancestors())


def _body(sec) -> list[dict[str, str]]:
    """Main part -> Preamble + one provision per article (tagged units, or "Art. N." text)."""
    provisions: list[dict[str, str]] = []
    label, lines = "Preamble", []

    def flush():
        if lines:
            provisions.append({"label": label, "heading": "", "text": "\n".join(lines)})
        lines.clear()

    tagged = [u for u in sec.xpath(".//div[contains(@class,'unit_arti')]") if not _in_cite(u)]
    if tagged:
        top = set(tagged)
        pending = ""
        for el in sec.iter():
            if not isinstance(el.tag, str):
                continue
            if el in top:
                flush()
                h3 = el.find("h3")
                n = _norm(h3.text_content()) if h3 is not None else ""
                m = re.match(r"Art\.\s*(\S+?)\.?$", n)
                label, pending = (f"Art. {m.group(1)}" if m else n or "Art. [?]"), ""
                continue
            cls = _cls(el)
            if el.tag == "h3" and "pro-none" not in cls:
                pending += _norm(el.text_content()) + " "      # unit number: "1.", "2)", "a)"
            elif el.get("data-template") == "xText" or "cite-body" in cls:
                if "cite-body" in cls:
                    continue
                t = _norm(el.text_content())
                if t:
                    lines.append(pending + t)
                    pending = ""
        flush()
        return provisions
    for el in sec.xpath(".//*[@data-template='xText']"):     # untagged: "Art. N." at the start of a block
        t = _norm(el.text_content())
        if not t:
            continue
        m = ART_TEXT_RE.match(t)
        if m and not _in_cite(el):
            flush()
            label = f"Art. {m.group(1)}"
            t = m.group(2)
        if t:
            lines.append(t)
    flush()
    return provisions


def _lines(el) -> list[str]:
    out = []
    for x in el.xpath(".//*[@data-template='xText'] | .//tr"):
        if x.tag == "tr":
            t = " | ".join(_norm(td.text_content()) for td in x.xpath("./td|./th") if _norm(td.text_content()))
        else:
            if x.xpath("ancestor::tr"):
                continue
            t = _norm(x.text_content())
        if t:
            out.append(t)
    if not out:
        out = [ln for ln in (_norm(t) for t in el.text_content().split("\n")) if ln]
    return out


# %% [markdown]
# ## 2. From provisions to sections and units

# %%
def section_key(label: str) -> tuple[str, str]:
    return label, ("annex" if label.startswith("Załącznik") else "section")


# "Ustawa z dnia 19 listopada 2020 r. o zmianie ustawy ..." -> "o zmianie ustawy ..."
TITLE_DESIGNATION = re.compile(r"^Ustawa\s+(?:budżetowa\s+na\s+rok\s+\d{4}\s+)?z\s+dnia\s+\d{1,2}\s+\w+\s+\d{4}\s*r\.\s*",
                               re.I)

# %%
if __name__ == "__main__":
    main(sys.modules[__name__])
