# %% [markdown]
# # Netherlands: Acts (wetten) as published in the Staatsblad (officielebekendmakingen.nl)
#
# **Drafting convention.** A Dutch Act opens with its title ("Wet van 6 juli 2023, houdende regels over ...")
# and the considerations ("Wij Willem-Alexander ... Alzo Wij in overweging genomen hebben, dat ..."), then runs in
# articles ("Artikel 1", or "Artikel 1.1" in larger Acts), each with numbered members (leden). An amending Act
# is divided into Roman-numbered articles, one per amended law ("ARTIKEL I / De Wet inkomstenbelasting 2001
# wordt als volgt gewijzigd: A. Artikel 3.1 komt te luiden: ..."), quoting the articles it inserts.
#
# **Parsing rules.** Two XML dialects: the current one (<wettekst> with <artikel> / <wijzig-artikel>, headings in
# <kop><label/><nr/><titel/>, members <lid>, lines <al>) and the older SDU one (<art> / <wart>, <wlid>, <wlichaam>).
# * The considerations are the preamble.
# * A section is a top-level article. Amendment articles ("Artikel I") keep the text they insert, and articles
#   quoted inside an amendment are not counted as articles of this Act.
# * Text is one line per <al>; list items keep their number; headings, footnotes and editorial notes are skipped.
#
# **Metadata.** id: "stb-2023-264" (Staatsblad year and number). title: the intitulé. date: the date in the
# title ("Wet van 6 juli 2023"). citation: "Stb. 2023, 264". doc_type: wet. Collected: 1995 on. The search
# service (repository.overheid.nl) is disallowed by its robots.txt, so each Staatsblad number of a year is
# fetched in turn until 30 numbers in a row are missing; only items whose intitulé opens "Wet van" or "Rijkswet
# van" are kept (decrees are skipped without parsing).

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

COUNTRY, LANGUAGE = "netherlands", "nl"
SETTINGS = {"base_url": "https://zoek.officielebekendmakingen.nl/", "min_interval_seconds": 1.0}

# %% [markdown]
# ## 1. Download and parse

# %%
ZOEK = "https://zoek.officielebekendmakingen.nl/{}.xml"
MAX_MISSES = 30
# an Act's intitulé opens "Wet van ..." / "Rijkswet van ..." (old SDU XML: <soort>Wet</soort> van ...)
ACT_RE = re.compile(r"<intitule>\s*(?:<soort>)?\s*(?:Rijks)?[Ww]et(?:</soort>)?\s+van\b")
UNIT_TAGS = {"artikel", "wijzig-artikel", "art", "wart"}
QUOTED = {"wijziging", "wat", "wijzig-divisie", "wijzig-lid", "wlid", "wlichaam", "nieuwe-tekst"}
SKIP_TEXT = {"kop", "noot", "eindref", "voetnoot", "redactie"}
MONTHS = {m: i for i, m in enumerate(
    "januari februari maart april mei juni juli augustus september oktober november december".split(), 1)}
TITLE_DATE_RE = re.compile(r"\bvan (\d{1,2}) (\w+) (\d{4})")


class Scraper(BaseScraper):
    jurisdiction, source, doc_type = COUNTRY, "staatsblad", "wet"

    def discover(self, ids: list[str] | None = None, year: int | None = None, **_) -> Iterable[dict]:
        import httpx
        if ids:
            for pid in ids:
                yield {"id": pid, "url": ZOEK.format(pid)}
            return
        year = year or date.today().year
        n, misses = 0, 0
        while misses < MAX_MISSES:
            n += 1
            pid = f"stb-{year}-{n}"
            try:
                raw = self.fetcher.get(ZOEK.format(pid)).content
            except httpx.HTTPStatusError:
                misses += 1
                continue
            misses = 0
            if not ACT_RE.search(raw[:6000].decode("utf-8", "replace")):
                continue   # not an Act (besluit, kb, ...): skip without parsing
            yield {"id": pid, "url": ZOEK.format(pid), "payload": raw}

    def fetch(self, ref: dict) -> tuple[Any, str]:
        if "payload" in ref:
            return ref["payload"], "xml"
        return self.fetcher.get(ref["url"]).content, "xml"

    def parse(self, ref: dict, raw: Any) -> LegalDocument:
        from lxml import etree
        try:
            root = etree.fromstring(raw, etree.XMLParser(recover=True, huge_tree=True, resolve_entities=False,
                                                        load_dtd=False, no_network=True))
        except etree.XMLSyntaxError as exc:
            raise SkipDocument(f"unparseable XML: {exc}") from exc
        if root is None:
            raise SkipDocument("empty XML")
        title = _norm(ref.get("title") or _first_text(root, ("intitule", "titel")))
        provisions: list[dict[str, str]] = []
        preamble = _first(root, ("considerans", "consider"))
        if preamble is not None:
            provisions.append({"label": "Preamble", "heading": "", "text": _lines(preamble)})
        for el in root.iter(*UNIT_TAGS):
            if any(a.tag in UNIT_TAGS or a.tag in QUOTED for a in el.iterancestors()):
                continue
            kop = el.find("kop")
            nr = _norm(" ".join(kop.findtext(t) or "" for t in ("label", "nr"))) if kop is not None else ""
            nr = re.sub(r"^(artikel|art\.?)\s+", "", nr, flags=re.I)
            heading = _norm((kop.findtext("titel") or kop.findtext("ti") or "")) if kop is not None else ""
            provisions.append({"label": f"Art. {nr}" if nr else f"Art. [{len(provisions)}]",
                               "heading": heading, "text": _lines(el)})
        provisions = [p for p in provisions if p["text"]]
        if not any(p["label"] != "Preamble" for p in provisions):
            raise SkipDocument("no articles")
        pid = ref["id"]
        return LegalDocument(
            jurisdiction=self.jurisdiction, source=self.source, doc_type=self.doc_type,
            identifier=pid, title=title, citation=f"Stb. {pid.split('-', 1)[1].replace('-', ', ')}",
            date=ref.get("signed") or _title_date(title) or ref.get("issued", ""), language="nl",
            url=f"https://zoek.officielebekendmakingen.nl/{pid}.html",
            text="\n\n".join(f"{p['label']} {p['heading']}".strip() + "\n" + p["text"] for p in provisions),
            provisions=provisions, metadata={"issued": ref.get("issued", "")})


def _first(root, tags):
    for t in tags:
        el = next(root.iter(t), None)
        if el is not None:
            return el
    return None


def _first_text(root, tags) -> str:
    el = _first(root, tags)
    return "".join(el.itertext()) if el is not None else ""


def _lines(el) -> str:
    """One line per <al> (list items keep their number); headings and notes skipped."""
    out = []
    for al in el.iter("al", "considerans.al", "wat"):
        if any(a.tag in SKIP_TEXT for a in al.iterancestors()):
            continue
        text = _norm("".join(t for t in _texts(al)))
        li = al.getparent()
        if li is not None and li.tag == "li":
            num = li.findtext("li.nr") or li.findtext("nr") or ""
            text = f"{_norm(num)} {text}".strip()
        if text:
            out.append(text)
    return "\n".join(out)


def _texts(el):
    """itertext() without footnote markers, comments or processing instructions."""
    if isinstance(el.tag, str) and el.tag not in ("noot", "eindref", "voetnoot", "noot.nr") and el.text:
        yield el.text
    if isinstance(el.tag, str) and el.tag not in ("noot", "eindref", "voetnoot", "noot.nr"):
        for child in el:
            yield from _texts(child)
            if child.tail:
                yield child.tail


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _title_date(title: str) -> str:
    m = TITLE_DATE_RE.search(title)
    if m and m.group(2).lower() in MONTHS:
        return f"{m.group(3)}-{MONTHS[m.group(2).lower()]:02d}-{int(m.group(1)):02d}"
    return ""


# %% [markdown]
# ## 2. From provisions to sections and units

# %%
def section_key(label: str) -> tuple[str, str]:
    return label, "section"


# "Wet van 6 juli 2023, houdende regels over ..." -> "regels over ..."
TITLE_DESIGNATION = re.compile(r"^.*?\bvan \d{1,2} \w+ \d{4},?\s*(?:houdende\s+)?", re.I)

# %%
if __name__ == "__main__":
    main(sys.modules[__name__])
