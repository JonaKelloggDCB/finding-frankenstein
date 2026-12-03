# %% [markdown]
# # Finland: Acts as enacted in the Statute Book (Finlex open data)
#
# **Drafting convention.** An Act opens with the enacting clause ("Eduskunnan päätöksen mukaisesti säädetään:")
# and runs in sections ("1 §", "2 §", ...), often in chapters. An amending Act ("Laki ... muuttamisesta") is
# short: it repeals, amends or adds named sections of one Act and prints each amended section in full in its
# new wording, followed by the commencement clause. Finland passes many such Acts, one per amended law, which is
# why it has the most laws in the sample.
#
# **Parsing rules.** The Akoma Ntoso XML marks sections as <section>, with <num> ("5 §") and <heading>.
# * The preamble (enacting clause) is kept as the preamble.
# * Each top-level <section> of the body is a section; for an amending Act these are the amended sections in
#   their new wording. Sections inside quoted structures or modifications are skipped.
# * Text is one line per paragraph (<p>) or block.
# The Statute Book mixes Acts with government and ministry decrees, and its author field does not tell them
# apart reliably: an Act is a statute whose preamble says "eduskunnan päätöksen", or failing that whose title
# contains "laki" and not "asetus" (decree), "päätös" (decision) or the like.
#
# **Metadata.** id: "2023-1295" (year and number in the Statute Book). title: the Act's title. date: date of
# issue. citation: "1295/2023". doc_type: muutoslaki (amending Act, title "muuttamisesta") or laki, which makes
# the law "amending". Collected: 1990 on. The listing gives 10 statutes a page and each must be opened to read
# its title, so a year takes about 25 minutes.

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

COUNTRY, LANGUAGE = "finland", "fi"
SETTINGS = {"base_url": "https://opendata.finlex.fi/", "min_interval_seconds": 1.0}

# %% [markdown]
# ## 1. Download and parse

# %%
BASE = "https://opendata.finlex.fi/finlex/avoindata/v1/akn/fi/act/statute"
NS = {"a": "http://docs.oasis-open.org/legaldocml/ns/akn/3.0"}
NOT_ACT_RE = re.compile(r"asetus|päätös|ilmoitus|kuulutus|sopimus", re.I)


class Scraper(BaseScraper):
    jurisdiction, source, doc_type = COUNTRY, "finlex", "laki"

    def discover(self, ids: list[str] | None = None, year: int | None = None, **_) -> Iterable[dict]:
        if ids:
            for i in ids:
                yield {"id": i, "url": f"{BASE}/{i}/fin@"}
            return
        year = year or date.today().year
        page, seen = 1, set()
        while True:
            resp = self.fetcher.get(f"{BASE}/list", params={"startYear": year, "endYear": year,
                                                             "format": "json", "limit": 10, "page": page},
                                    use_cache=False)
            items = resp.json() if resp.status_code == 200 else []
            for it in items:
                uri = it.get("akn_uri", "")
                m = re.search(r"/statute/(\d{4})/(\d+[A-Za-z]?)/fin@$", uri)
                if m and m.group(0) not in seen:
                    seen.add(m.group(0))
                    yield {"id": f"{m.group(1)}/{m.group(2)}", "url": uri}
            if len(items) < 10:
                break
            page += 1

    def fetch(self, ref: dict) -> tuple[Any, str]:
        return self.fetcher.get(ref["url"]).content, "xml"

    def parse(self, ref: dict, raw: Any) -> LegalDocument:
        from lxml import etree
        root = etree.fromstring(raw, etree.XMLParser(recover=True, huge_tree=True))
        if root is None:
            raise SkipDocument("empty")
        title = _norm("".join(root.find(".//a:preface//a:docTitle", NS).itertext())) \
            if root.find(".//a:preface//a:docTitle", NS) is not None else ""
        pre = root.find(".//a:preamble", NS)
        by_parliament = pre is not None and "eduskunnan päätöksen" in "".join(pre.itertext()).lower()
        if not by_parliament and ("laki" not in title.lower() or NOT_ACT_RE.search(title)):
            raise SkipDocument(f"not an Act: {title[:60]}")
        issued = root.find(".//a:FRBRWork/a:FRBRdate[@name='dateIssued']", NS)

        provisions: list[dict[str, str]] = []
        if pre is not None:
            provisions.append({"label": "Preamble", "heading": "", "text": _lines(pre)})
        body = root.find(".//a:body", NS)
        for sec in (body.iter("{%s}section" % NS["a"]) if body is not None else []):
            if any(etree.QName(a).localname in ("section", "quotedStructure", "mod") for a in sec.iterancestors()):
                continue
            num = _norm("".join(sec.find("a:num", NS).itertext())) if sec.find("a:num", NS) is not None else ""
            head = sec.find("a:heading", NS)
            provisions.append({"label": num or f"§ [{len(provisions)}]",
                               "heading": _norm("".join(head.itertext())) if head is not None else "",
                               "text": _lines(sec, skip=("num", "heading"))})
        provisions = [p for p in provisions if p["text"]]
        if not any(p["label"] != "Preamble" for p in provisions):
            raise SkipDocument("no sections")
        y, n = ref["id"].split("/")
        return LegalDocument(
            jurisdiction=self.jurisdiction, source=self.source,
            doc_type="muutoslaki" if re.search(r"muuttamisesta|muutt", title, re.I) else "laki",
            identifier=f"{y}-{n}", title=title, citation=f"{n}/{y}",
            date=issued.get("date") if issued is not None else "", language="fi",
            url=f"https://www.finlex.fi/fi/lainsaadanto/saadoskokoelma/{y}/{n}",
            text="\n\n".join(f"{p['label']} {p['heading']}".strip() + "\n" + p["text"] for p in provisions),
            provisions=provisions, metadata={"number": f"{n}/{y}"})


def _lines(el, skip=()) -> str:
    """One line per <p>/<block>, skipping the unit's own num/heading."""
    from lxml import etree
    out = []
    for p in el.iter("{%s}p" % NS["a"], "{%s}block" % NS["a"]):
        if any(etree.QName(a).localname in skip and a.getparent() is el for a in p.iterancestors()):
            continue
        if etree.QName(p).localname == "p" and any(etree.QName(a).localname == "block" for a in p.iterancestors()):
            continue
        text = _norm("".join(p.itertext()))
        if text:
            out.append(text)
    return "\n".join(out)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


# %% [markdown]
# ## 2. From provisions to sections and units

# %%
def section_key(label: str) -> tuple[str, str]:
    return label, "section"


AMENDING_DOC_TYPES = {"muutoslaki"}
TITLE_DESIGNATION = re.compile(r"^laki\s+", re.I)      # "Laki tuloverolain muuttamisesta" -> "tuloverolain ..."

# %%
if __name__ == "__main__":
    main(sys.modules[__name__])
