# %% [markdown]
# # Czechia: zákony as promulgated in the Sbírka zákonů (e-Sbírka)
#
# **Drafting convention.** A new law is divided into paragraphs ("§ 1", "§ 2", ...), often grouped in parts
# (ČÁST), heads (HLAVA) and divisions (Díl, Oddíl). A law that amends several laws is divided into parts, one per
# amended law ("ČÁST PRVNÍ / Změna zákona o ..."), each holding an article ("Čl. I") that lists the changes and
# quotes the new wording. Annexes (Příloha) follow the text; the signatures close it.
#
# **Parsing rules.** e-Sbírka serves the promulgated version (vyhlášené znění, the text as enacted) as a flat
# list of typed fragments, each with a depth.
# * Sections are the top-level articles ("Čl. I") when the law has any outside quotations, otherwise "§".
# * Everything under a quotation block (Block_Citace) is wording being inserted into another law; it stays with
#   the article that inserts it, and its own "§" and "Čl." do not start new sections.
# * Headings: the line under an article or paragraph number; a heading under a part title ("ČÁST PRVNÍ / Změna
#   zákona o ...") is carried to the next article.
# * Annexes (Příloha) are kept as annexes; signatures and the act's own footnotes are dropped.
#
# **Metadata.** id: "/sb/2020/1" (year and number in the Collection). title: the act's name. date: the date of
# the act ("ze dne 11. prosince 2019"), else the promulgation date. citation: "Zákon č. 1/2020 Sb.". doc_type:
# zakon or ustavni-zakon (constitutional act). Kept in `metadata`: promulgation date, ELI, full citation.
# There is no list of laws by type, so each year is walked number by number (1, 2, 3, ...) until 25 numbers in
# a row are missing, keeping only items cited as "Zákon č." or "Ústavní zákon č." (decrees, government orders
# and notices are skipped after one metadata request). Collected: 1993 on.

# %%
import re
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.build import main  # noqa: E402
from common.download import BaseScraper, LegalDocument, SkipDocument  # noqa: E402

COUNTRY, LANGUAGE = "czechia", "cs"
SETTINGS = {"base_url": "https://e-sbirka.gov.cz/", "min_interval_seconds": 1.0}

# %% [markdown]
# ## 1. Download and parse

# %%
BASE = "https://e-sbirka.gov.cz/sbr-cache/dokumenty-sbirky/"
SITE = "https://e-sbirka.gov.cz{code}"
LAW_RE = re.compile(r"^(?:Ústavní\s+)?[Zz]ákon\s+č\.")
MAX_GAP = 25


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("\xa0", " ")).strip()


def _text(fr: dict) -> str:
    return _norm(re.sub(r"<[^>]+>", " ", fr.get("xhtml") or ""))


class Scraper(BaseScraper):
    jurisdiction, source, doc_type = COUNTRY, "esbirka", "zakon"

    def _meta(self, code: str):
        resp = self.fetcher.client.get(BASE + quote(code, safe=""), timeout=60)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return resp.json()

    def discover(self, ids: list[str] | None = None, year: int | None = None, **_) -> Iterable[dict]:
        if ids:
            for i in ids:
                code = f"{i.rstrip('/')}/0000-00-00"         # 0000-00-00 = the promulgated version
                self.fetcher.get(BASE + quote(code, safe=""), use_cache=False)   # throttle + robots
                meta = self._meta(code)
                if meta:
                    yield {"id": i, "code": code, "meta": meta}
            return
        if year is None:
            raise ValueError("czechia needs --years or --ids")
        n, gap = 0, 0
        while gap < MAX_GAP:
            n += 1
            code = f"/sb/{year}/{n}/0000-00-00"
            self.fetcher._check_robots(BASE)
            self.fetcher._throttle(BASE)
            try:
                meta = self._meta(code)
            except Exception:  # noqa: BLE001 - a transient error should not end the year
                meta = None
            if meta is None:
                gap += 1
                continue
            gap = 0
            if LAW_RE.match(meta.get("zkracenaCitace") or ""):
                yield {"id": f"/sb/{year}/{n}", "code": code, "meta": meta}

    def fetch(self, ref: dict) -> tuple[Any, str]:
        frags, page = [], 0
        while True:
            data = self.fetcher.get(BASE + quote(ref["code"], safe="") + "/fragmenty",
                                    params={"cisloStranky": page}, use_cache=False).json()
            frags += data.get("seznam") or []
            page += 1
            if page >= int(data.get("pocetStranek") or 1):
                break
        return {"meta": ref["meta"], "fragments": frags}, "json"

    def parse(self, ref: dict, raw: Any) -> LegalDocument:
        meta, frags = raw["meta"], raw["fragments"]
        provisions = sections(frags)
        if not any(p["label"].startswith(("Čl.", "§")) for p in provisions):
            raise SkipDocument("no sections")
        cit = meta.get("zkracenaCitace", "")
        return LegalDocument(
            jurisdiction=self.jurisdiction, source=self.source,
            doc_type="ustavni-zakon" if cit.startswith("Ústavní") else "zakon",
            identifier=ref["id"], title=_norm(meta.get("nazev", "")), citation=cit,
            date=_date(frags) or (meta.get("datumCasVyhlaseni") or "")[:10], language="cs",
            url=SITE.format(code=ref["code"]),
            text="\n\n".join(f"{p['label']} {p['heading']}".strip() + "\n" + p["text"] for p in provisions),
            provisions=provisions,
            metadata={"promulgated": (meta.get("datumCasVyhlaseni") or "")[:10], "eli": meta.get("eli", ""),
                      "act_kind": meta.get("druhPravnihoAktuKod", ""), "full_citation": meta.get("uplnaCitace", "")})


MONTHS = {m: i for i, m in enumerate(
    "ledna února března dubna května června července srpna září října listopadu prosince".split(), 1)}


def _date(frags: list[dict]) -> str:
    """Date of the act ("ze dne 11. prosince 2019")."""
    for fr in frags[:10]:
        if fr.get("kodTypuFragmentu") == "Prefix_Date":
            m = re.search(r"(\d{1,2})\.\s*(\w+)\s+(\d{4})", _text(fr))
            if m and m.group(2) in MONTHS:
                return f"{m.group(3)}-{MONTHS[m.group(2)]:02d}-{int(m.group(1)):02d}"
    return ""


def sections(frags: list[dict]) -> list[dict[str, str]]:
    """Fragments -> Preamble, Čl./§ sections, Příloha annexes."""
    quoted_at = None          # depth of the Block_Citace we are inside, if any
    rows = []                 # (type, text, quoted)
    for fr in frags:
        kind, depth = fr.get("kodTypuFragmentu", ""), int(fr.get("hloubka") or 0)
        if quoted_at is not None and depth <= quoted_at:
            quoted_at = None
        if kind == "Block_Citace" and quoted_at is None:
            quoted_at = depth
            continue
        rows.append((kind, _text(fr), quoted_at is not None))
    top_clanek = any(k == "Clanek" and not q for k, _, q in rows)
    head_kind = "Clanek" if top_clanek else "Paragraf"
    out, label, heading, lines, pending = [], "Preamble", "", [], ""

    def flush():
        if lines:
            out.append({"label": label, "heading": heading, "text": "\n".join(lines)})
        lines.clear()

    for kind, t, quoted in rows:
        if kind.startswith("Virtual") or kind in ("Prefix_Number", "Prefix_Type"):
            continue
        if kind in ("Postfix", "Virtual_Postfix") and not quoted:
            flush()
            label, heading = "Postfix", ""
            continue
        if not quoted and kind in ("Block_Priloha", "Hlavicka_priloha"):
            if kind == "Hlavicka_priloha" or not t:
                flush()
                m = re.match(r"(Příloha(?:\s+č\.\s*\d+\w*)?)", t)
                label, heading = (m.group(1) if m else "Příloha"), ""
                if m and t[m.end():].strip():
                    lines.append(t[m.end():].strip())
                continue
        if not quoted and kind == head_kind and label != "Postfix":
            flush()
            num = re.sub(r"^(Čl\.|Článek|§)\s*", "", t).strip(" .")
            label = f"Čl. {num}" if head_kind == "Clanek" else f"§ {num}"
            heading, pending = pending, ""
            continue
        if not quoted and kind in ("Nadpis_nad", "Cast", "Hlava", "Dil", "Oddil"):
            pending = t if kind == "Nadpis_nad" else pending
            continue
        if not quoted and kind == "Nadpis_pod" and not lines:
            if label.startswith(("Čl.", "§")) and not heading:
                heading = t
            else:
                pending = t       # heading under a part title ("ČÁST PRVNÍ / Změna zákona o ...")
            continue
        if not quoted and kind in ("Poznamka", "PPC"):
            continue      # footnote of this act
        if label == "Postfix" or not t:
            continue
        lines.append(t)
    flush()
    return [p for p in out if p["label"] != "Postfix"]


# %% [markdown]
# ## 2. From provisions to sections and units

# %%
def section_key(label: str) -> tuple[str, str]:
    return label, ("annex" if label.startswith("Příloha") else "section")


# "Zákon, kterým se mění zákon o ..." -> "mění zákon o ..."
TITLE_DESIGNATION = re.compile(r"^(?:Ústavní\s+)?[Zz]ákon,?\s*(?:kterým\s+se\s+)?", re.I)

# %%
if __name__ == "__main__":
    main(sys.modules[__name__])
