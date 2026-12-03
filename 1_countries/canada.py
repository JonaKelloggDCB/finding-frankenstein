# %% [markdown]
# # Canada: federal Acts, consolidated (Justice Laws Website). Not one of the 18 jurisdictions.
#
# **Why it is here.** Canada's federal Acts are only available consolidated: today's text, with every later
# amendment applied and amending sections replaced by "[Amendment]" placeholders. That is not the law as passed,
# so Canada is not comparable and is not part of the dataset's 18 jurisdictions. In the published build its
# sections were nonetheless part of the English-language sample on which the character 4-gram TF-IDF weights are
# fitted (with the US, the UK, Ireland, Australia and the EU), so they are needed to reproduce the published
# divergence scores exactly. 3_divergence.py uses them for that fit only (ENGLISH_FIT_INCLUDES_CANADA there); no
# Canadian law is scored or kept in the dataset.
#
# **Drafting convention.** An Act runs in numbered sections with marginal notes, divided into subsections
# ("(1)", "(2)") and paragraphs ("(a)"). Definitions sections list terms in both languages.
#
# **Parsing rules.** The official XML (LIMS schema): one provision per subsection, or per section when it has
# none ("s. 5(1)", "s. 5"); paragraphs, clauses and definitions go on their own lines; marginal notes become the
# heading; historical notes, footnotes and French defined terms are dropped.
#
# **Metadata.** id: the Act's code (C-46). title: the short title, else the long title. date: the year of
# enactment only (the consolidated XML has no assent date: "2019, c. 10" -> 2019; older Acts take the earliest
# year their historical notes cite). doc_type: statute. TEXT_VERSION = "consolidated" makes every law not
# comparable. Collected: every consolidated federal Act (`download --ids ALL`).

# %%
import re
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.build import main  # noqa: E402
from common.download import BaseScraper, LegalDocument, xml_to_text  # noqa: E402

COUNTRY, LANGUAGE = "canada", "en"
SETTINGS = {"base_url": "https://laws-lois.justice.gc.ca/", "min_interval_seconds": 1.0}
TEXT_VERSION = "consolidated"

# %% [markdown]
# ## 1. Download and parse

# %%
BASE = "https://laws-lois.justice.gc.ca/"
ITEM_TAGS = {"Paragraph", "Subparagraph", "Clause", "Subclause", "Definition"}   # each starts its own line
SKIP_TAGS = {"MarginalNote", "HistoricalNote", "Footnote", "DefinedTermFr", "Label"}
TEXT_TAGS = ("Text", "MarginalNote", "Heading", "Label", "TitleText", "ShortTitle", "LongTitle")


class Scraper(BaseScraper):
    jurisdiction, source, doc_type = COUNTRY, "justice_laws", "statute"

    def discover(self, ids: list[str] | None = None, **_) -> Iterable[dict]:
        from bs4 import BeautifulSoup
        if not ids or [i.upper() for i in ids] == ["ALL"]:      # every consolidated federal Act
            index = self.fetcher.get(f"{BASE}eng/XML/Legis.xml", use_cache=False)
            soup = BeautifulSoup(index.content, "xml")
            for act in soup.select("Acts > Act"):
                if act.find("Language").get_text() != "eng":
                    continue
                code = act.find("UniqueId").get_text(strip=True)
                yield {"id": code, "url": f"{BASE}eng/XML/{code}.xml",
                       "official_number": act.find("OfficialNumber").get_text(strip=True)}
            return
        for code in ids:
            yield {"id": code, "url": f"{BASE}eng/XML/{code}.xml"}

    def parse(self, ref: dict, raw: Any) -> LegalDocument:
        from bs4 import BeautifulSoup
        xml = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
        soup = BeautifulSoup(xml, "xml")
        short, long_ = soup.find("ShortTitle"), soup.find("LongTitle")
        title = (short.get_text(strip=True) if short else "") or (long_.get_text(strip=True) if long_ else ref["id"])
        return LegalDocument(
            jurisdiction=self.jurisdiction, source=self.source, doc_type=self.doc_type, identifier=ref["id"],
            title=title, citation=ref["id"], date=_enactment_year(ref.get("official_number", ""), soup), language="en",
            url=f"{BASE}eng/acts/{ref['id']}/", text=xml_to_text(xml, text_tags=TEXT_TAGS),
            provisions=_provisions(soup), metadata={"long_title": long_.get_text(strip=True) if long_ else ""})


def _provisions(soup) -> list[dict[str, str]]:
    """One provision per subsection (or per section when it has none)."""
    body = soup.find("Body")
    if body is None:
        return []
    out: list[dict[str, str]] = []
    for section in body.find_all("Section"):
        if section.find_parent("Section") is not None:
            continue
        num = _label(section)
        heading = _child_text(section, "MarginalNote")
        subsections = section.find_all("Subsection", recursive=False)
        if subsections:
            for sub in subsections:
                text = _render(sub)
                if text:
                    out.append({"label": f"s. {num}{_label(sub)}", "heading": _child_text(sub, "MarginalNote") or heading,
                                "text": text})
        else:
            text = _render(section)
            if text:
                out.append({"label": f"s. {num}", "heading": heading, "text": text})
    return out


def _enactment_year(official_number: str, soup) -> str:
    m = re.match(r"(\d{4}),", official_number)
    if m:
        return m.group(1)
    years = []
    for note in soup.find_all("HistoricalNoteSubItem"):
        text = note.get_text()
        m = re.match(r"\s*(\d{4})((?:-\d{2})*)", text)      # "1980-81-82-83, c. 111" -> 1983
        if m:
            year = int(m.group(1))
            if m.group(2):
                year = int(str(year)[:2] + m.group(2).split("-")[-1])
            years.append(year)
        # Revised Statutes: "R.S., 1985, c. N-4" -> 1985; bare "R.S., c. N-3" is R.S.C. 1970
        for rs in re.finditer(r"R\.S\.(?:C\.)?,?\s*(?:(\d{4}),\s*)?c\.", text):
            years.append(int(rs.group(1)) if rs.group(1) else 1970)
    return str(min(years)) if years else ""


def _label(el) -> str:
    label = el.find("Label", recursive=False)
    return label.get_text(strip=True) if label else ""


def _child_text(el, name: str) -> str:
    child = el.find(name, recursive=False)
    return child.get_text(" ", strip=True) if child else ""


def _render(el) -> str:
    lines = [""]

    def walk(node):
        for child in node.find_all(True, recursive=False):
            if child.name in SKIP_TAGS or child.name == "Subsection":
                continue
            if child.name in ITEM_TAGS:
                label = _label(child)
                lines.append(f"{label} " if label else "")
                walk(child)
            elif child.name in ("Text", "ContinuedSectionSubsection", "ContinuedParagraph",
                                "ContinuedSubparagraph", "ContinuedDefinition"):
                for skip in child.find_all(list(SKIP_TAGS)):
                    skip.decompose()
                for term in child.find_all("DefinedTermEn"):
                    term.string = f"“{term.get_text(strip=True)}”"
                lines[-1] += " " + child.get_text(" ", strip=True)
            else:
                walk(child)

    walk(el)
    cleaned = []
    for line in lines:
        line = re.sub(r"\s*\(\s*\)", "", line)          # "()" left by removed French terms
        line = re.sub(r"\s+([,.;:])", r"\1", re.sub(r"\s+", " ", line)).strip()
        if line:
            cleaned.append(line)
    return "\n".join(cleaned)


# %% [markdown]
# ## 2. From provisions to sections and units

# %%
SCHEDULE_ITEM = re.compile(r"^(Sch\.(?: [\w]+)?) para\.")
SUBSECTION = re.compile(r"^(s\. ?\*?[\dA-Z.]+?\*?)(\(.*)?$")


def section_key(label: str) -> tuple[str, str]:
    m = SCHEDULE_ITEM.match(label)
    if m or label.startswith("Sch"):
        return (m.group(1) if m else label.split(" para")[0]), "schedule"
    m = SUBSECTION.match(label)
    return (m.group(1).replace("*", "") if m else label), "section"


# %%
if __name__ == "__main__":
    main(sys.modules[__name__])
