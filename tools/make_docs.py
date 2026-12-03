# %% [markdown]
# # The documentation that is computed from the data
#
# Writes, from a finished build (output/frankenstein_laws.parquet and output/frankenstein_units.parquet):
# * COUNTRIES.md: one card per jurisdiction (what a law and a unit are there, how many there are, how the
#   coverage was checked, what to watch out for), with an overview table at the top;
# * CODEBOOK.md: every column of the two tables (type, meaning, values, how often it is missing) and recipes for
#   the samples the paper uses, in Python, R and Stata.
#
# The numbers come from the data, so rerun this after every build; the words are in the dictionaries below, so edit
# them here, not in the .md files.
#
#     python tools/make_docs.py          (about a minute; reads the build in FRANKENSTEIN_OUT, default output/)

# %%
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.getenv("FRANKENSTEIN_OUT", ROOT / "output"))

# %% [markdown]
# ## The words on each card
# Taken from the country files' headers and the paper's Table A1. `check` is how completeness was checked:
# "official" = against an independent official count or number series; "index" = only against the source's own
# index (best used for robustness, as the paper says). `reparse`: how the parsers were checked against the deposited
# records on 2 December 2026 ("cached" = re-parsing the original downloads; "live" = fetching two laws again).

# %%
CARDS = {
    "australia": dict(
        name="Australia", lang="English", source="Federal Register of Legislation",
        url="https://www.legislation.gov.au/", collected="Commonwealth Acts as made, 1985 on",
        unit="section (s. 3) or schedule (Sch. 1); schedules are split at each amended Act's name and at Part, "
             "Division and Schedule headings",
        watch=["Schedules hold 68% of the words of comparable laws: an amending Act is often three formal "
               "sections plus Schedule 1, so most of its units are schedule pieces (`split` = True).",
               "`doc_type` (principal-act / amending-act) is the register's own flag."],
        check="official", gaps="one to five numbered Acts missing", reparse="cached"),
    "austria": dict(
        name="Austria", lang="German", source="RIS open data (Bundesgesetzblatt I)",
        url="https://www.ris.bka.gv.at/", collected="federal laws as promulgated, 2004 on (the authentic "
                                                    "electronic BGBl starts in 2004)",
        unit="Artikel when the law has them (an omnibus Sammelgesetz: one unit per amended law); otherwise § "
             "(a new law); otherwise the numbered amendment instructions (Z 1, Z 2)",
        watch=["The unit follows the law's form, so an omnibus law's units are whole amended laws while a new "
               "law's are paragraphs."],
        check="index", gaps="none known", reparse="cached"),
    "czechia": dict(
        name="Czechia", lang="Czech", source="e-Sbírka (Sbírka zákonů)",
        url="https://e-sbirka.gov.cz/", collected="zákony and ústavní zákony as promulgated, 1993 on",
        unit="article (Čl. I, usually one per amended law) when the law has any outside quotations; otherwise §",
        watch=["There is no list of laws by type: each year is walked number by number, keeping items cited as "
               "\"Zákon č.\" or \"Ústavní zákon č.\"."],
        check="official", gaps="none known", reparse="live"),
    "denmark": dict(
        name="Denmark", lang="Danish", source="retsinformation.dk (Lovtidende A)",
        url="https://www.retsinformation.dk/", collected="Acts as published, text from 2008 (earlier Acts carry "
                                                         "metadata only)",
        unit="§ in a new Act; a centred § (one per amended law) in an amending Act; annexes (Bilag)",
        watch=["`doc_type` lov / aendringslov is the source's own classification, and makes a law \"amending\".",
               "Thirty-six naturalisation Acts list each person naturalised by name and town. They are kept and "
               "scored, but their text is left out (`text_withheld`), and the one title that names a person ends in "
               "\"[name removed]\"."],
        check="index", gaps="no texts before 2008", reparse="cached"),
    "estonia": dict(
        name="Estonia", lang="Estonian", source="Riigi Teataja",
        url="https://www.riigiteataja.ee/", collected="Acts of the Riigikogu in their original published text "
                                                      "(algtekst), mostly 2002 on",
        unit="§ (an amending Act has one § per amended Act)",
        watch=["Two source formats: structured XML from about 2010, older Acts migrated as HTML."],
        check="index", gaps="none known", reparse="cached"),
    "eu": dict(
        name="European Union", lang="English", source="Publications Office (Cellar, behind EUR-Lex)",
        url="https://eur-lex.europa.eu/", collected="regulations and directives of the European Parliament and/or "
                                                    "the Council, 1980 on",
        unit="article (Art. 5, paragraphs merged) or annex; the recitals are the preamble",
        watch=["Acts the Council adopted alone are tagged `enacted_by` = council and are not comparable.",
               "Commission acts are not collected."],
        check="index", gaps="none known", reparse="cached"),
    "finland": dict(
        name="Finland", lang="Finnish", source="Finlex open data (Statute Book)",
        url="https://www.finlex.fi/", collected="Acts as enacted, 1990 on",
        unit="§; an amending Act prints each amended section in full in its new wording",
        watch=["Finland passes one amending Act per amended law, so its laws are many and small: 12,368 of the "
               "44,868 comparable laws. The paper compares Finnish laws with one another only; in pooled "
               "analyses weight jurisdictions equally (see CODEBOOK.md), or Finland sets the estimate.",
               "The Statute Book mixes Acts with decrees; an Act is told apart by its preamble (\"eduskunnan "
               "päätöksen\") or its title."],
        check="index", gaps="none known", reparse="cached"),
    "france": dict(
        name="France", lang="French", source="Journal officiel (DILA open data, JORF dump)",
        url="https://echanges.dila.gouv.fr/OPENDATA/JORF/", collected="lois (ordinaires, organiques, "
                                                                      "constitutionnelles, de programme) and ordonnances",
        unit="article",
        watch=["Ordonnances are made by the government (`enacted_by` = executive), so they are not comparable.",
               "Articles struck by the Conseil constitutionnel (cavaliers) print as placeholders and are flagged "
               "`formal`.",
               "Scraping starts with a bulk download of about 1.6 GB."],
        check="official", gaps="none known", reparse="cached"),
    "germany": dict(
        name="Germany", lang="German", source="Bundesgesetzblatt I (OffeneGesetze.de to 2022, recht.bund.de from 2023)",
        url="https://www.recht.bund.de/", collected="federal laws as promulgated, 1949 on",
        unit="Artikel (an Artikelgesetz: one per amended law) when the law has any; otherwise §; a short law "
             "without headings is one unit (\"Text\"); attachments (Anlage) are annexes",
        watch=["The text is read from the gazette PDFs; before about 1998 it comes from OCR.",
               "recht.bund.de asks for 30 seconds between requests, so scraping 2023 on is slow."],
        check="official", gaps="none known", reparse="cached"),
    "ireland": dict(
        name="Ireland", lang="English", source="electronic Irish Statute Book",
        url="https://www.irishstatutebook.ie/", collected="public Acts of the Oireachtas as enacted, 1922 on "
                                                          "(private Acts skipped)",
        unit="section (s. 3) or schedule (Sch. 1)",
        watch=["The long title is kept as a preamble row, not a unit."],
        check="official", gaps="one to five numbered Acts missing", reparse="cached"),
    "italy": dict(
        name="Italy", lang="Italian", source="Normattiva (original published text)",
        url="https://www.normattiva.it/", collected="leggi, leggi costituzionali, decreti-legge and decreti "
                                                    "legislativi, 1948 on",
        unit="article (Art. 5, commi merged) or annex; a decree-law's conversion annex is split at each "
             "\"All'articolo N\" (the changes to one article of the decree)",
        watch=["Decree-laws and legislative decrees are made by the government (`enacted_by` = executive) and are "
               "not comparable; the laws that convert them are.",
               "The treaty printed after a ratification law is kept out of the units (not the law's own text)."],
        check="official", gaps="no leggi for 2005-06", reparse="live"),
    "netherlands": dict(
        name="Netherlands", lang="Dutch", source="Staatsblad (officielebekendmakingen.nl)",
        url="https://zoek.officielebekendmakingen.nl/", collected="Acts (wetten, rijkswetten), 1995 on",
        unit="article (an amending Act's ARTIKEL I, II ... is one per amended law)",
        watch=["The search service is closed to crawlers, so each Staatsblad number of a year is fetched in turn."],
        check="index", gaps="none known", reparse="cached"),
    "norway": dict(
        name="Norway", lang="Norwegian", source="Lovdata open data (Norsk Lovtidend, avd. I)",
        url="https://lovdata.no/", collected="Acts as published, 2001 on (the archives start in 2001)",
        unit="§ in a new Act; a Roman-numeral part (Del I, II ...) in an amending Act, one per amended Act",
        watch=["Lovdata's open data is licensed NLOD 2.0."],
        check="official", gaps="one to five numbered Acts missing", reparse="cached"),
    "poland": dict(
        name="Poland", lang="Polish", source="Sejm ELI API (Dziennik Ustaw)",
        url="https://api.sejm.gov.pl/eli/", collected="ustawy as published, 1980 on; ends in 2024",
        unit="article (Art. N); annexes, with table rows as \"cell | cell\" lines",
        watch=["702 annexes are published only as PDF images; they are flagged `formal` and not scored.",
               "Consolidated re-publications (tekst jednolity) are not collected."],
        check="official", gaps="ends in 2024", reparse="cached"),
    "spain": dict(
        name="Spain", lang="Spanish", source="Boletín Oficial del Estado",
        url="https://www.boe.es/", collected="leyes, leyes orgánicas and reales decretos-leyes",
        unit="article or disposición (additional, transitional, repealing and final provisions are units of their "
             "own, and often amend other laws); the exposición de motivos is the preamble",
        watch=["Royal decree-laws are tagged `enacted_by` = executive and are not comparable."],
        check="official", gaps="one organic law and eight decree-laws missing", reparse="cached"),
    "switzerland": dict(
        name="Switzerland", lang="German", source="Fedlex (official compilation, AS)",
        url="https://www.fedlex.admin.ch/", collected="federal Acts (Bundesgesetze), German version, 1998 on",
        unit="article (Art. 5); in an amending Act the Roman-numeral parts (Teil I, II ...); an Anhang is an annex",
        watch=["Read from the PDFs for every year (structured XML exists only from mid-2022).",
               "No head of government, so not in the paper's left-green test; in every other measure."],
        check="official", gaps="none known", reparse="cached"),
    "uk": dict(
        name="United Kingdom", lang="English", source="legislation.gov.uk (The National Archives)",
        url="https://www.legislation.gov.uk/", collected="Acts as enacted, 1988 on: Westminster (ukpga), Scottish "
                                                         "Parliament (asp), Senedd (asc, anaw), NI Assembly (nia)",
        unit="section (s. 3, subsections merged) or schedule (Sch. 2)",
        watch=["Topic codes cover Westminster Acts only; the disjointedness scores cover all five legislatures.",
               "robots.txt asks for 5 seconds between requests."],
        check="official", gaps="none known", reparse="cached"),
    "us": dict(
        name="United States", lang="English", source="GovInfo (Government Publishing Office)",
        url="https://www.govinfo.gov/", collected="public laws as enacted, 104th Congress (1995) on; private laws "
                                                  "skipped",
        unit="section (Sec. 101; in divided laws \"Div. A, Sec. 101\")",
        watch=["1,747 sections that amend tariff headings (99xx.xx.xx) are recoded to topic 18; the model's own "
               "code is in `topic_raw` (`tariff_heading` = True).",
               "For about a fifth of laws GovInfo's title is the long title, not the short title.",
               "Set GOVINFO_API_KEY (free at api.data.gov) to scrape faster."],
        check="official", gaps="none known", reparse="cached"),
}
CHECK = {"official": "against an independent official count",
         "index": "against the source's own index only (best used for robustness)"}
REPARSE = {"cached": "re-parsing the original downloads gives the deposited records",
           "live": "two laws fetched again give the deposited records"}
JURISDICTIONS = list(CARDS)


# %% [markdown]
# ## The numbers on each card

# %%
def numbers(laws: pd.DataFrame, units: pd.DataFrame) -> dict:
    out = {}
    for c in JURISDICTIONS:
        L, U = laws[laws.country == c], units[units.country == c]
        comp = L[L.comparable]
        cu = U[U.comparable]
        types = comp.law_type.value_counts(normalize=True)
        sample = L[L.comparable & L.law_type.isin(["new", "amending", "budget"]) & L.degree.notna()
                   & L.title_topic.notna()]
        out[c] = dict(
            laws=len(L), first=int(L.year.min()), last=int(L.year.max()), comparable=len(comp),
            scored=int(comp.degree.notna().sum()), sample=len(sample), units=len(U),
            coded=int(U.topic.notna().sum()),
            median_units=float(comp.n_units.median()),
            amending=float(types.get("amending", 0)), new=float(types.get("new", 0)),
            budget=float(types.get("budget", 0)), ratification=float(types.get("ratification", 0)),
            schedule_words=float(cu.loc[cu.kind.isin(["schedule", "annex"]), "n_words"].sum() / cu.n_words.sum()),
            formal=float(U.formal.mean()),
            example=example(comp))
    return out


def example(comp: pd.DataFrame) -> dict:
    """A typical comparable new law: recent, mid-sized, not a money bill (title topic 1), with a degree score near
    its jurisdiction's median."""
    pool = comp[(comp.law_type == "new") & comp.degree.notna() & comp.n_scored.between(5, 40)
                & comp.title_topic.notna() & (comp.title_topic != 1)
                & ~comp.title.str.contains(r"\b(?:Supply|Appropriation)\b", regex=True)]   # 16 AU Supply Acts are typed new
    pool = pool[pool.year >= pool.year.max() - 6] if len(pool) > 20 else pool
    if pool.empty:
        return {}
    r = pool.loc[(pool.degree - comp.degree.median()).abs().sort_values(kind="stable").index[0]]
    return dict(doc_id=r.doc_id, citation=r.citation, title=r.title, year=int(r.year), n_units=int(r.n_units),
                degree_z=round(float(r.degree_z), 2), url=r.url)


# %% [markdown]
# ## COUNTRIES.md

# %%
def pct(x: float) -> str:
    return f"{x:.0%}"


def countries_md(num: dict) -> str:
    tot = {k: sum(n[k] for n in num.values()) for k in ("laws", "comparable", "scored", "sample", "units", "coded")}
    lines = [
        "# The 18 jurisdictions, one card each",
        "",
        "*Generated by `tools/make_docs.py` from the build; edit the script, not this file.*",
        "",
        "Each card says what a law and a unit are in that jurisdiction, how many there are, how the coverage was "
        "checked and what to watch out for. The long form (drafting convention, parsing rules, metadata) opens each "
        "file in `1_countries/`. A *comparable* law is enacted by the legislature, available as enacted and dated "
        "2008-2024; the *paper sample* is the comparable new, amending and budget laws in topic scope (all but the UK's devolved "
        "Acts) with a degree score (three or more scored units), the paper's 21,210 laws.",
        "",
        "| Jurisdiction | Language | Laws (years) | Comparable | Paper sample | Units | Topic-coded units | Coverage check |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for c in JURISDICTIONS:
        k, n = CARDS[c], num[c]
        anchor = k["name"].lower().replace(" ", "-")
        lines.append(f"| [{k['name']}](#{anchor}) | {k['lang']} | {n['laws']:,} ({n['first']}-{n['last']}) | "
                     f"{n['comparable']:,} | {n['sample']:,} | {n['units']:,} | {n['coded']:,} | "
                     f"{'official count' if k['check'] == 'official' else 'source index'} |")
    lines += [f"| **All 18** | | **{tot['laws']:,}** | **{tot['comparable']:,}** | **{tot['sample']:,}** | "
              f"**{tot['units']:,}** | **{tot['coded']:,}** | |", "",
              "Canada (`1_countries/canada.py`) is not one of the 18: its Acts exist only in consolidated form. Its "
              "sections are used for one thing, fitting the English TF-IDF weights, so that the published scores "
              "are reproduced exactly (see `3_divergence.py`).", ""]
    for c in JURISDICTIONS:
        k, n = CARDS[c], num[c]
        e = n["example"]
        lines += [
            "---", "", f"## {k['name']}", "",
            f"**{k['source']}** · {k['lang']} · [{k['url']}]({k['url']}) · code: "
            f"[`1_countries/{c}.py`](1_countries/{c}.py)", "",
            "| | |", "|---|---|",
            f"| What is collected | {k['collected']} |",
            f"| One unit is | {k['unit']} |",
            f"| Laws | {n['laws']:,} ({n['first']}-{n['last']}); {n['comparable']:,} comparable; "
            f"{n['sample']:,} in the paper sample |",
            f"| Comparable laws are | {pct(n['amending'])} amending, {pct(n['new'])} new, {pct(n['budget'])} budget, "
            f"{pct(n['ratification'])} ratification |",
            f"| Size | median {n['median_units']:g} units per comparable law; {pct(n['schedule_words'])} of their "
            f"words in schedules or annexes |",
            f"| Units | {n['units']:,} operative units, {n['coded']:,} topic-coded; {pct(n['formal'])} formal "
            f"(no policy content) |",
            f"| Coverage | checked {CHECK[k['check']]}; known gaps: {k['gaps']} |",
            f"| Parser check | {REPARSE[k['reparse']]} |",
        ]
        if e:
            lines.append(f"| A typical law | [{e['citation'] or e['doc_id']}]({e['url']}): {e['title'][:110]}"
                         f"{'...' if len(e['title']) > 110 else ''} ({e['year']}; {e['n_units']} units; "
                         f"degree_z {e['degree_z']:+.2f}); `doc_id` {e['doc_id']} |")
        lines += ["", "**Watch out.** " + " ".join(k["watch"]), ""]
    return "\n".join(lines)


# %% [markdown]
# ## CODEBOOK.md: the words

# %%
LAW_COLUMNS = {
    "doc_id": "The law's id: `<country>.<source>.<the source's own id>`. Joins the two tables.",
    "country": "Jurisdiction (lower case; `eu` for the European Union).",
    "source": "Short name of the source the text comes from (one per jurisdiction).",
    "doc_type": "The source's own document type (e.g. `ustawa`, `decreto-legge`, `amending-act`). See COUNTRIES.md.",
    "year": "Year of `date`. Missing for the few laws the source gives no date.",
    "date": "Date of the law as the source gives it (assent, signature or promulgation: see each country file). "
            "YYYY-MM-DD.",
    "citation": "The official citation (\"Pub. L. 118-5\", \"BGBl. I Nr. 152/2023\").",
    "title": "The title as published (one Danish naturalisation Act's title ends in \"[name removed]\").",
    "purpose_title": "The title without its formal designation (\"Ustawa z dnia ... o\", \"Act 2017\"): what the "
                     "title says the law is about. Topic-coded as `title_topic`.",
    "url": "Where the text was fetched.",
    "law_type": "new, amending, budget, ratification or ceremonial, from title patterns per language and the "
                "source's own type where it gives one. Amending laws that do not say so in the title are missed, so "
                "`amending` is a lower bound.",
    "enacted_by": "legislature, executive (decree-laws, legislative decrees, ordonnances) or council (EU acts of "
                  "the Council alone).",
    "comparable": "True if enacted by the legislature, available as enacted, and dated 2008-2024.",
    "n_units": "Operative units of the law (rows in the unit table).",
    "n_scored": "Units that are not formal or boilerplate and have a rest-of-law score.",
    "degree": "The law's degree of disjointedness: the median of `divergence_rest_resid` over its scored units "
              "(needs three or more). The residuals are centred on 0 within each jurisdiction; for a score on the "
              "original scale see Recipes.",
    "degree_z": "`degree` in standard deviations of the jurisdiction's comparable laws.",
    "title_topic": "CAP major topic of `purpose_title` (CAP v5); missing for laws outside topic scope (see "
                   "`topic_scope`).",
    "title_topic_p": "The model's probability for `title_topic`.",
    "text_withheld": "True for the 36 Danish naturalisation Acts, which list private persons by name: their scores "
                     "are kept, the text of their units is left out (fetch it from the source by `url`).",
}
UNIT_COLUMNS = {
    "country": "Jurisdiction.",
    "doc_id": "The law the unit belongs to (joins to the law table).",
    "section_id": "The unit's id: `<doc_id>#<label>` (unique).",
    "section_index": "Order in the law, from 1; the pieces of a split schedule or annex get decimals.",
    "kind": "section, schedule or annex.",
    "split": "True for a piece of a split Australian schedule or Italian conversion annex.",
    "year": "The law's year.",
    "law_type": "The law's type (see the law table).",
    "enacted_by": "Who made the law (see the law table).",
    "comparable": "The law is comparable (see the law table).",
    "heading": "The unit's heading as printed; an empty string where the law prints none.",
    "text": "The unit's text, one line per paragraph; inserted wording stays with the unit that inserts it. "
            "Missing for the units of laws with `text_withheld`.",
    "n_words": "Words in `text`.",
    "formal": "True for units with no policy content of their own: short title, citation, commencement, extent, "
              "definitions, placeholders for struck or omitted text, annexes printed only as images. Repeals, "
              "penalties and transitional rules are not formal. Formal units get no scores.",
    "boilerplate": "True for template text found nearly word for word in 15 or more other law families of the "
                   "jurisdiction (\"This Act binds the Crown\"). Kept, flagged, and left out of `degree`.",
    "n_similar_families": "How many other law families hold a near-identical unit (word TF-IDF cosine >= 0.6).",
    "topic_scope": "True if the unit was topic-coded: non-formal, five words or more, in a comparable new, amending "
                   "or budget law (UK: Westminster Acts).",
    "divergence_rest": "1 - cosine similarity between the unit and the rest of its law (character 4-gram TF-IDF). "
                       "0 = shares the rest's vocabulary, 1 = shares none.",
    "divergence_rest_resid": "`divergence_rest` net of unit length and law size, within the jurisdiction (mean 0). "
                             "The input to `degree`; for designs within one jurisdiction.",
    "divergence_rest_adj": "The residual plus the jurisdiction's prediction at a reference law (80-word unit, 10 "
                           "units): the length-adjusted score on the original scale.",
    "divergence_rest_dev": "The unit's residual minus its law's mean residual: how far it stands out within its "
                           "own law (laws with 3+ scored units).",
    "divergence_title": "1 - cosine similarity between the unit and the law's purpose title. Headline mismatch, not "
                        "disjointedness; missing when the unit has no 4-gram features.",
    "divergence_title_resid": "As `divergence_rest_resid`, for the title score (adjusted for unit and title length).",
    "divergence_title_adj": "As `divergence_rest_adj`, for the title score (reference: 80-word unit, 10-word title).",
    "divergence_title_dev": "As `divergence_rest_dev`, for the title score (laws with 2+ scored units).",
    "topic": "CAP major topic (CAP v5 classifier, title-blind); missing for units outside topic scope. 0 = no "
             "policy content. US tariff headings recoded to 18. Names under Recipes.",
    "topic_p": "The model's probability for its top code.",
    "topic_raw": "The model's own code (differs from `topic` only for US tariff headings).",
    "tariff_heading": "True for US units that insert or amend a heading 99xx.xx.xx of the tariff schedule.",
    "p1 ... p23, p0": "The model's probability for every CAP code (sum to 1).",
}
CAP = {1: "Macroeconomics", 2: "Civil rights", 3: "Health", 4: "Agriculture", 5: "Labour", 6: "Education",
       7: "Environment", 8: "Energy", 9: "Immigration", 10: "Transportation", 12: "Law and crime",
       13: "Social welfare", 14: "Housing", 15: "Domestic commerce", 16: "Defence", 17: "Technology",
       18: "Foreign trade", 19: "International affairs", 20: "Government operations", 21: "Public lands",
       23: "Culture", 0: "No policy content (CAP 999)"}

RECIPES = """## Recipes

**The paper sample** (comparable new, amending and budget laws in topic scope, with a degree score; {sample:,}
laws). Topic scope leaves out the UK's devolved Acts; `title_topic` is missing exactly for laws outside it.

```python
import pandas as pd
laws = pd.read_parquet("output/frankenstein_laws.parquet")
sample = laws[laws.comparable & laws.law_type.isin(["new", "amending", "budget"]) & laws.degree.notna()
               & laws.title_topic.notna()]
```

```r
library(arrow); library(dplyr)
laws <- read_parquet("output/frankenstein_laws.parquet")
sample <- laws |> filter(comparable, law_type %in% c("new", "amending", "budget"), !is.na(degree),
                         !is.na(title_topic))
```

```stata
import delimited using "output/frankenstein_laws.csv", clear varnames(1) encoding(utf8) bindquote(strict)
keep if comparable == "True" & inlist(law_type, "new", "amending", "budget") & !missing(degree, title_topic)
```

**Units of those laws, without the ones that carry no score.**

```python
units = pd.read_parquet("output/frankenstein_units.parquet",
                        columns=["doc_id", "section_id", "kind", "n_words", "formal", "boilerplate",
                                 "divergence_rest_resid", "divergence_rest_adj", "topic"])
units = units[units.doc_id.isin(sample.doc_id) & ~units.formal & ~units.boilerplate.fillna(False)]
```

The unit table holds the full text and is about 1.2 GB; read only the columns you need. It is Parquet only: from
Stata, convert it first with Python or R (`write_dta` in R's haven package).

**Weighting jurisdictions equally.** Finland has {finland:,} of the {comparable:,} comparable laws, so a pooled
estimate that counts every law once is mostly a Finnish estimate. Weight each law by one over its jurisdiction's
number of laws in the sample:

```python
sample = sample.assign(w=1 / sample.groupby("country").doc_id.transform("size"))
```

**Levels across jurisdictions.** `degree` is a residual, centred on 0 within each jurisdiction. For a law's
length-adjusted score on the original scale, take the median of `divergence_rest_adj` over the same units:

```python
level = units.dropna(subset=["divergence_rest_resid"]).groupby("doc_id").divergence_rest_adj.median()
```

**Topic names.** `topic` and `title_topic` are CAP major-topic codes:

| Code | Topic | Code | Topic |
|---:|---|---:|---|
{cap}
"""


# %% [markdown]
# ## CODEBOOK.md: the table

# %%
def describe(df: pd.DataFrame, col: str) -> tuple[str, str, str]:
    """(type, values, missing) for one column."""
    s = df[col]
    kind = ("true/false" if pd.api.types.is_bool_dtype(s) or str(s.dtype) == "boolean"
            else "integer" if pd.api.types.is_integer_dtype(s) or col == "year"
            else "number" if pd.api.types.is_numeric_dtype(s) else "text")
    miss = s.isna().mean()
    missing = "" if miss == 0 else ("<0.1%" if miss < 0.001 else f"{miss:.0%}" if miss >= 0.01 else f"{miss:.1%}")
    if kind == "true/false":
        share = s.astype("boolean").mean()
        values = f"True {share:.0%}" if share >= 0.01 else f"True for {int(s.astype('boolean').sum()):,} rows"
    elif col in ("topic", "topic_raw", "title_topic"):
        vc = s.value_counts(normalize=True).head(3)
        values = "most often " + ", ".join(f"{int(k)} {CAP[int(k)].lower()} {v:.0%}" for k, v in vc.items()) + \
            f" (of coded {'units' if col != 'title_topic' else 'titles'})"
    elif pd.api.types.is_numeric_dtype(s):
        q = s.dropna().quantile([0.01, 0.5, 0.99])
        fmt = (lambda v: f"{v:.0f}") if col == "year" else (lambda v: f"{v:,.0f}") if abs(q[0.5]) >= 10 or \
            (s.dropna() % 1 == 0).all() else (lambda v: f"{v:.2f}")
        values = f"median {fmt(q[0.5])}; 1-99%: {fmt(q[0.01])} to {fmt(q[0.99])}"
    else:
        vc = s.value_counts()
        if len(vc) <= 8:
            values = ", ".join(f"{v} {n / len(s):.0%}" for v, n in vc.items())
        else:
            v = str(s.dropna().iloc[len(s.dropna()) // 2]).replace("\n", " ").replace("|", "/")
            values = f"e.g. {v[:60]}{'...' if len(v) > 60 else ''}"
    return kind, values, missing


def codebook_md(laws: pd.DataFrame, units: pd.DataFrame, num: dict) -> str:
    lines = [
        "# Codebook",
        "",
        "*Generated by `tools/make_docs.py` from the build; edit the script, not this file.*",
        "",
        "The dataset is two tables joined by `doc_id`. Shares, medians and ranges are over all rows of the table.",
        "",
        f"## The law table: `output/frankenstein_laws.parquet` (and `.csv`), {len(laws):,} rows, one per law",
        "",
        "| Column | Type | Meaning | Values | Missing |",
        "|---|---|---|---|---:|",
    ]
    for col, meaning in LAW_COLUMNS.items():
        kind, values, missing = describe(laws, col)
        lines.append(f"| `{col}` | {kind} | {meaning} | {values} | {missing} |")
    lines += ["", f"## The unit table: `output/frankenstein_units.parquet`, {len(units):,} rows, one per operative "
                  "unit", "",
              "| Column | Type | Meaning | Values | Missing |", "|---|---|---|---|---:|"]
    for col, meaning in UNIT_COLUMNS.items():
        if col == "p1 ... p23, p0":
            lines.append(f"| `p1` ... `p23`, `p0` | float | {meaning} | 0 to 1 | as `topic` |")
            continue
        if col == "text":       # not read: the text alone is most of the 1.2 GB
            lines.append(f"| `text` | text | {meaning} | median {units.n_words.median():.0f} words | |")
            continue
        kind, values, missing = describe(units, col)
        lines.append(f"| `{col}` | {kind} | {meaning} | {values} | {missing} |")
    codes = list(CAP.items())
    half = (len(codes) + 1) // 2
    cap = "\n".join(f"| {a[0]} | {a[1]} | " + (f"{b[0]} | {b[1]} |" if b else " | |")
                    for a, b in zip(codes[:half], codes[half:] + [None]))
    comp = sum(n["comparable"] for n in num.values())
    lines += ["", RECIPES.format(sample=sum(n["sample"] for n in num.values()), finland=num["finland"]["comparable"],
                                 comparable=comp, cap=cap)]
    return "\n".join(lines)


# %%
def main() -> None:
    laws = pd.read_parquet(OUT / "frankenstein_laws.parquet")
    units = pd.read_parquet(OUT / "frankenstein_units.parquet",
                            columns=[c for c in UNIT_COLUMNS if c not in ("text", "p1 ... p23, p0")])
    num = numbers(laws, units)
    (ROOT / "COUNTRIES.md").write_text(countries_md(num))
    (ROOT / "CODEBOOK.md").write_text(codebook_md(laws, units, num))
    print(f"wrote COUNTRIES.md and CODEBOOK.md from {OUT}")


if __name__ == "__main__":
    main()
