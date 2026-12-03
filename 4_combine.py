# %% [markdown]
# # Step 4: one dataset
#
# Joins, jurisdiction by jurisdiction, the units and their flags (step 1), the topic codes (step 2) and the
# divergence scores (step 3), and computes each law's degree of disjointedness. Canada (used only to fit the English
# weights in step 3) is left out.
#
# **output/frankenstein_units.parquet**: one row per operative unit (section, schedule or annex, or a piece of a
# split Australian schedule or Italian annex) of the 18 jurisdictions.
# * ids: country, doc_id, section_id, section_index (order in the law; split pieces get decimals), kind, split
# * law: year, law_type (new / amending / budget / ratification / ceremonial), enacted_by, comparable
# * text: heading, text, n_words
# * flags: formal (no policy content: short title, commencement, definitions ...), boilerplate and
#   n_similar_families (template text recurring across law families), topic_scope (coded in step 2)
# * divergence_rest, divergence_title and their _resid / _adj / _dev versions (see 3_divergence.py)
# * topic: CAP major topic (CAP v5 code, 0 = no policy content), topic_p its probability, p1 ... p23, p0 every
#   code's probability. US sections that insert or amend headings of the tariff schedule (99xx.xx.xx) are recoded to
#   18 (foreign trade): v5 reads the chemical names in duty suspensions as environment, agriculture or health. The
#   model's own code is kept in topic_raw, with tariff_heading = True.
#
# **output/frankenstein_laws.parquet** (and .csv, without text): one row per law with at least one operative unit.
# * doc_id, country, source, doc_type, year, date, citation, title, purpose_title, url, law_type, enacted_by,
#   comparable
# * n_units (operative units), n_scored (non-formal, non-boilerplate units with a rest-of-law score)
# * degree: the law's degree of disjointedness, the median of divergence_rest_resid over its non-formal,
#   non-boilerplate units; laws with at least three such units. degree_z: degree in standard deviations of the
#   jurisdiction's comparable laws (the paper's analyses re-standardise within their own samples).
# * title_topic, title_topic_p: CAP v5 code of the law's purpose title (laws in topic scope).
# * text_withheld: True for laws whose text is left out because it lists private persons by name (below).
#
# **Text withheld.** Denmark's naturalisation Acts ("Lov om indfødsrets meddelelse") list each person naturalised,
# by name and town. They are kept and scored like any other law, but the text of their units is left out (text is
# missing; heading and n_words are kept), and the one title that names a person ends in "[name removed]". Their
# records are not in the deposit; `python 1_countries/denmark.py download --ids lta/<year>/<number>` fetches them
# from Retsinformation for a rebuild (the `url` column gives each one's id).
#
#     python 4_combine.py      (a few minutes)

# %%
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = Path(os.getenv("FRANKENSTEIN_OUT", ROOT / "output"))
JURISDICTIONS = ["australia", "austria", "czechia", "denmark", "estonia", "eu", "finland", "france", "germany",
                 "ireland", "italy", "netherlands", "norway", "poland", "spain", "switzerland", "uk", "us"]
HTS = r"\b99\d\d\.\d\d\.\d\d\b"      # a heading of chapter 99 of the US Harmonized Tariff Schedule
NAMES_PERSONS = {"denmark": r"indfødsrets meddelelse|meddelelse af dansk indfødsret"}   # titles of laws that list persons
PCOLS = [f"p{c}" for c in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 23, 0)]
MEASURES = ["divergence_rest", "divergence_rest_resid", "divergence_rest_adj", "divergence_rest_dev",
            "divergence_title", "divergence_title_resid", "divergence_title_adj", "divergence_title_dev",
            "n_similar_families", "boilerplate"]


# %% [markdown]
# ## Units of one jurisdiction

# %%
def units(country: str) -> pd.DataFrame:
    u = pd.read_parquet(OUT / "units" / f"{country}.parquet",
                        columns=["country", "doc_id", "section_id", "section_index", "kind", "split", "year",
                                 "law_type", "enacted_by", "comparable", "heading", "text", "n_words", "formal",
                                 "topic_scope"])
    d = pd.read_parquet(OUT / "divergence" / f"{country}.parquet", columns=["section_id"] + MEASURES)
    u = u.merge(d, on="section_id", how="left", validate="one_to_one")
    path = OUT / "topics" / f"{country}.parquet"
    t = pd.read_parquet(path, columns=["section_id", "v5", "v5_p"] + PCOLS) if path.exists() \
        else pd.DataFrame(columns=["section_id", "v5", "v5_p"] + PCOLS)
    u = u.merge(t.rename(columns={"v5": "topic_raw", "v5_p": "topic_p"}), on="section_id", how="left",
                validate="one_to_one")
    u["tariff_heading"] = (country == "us") & u.topic_raw.notna() & u.text.fillna("").str.contains(HTS, regex=True)
    u["topic"] = u.topic_raw.where(~u.tariff_heading, 18)
    u["section_index"] = u.section_index.astype(float)
    for col in PCOLS + ["topic_p"]:
        u[col] = u[col].astype("float32")
    for col in ("topic", "topic_raw"):
        u[col] = u[col].astype("Int16")
    u["n_similar_families"] = u.n_similar_families.astype("Int32")
    u["boilerplate"] = u.boilerplate.astype("boolean")
    first = ["country", "doc_id", "section_id", "section_index", "kind", "split", "year", "law_type", "enacted_by",
             "comparable", "heading", "text", "n_words", "formal", "boilerplate", "n_similar_families", "topic_scope",
             "divergence_rest", "divergence_rest_resid", "divergence_rest_adj", "divergence_rest_dev",
             "divergence_title", "divergence_title_resid", "divergence_title_adj", "divergence_title_dev",
             "topic", "topic_p", "topic_raw", "tariff_heading"]
    return u[first + PCOLS]


# %% [markdown]
# ## Laws of one jurisdiction

# %%
def laws(country: str, u: pd.DataFrame) -> pd.DataFrame:
    s = pd.read_parquet(OUT / "sections" / f"{country}.parquet",
                        columns=["doc_id", "country", "source", "doc_type", "year", "date", "citation", "doc_title",
                                 "purpose_title", "url", "law_type", "enacted_by", "comparable"])
    law = s.drop_duplicates("doc_id").rename(columns={"doc_title": "title"}).set_index("doc_id")
    law["year"] = law.year.astype("Int64")      # whole years in the CSV ("2017", not "2017.0"); missing stays empty
    law["n_units"] = u.groupby("doc_id").size().reindex(law.index).fillna(0).astype(int)
    law = law[law.n_units > 0].copy()     # a record with no operative text (only a preamble) is not a law here
    scored =u[~u.formal & ~u.boilerplate.fillna(False).astype(bool) & u.divergence_rest_resid.notna()]
    agg = scored.groupby("doc_id").divergence_rest_resid.agg(["median", "size"])
    law["n_scored"] = agg["size"].reindex(law.index).fillna(0).astype(int)
    law["degree"] = agg["median"].reindex(law.index).where(law.n_scored >= 3)
    ref = law.loc[law.comparable, "degree"].dropna()
    law["degree_z"] = (law.degree - ref.mean()) / ref.std()
    path = OUT / "topics" / f"{country}_titles.parquet"
    if path.exists():
        t = pd.read_parquet(path, columns=["doc_id", "v5", "v5_p"]).set_index("doc_id")
        law["title_topic"] = t.v5.reindex(law.index).astype("Int16")
        law["title_topic_p"] = t.v5_p.reindex(law.index).astype("float32")
    else:
        law["title_topic"], law["title_topic_p"] = pd.Series(dtype="Int16"), pd.Series(dtype="float32")
    return law.reset_index()


def withhold(country: str, u: pd.DataFrame, law: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Leave out the text of laws that list private persons by name; their scores are already computed."""
    pattern = NAMES_PERSONS.get(country)
    hit = law.title.str.contains(pattern, case=False, regex=True, na=False) if pattern else \
        pd.Series(False, index=law.index)
    law["text_withheld"] = hit
    if hit.any():
        u.loc[u.doc_id.isin(set(law.loc[hit, "doc_id"])), "text"] = None
        for col in ("title", "purpose_title"):
            law.loc[hit, col] = law.loc[hit, col].str.replace(r"(indfødsret til ).+$", r"\1[name removed]", regex=True)
    return u, law


# %%
def main() -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    writer, all_laws = None, []
    for c in JURISDICTIONS:
        u = units(c)
        u, law_c = withhold(c, u, laws(c, u))
        table = pa.Table.from_pandas(u, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(OUT / "frankenstein_units.parquet", table.schema)
        writer.write_table(table.cast(writer.schema))
        all_laws.append(law_c)
        print(f"{c}: {u.doc_id.nunique():,} laws, {len(u):,} units, {all_laws[-1].degree.notna().sum():,} with a degree "
              f"score, {u.topic.notna().sum():,} topic-coded units", flush=True)
    writer.close()
    law = pd.concat(all_laws, ignore_index=True)
    law.to_parquet(OUT / "frankenstein_laws.parquet", index=False)
    law.to_csv(OUT / "frankenstein_laws.csv", index=False)
    print(f"all: {len(law):,} laws, {law.degree.notna().sum():,} with a degree score; comparable: "
          f"{int(law.comparable.sum()):,} laws", flush=True)


if __name__ == "__main__":
    main()
