# %% [markdown]
# # The paper's data: laws and sections as Section 6 of *Finding Frankenstein* uses them
#
# Shared by `rides_relabelled.py` and `unit_check.py`. Reads the dataset this package builds (steps 1-4) and the one
# deposited input that is not text, `inputs/governments.csv`, and returns two frames:
#
# * **laws**: one row per comparable new, amending or budget law with a coded title and at least one coded section,
#   in all 18 jurisdictions. Its green shares, title codes, degree score (z-scored within jurisdiction on this
#   sample), topic mismatch and the government that passed it.
# * **sections**: one row per topic-coded section of those laws, with its code and within-law deviation.
#
# `inputs/governments.csv` gives, for each comparable law, the ParlGov cabinet in office on the law's date (the
# head of government's party and its ParlGov family, the number of parties, minority status, and whether a
# green party sat in cabinet). It was built in the law-scraper project from ParlGov's development version
# (view_cabinet, downloaded 12 October 2026) by matching each law's date to the cabinet's start and end dates.
# Three things are added here, in the open, because ParlGov did not have them:
#
# 1. Cabinets ParlGov did not yet list (PATCHES): laws on or after the date otherwise fall to the previous cabinet.
#    Only Starmer changes the left coding.
# 2. Ireland: the coalition led in turn by Martin, Varadkar and Harris is one government.
# 3. The US: a government is a Congress, split where the presidency changed party; left-led means a Democratic
#    president on the date the law was signed.

# %%
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
OUT = Path(os.getenv("FRANKENSTEIN_OUT", ROOT / "output"))
RESULTS = OUT / "paper"                   # every number this folder computes lands here

JURISDICTIONS = ["australia", "austria", "czechia", "denmark", "estonia", "eu", "finland", "france", "germany",
                 "ireland", "italy", "netherlands", "norway", "poland", "spain", "switzerland", "uk", "us"]
ENGLISH = ["australia", "ireland", "uk", "us"]
NO_GOV = {"eu", "switzerland"}            # no single head of government
NAMES = {"australia": "Australia", "austria": "Austria", "czechia": "Czechia", "denmark": "Denmark",
         "estonia": "Estonia", "eu": "European Union", "finland": "Finland", "france": "France",
         "germany": "Germany", "ireland": "Ireland", "italy": "Italy", "netherlands": "Netherlands",
         "norway": "Norway", "poland": "Poland", "spain": "Spain", "switzerland": "Switzerland",
         "uk": "United Kingdom", "us": "United States"}
LEFT_FAMILIES = {"Social democracy", "Communist/Socialist"}
# Cabinets ParlGov does not list yet: (country, in office from, cabinet, PM party, PM family).
PATCHES = [("uk", "2024-07-05", "Starmer", "Lab", "Social democracy"),
           ("poland", "2023-12-13", "Tusk III", "PO", "Conservative"),
           ("france", "2024-01-09", "Attal", "RE", "Liberal"),
           ("france", "2024-09-21", "Barnier", "LR", "Conservative"),
           ("france", "2024-12-23", "Bayrou", "MoDem", "Liberal"),
           ("netherlands", "2024-07-02", "Schoof", "none", "no family"),
           ("estonia", "2024-07-23", "Michal", "ERe", "Liberal")]
INAUGURATIONS = [("2001-01-20", "R"), ("2009-01-20", "D"), ("2017-01-20", "R"), ("2021-01-20", "D"),
                 ("2025-01-20", "R")]
GREEN = {"g7": {7}, "g78": {7, 8}}      # Environment; Environment and Energy


# %% [markdown]
# ## Governments

# %%
def president(date: str) -> str:
    p = "R"
    for start, party in INAUGURATIONS:
        if date >= start:
            p = party
    return p


def government() -> pd.DataFrame:
    g = pd.read_csv(HERE / "inputs" / "governments.csv", dtype={"date": str})
    for c, start, cab, party, fam in sorted(PATCHES, key=lambda x: x[1]):
        sel = (g.country == c) & (g.date >= start)
        g.loc[sel, ["cabinet_name", "pm_party", "pm_family"]] = [cab, party, fam]
    ie_coalition = (g.country == "ireland") & (g.cabinet_name == "Martin")   # Varadkar III and Harris: same coalition
    g.loc[ie_coalition, "cabinet_name"] = "Martin/Varadkar/Harris"
    us = g.country == "us"
    g.loc[us, "pm_party"] = g.loc[us, "date"].map(president)
    congress = g.loc[us, "doc_id"].str.extract(r"plaw-(\d+)publ")[0]
    g.loc[us, "cabinet_name"] = congress + "th Congress, " + g.loc[us, "pm_party"]
    g["left"] = np.where(us, (g.pm_party == "D").astype(int), g.pm_family.isin(LEFT_FAMILIES).astype(int))
    g.loc[g.country.isin(NO_GOV), "cabinet_name"] = None
    g["gov"] = np.where(g.cabinet_name.isna(), None, g.country + ": " + g.cabinet_name.astype(str))
    return g[["doc_id", "gov", "pm_party", "pm_family", "left", "green_in_cabinet", "minority"]]


# %% [markdown]
# ## Laws and sections

# %%
def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = ["country", "doc_id", "section_id", "n_words", "topic", "topic_raw", "tariff_heading", "p7", "p8",
            "boilerplate", "divergence_rest_dev"]
    u = pd.read_parquet(OUT / "frankenstein_units.parquet", columns=cols, filters=[("topic_scope", "==", True)])
    u = u[u.topic.notna()].rename(columns={"topic": "v5", "topic_raw": "v5_raw", "tariff_heading": "tariff"})
    u["v5"], u["v5_raw"] = u.v5.astype(int), u.v5_raw.astype(int)
    trunc = pd.concat([pd.read_parquet(OUT / "topics" / f"{c}.parquet", columns=["doc_id", "section_id", "truncated"])
                       for c in JURISDICTIONS])
    u = u.merge(trunc, on=["doc_id", "section_id"], how="left")
    u["p7"] = u.p7.astype(float).where(~u.tariff, 0.0)      # recoded sections carry no green probability either
    u["p8"] = u.p8.astype(float).where(~u.tariff, 0.0)
    for k, codes in GREEN.items():
        u[k] = u.v5.isin(codes).astype(int)
        u[f"{k}_raw"] = u.v5_raw.isin(codes).astype(int)
    u["p78"] = u.p7 + u.p8
    law = u.groupby("doc_id").agg(n_coded=("section_id", "size"), words=("n_words", "sum"),
                                  g7_n=("g7", "sum"), g78_n=("g78", "sum"),
                                  g7_raw_n=("g7_raw", "sum"), g78_raw_n=("g78_raw", "sum"),
                                  n_tariff=("tariff", "sum"),
                                  P_g7=("p7", "mean"), P_g78=("p78", "mean"))
    for k in GREEN:
        law[f"S_{k}"] = law[f"{k}_n"] / law.n_coded                      # green share of sections
        law[f"Sraw_{k}"] = law[f"{k}_raw_n"] / law.n_coded
        w = u.assign(_w=u.n_words * u[k]).groupby("doc_id")._w.sum()
        law[f"Sw_{k}"] = w / law.words                                    # ... of words
    # titles: the law table's code; the green probabilities from step 2's title file
    tp = pd.concat([pd.read_parquet(OUT / "topics" / f"{c}_titles.parquet", columns=["doc_id", "p7", "p8"])
                    for c in JURISDICTIONS]).rename(columns={"p7": "title_p7", "p8": "title_p8"})
    L = pd.read_parquet(OUT / "frankenstein_laws.parquet",
                        columns=["doc_id", "country", "year", "date", "law_type", "purpose_title", "title_topic",
                                 "degree"])
    L = L[L.title_topic.notna()].rename(columns={"title_topic": "title_v5", "purpose_title": "title", "degree": "D"})
    L["title_v5"] = L.title_v5.astype(int)
    L["year"] = L.year.astype(int)          # every comparable law has a year
    law = law.reset_index().merge(L.merge(tp, on="doc_id", how="left"), on="doc_id", how="inner")
    law["TP_g7"] = law.title_p7.astype(float)
    law["TP_g78"] = law.title_p7.astype(float) + law.title_p8.astype(float)
    # topic mismatch: the share of the law's sections whose code differs from the title's (any topic)
    tt = law.set_index("doc_id").title_v5
    u["off_title_any"] = (u.v5 != u.doc_id.map(tt)).astype(int)
    law = law.merge(u.groupby("doc_id").off_title_any.mean().rename("mismatch").reset_index(), on="doc_id")
    for k, codes in GREEN.items():
        law[f"T_{k}"] = law.title_v5.isin(codes).astype(int)              # green title
        law[f"O_{k}"] = law[f"S_{k}"] * (1 - law[f"T_{k}"])               # green share under a non-green title
        law[f"N_{k}"] = law[f"S_{k}"] * law[f"T_{k}"]                     # ... under a green title
    law = law.merge(government(), on="doc_id", how="left")
    law["D_z"] = law.groupby("country").D.transform(lambda s: (s - s.mean()) / s.std())
    law["late"] = (law.year >= 2016).astype(int)
    law["period"] = np.where(law.late == 1, "late", "early")
    law["log_units"] = np.log(law.n_coded)
    law["english"] = law.country.isin(ENGLISH).astype(int)
    u = u.merge(law[["doc_id", "year", "late", "left", "gov", "title_v5", "T_g7", "T_g78", "D_z", "law_type"]],
                on="doc_id", how="inner")
    return law, u
