# %% [markdown]
# # Section 5: the validation checks that need nothing but the dataset
#
# Reproduces, from the dataset this package builds:
# * **Known groups** (Section 5): budget and appropriations laws, miscellaneous-provisions acts and Italian
#   decree-law conversions against other laws of the same jurisdiction and year, and ratification laws as a group
#   that should not differ; pooled, and by period (Section 5, "Reliability and stability").
# * **Split-half reliability** of the law median (Section 5 and Appendix B, "Reliability by size").
#
#     python 5_paper/known_groups.py               (about a minute)
#
# Writes `output/paper/known_groups.json` and `output/paper/known_groups.md`.
#
# The other validation checks need labels or texts from outside the dataset (planted sections, court rulings, bill
# versions, LLM readings); the README's map of exhibits says where each comes from.
#
# Laws: comparable (2008-2024), not ceremonial, with a degree score (three or more scored units). The outcome is the
# degree in standard deviations of these laws within each jurisdiction. Groups are read off titles and law types:
# * budget: law type budget, or "appropriation" in the title;
# * miscellaneous: miscellaneous provisions in English, French, Italian or Spanish, or "omnibus";
# * Italian conversions: Italian laws whose title begins "Conversione in legge".
#
# Each gap comes from a regression of the degree on the group indicator with jurisdiction and year fixed effects
# (HC1 errors). Italian conversions exist in one jurisdiction, so they are compared with other Italian laws, with
# year fixed effects (this gives the paper's 0.97; the pooled design gives 1.01). The gaps by period use the pooled
# design for every group.

# %%
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_data import NAMES, OUT, RESULTS  # noqa: E402

PERIODS = [(2008, 2012), (2013, 2018), (2019, 2024)]
MISC = (r"miscellaneous provisions|diverses dispositions|disposizioni (?:varie|diverse)|"
        r"disposiciones (?:varias|diversas)|omnibus")


def period(y: int) -> str | None:
    return next((f"{a}-{b}" for a, b in PERIODS if a <= y <= b), None)


def laws() -> pd.DataFrame:
    L = pd.read_parquet(OUT / "frankenstein_laws.parquet",
                        columns=["doc_id", "country", "year", "law_type", "title", "comparable", "degree"])
    L = L[L.comparable & L.degree.notna() & (L.law_type != "ceremonial")].copy()
    L["year"] = L.year.astype(int)
    L["z"] = L.groupby("country").degree.transform(lambda x: (x - x.mean()) / x.std())
    L["period"] = L.year.map(period)
    t = L.title.fillna("")
    L["budget"] = ((L.law_type == "budget") | t.str.contains(r"\bappropriation", case=False)).astype(int)
    L["miscellaneous"] = t.str.contains(MISC, case=False).astype(int)
    L["italy_conversion"] = ((L.country == "italy") & t.str.match(r"(?i)\s*conversione in legge")).astype(int)
    L["ratification"] = (L.law_type == "ratification").astype(int)
    return L


def known_groups(L: pd.DataFrame) -> dict:
    out = {}
    for g in ("budget", "miscellaneous", "italy_conversion", "ratification"):
        where = L.country[L[g] == 1].unique()
        if len(where) == 1:     # a group found in one jurisdiction is compared within it, with year fixed effects
            r = smf.ols(f"z ~ {g} + C(year)", data=L[L.country == where[0]]).fit(cov_type="HC1")
        else:
            r = smf.ols(f"z ~ {g} + C(country) + C(year)", data=L).fit(cov_type="HC1")
        row = {"gap": float(r.params[g]), "se": float(r.bse[g]), "p": float(r.pvalues[g]),
               "laws": int(L[g].sum()), "jurisdictions": int(len(where))}
        if g != "ratification":       # by period, and a test that the three gaps are equal
            rp = smf.ols(f"z ~ {g}:C(period) + C(country) + C(year)", data=L).fit(cov_type="HC1")
            terms = [f"{g}:C(period)[{a}-{b}]" for a, b in PERIODS]
            row["by_period"] = {f"{a}-{b}": float(rp.params[k]) for k, (a, b) in zip(terms, PERIODS)}
            row["equal_p"] = float(rp.f_test(f"{terms[0]} = {terms[1]}, {terms[1]} = {terms[2]}").pvalue)
        out[g] = row
    return out


def reliability() -> pd.DataFrame:
    """Split each law's scored units into random halves, correlate the halves' medians across laws within a
    jurisdiction (Spearman), Spearman-Brown corrected; 20 splits."""
    u = pd.read_parquet(OUT / "frankenstein_units.parquet",
                        columns=["country", "doc_id", "comparable", "formal", "boilerplate", "year",
                                 "divergence_rest_adj"])
    u = u[u.comparable & ~u.formal & ~u.boilerplate.astype(bool) & u.year.between(2008, 2024)]
    u = u.dropna(subset=["divergence_rest_adj"])
    rng = np.random.default_rng(7)
    rows = []
    for c, g in u.groupby("country"):
        n = g.groupby("doc_id").size()
        for min_units in (6, 12):
            h = g[g.doc_id.isin(n[n >= min_units].index)]
            rs = []
            for _ in range(20):
                half = rng.random(len(h)) < 0.5
                a = h[half].groupby("doc_id").divergence_rest_adj.median()
                b = h[~half].groupby("doc_id").divergence_rest_adj.median()
                r = pd.concat([a, b], axis=1, join="inner").dropna().corr("spearman").iat[0, 1]
                rs.append(2 * r / (1 + r))
            rows.append({"country": c, "min_units": min_units, "laws": h.doc_id.nunique(),
                         "reliability": float(np.mean(rs))})
    return pd.DataFrame(rows)


def main():
    L = laws()
    res = {"laws": int(len(L)), "known_groups": known_groups(L)}
    rel = reliability()
    res["reliability"] = rel.to_dict("records")
    res["reliability_median"] = {int(k): float(v) for k, v in rel.groupby("min_units").reliability.median().items()}
    r6 = rel[rel.min_units == 6].set_index("country").reliability
    res["reliability_range_6"] = [float(r6.min()), float(r6.max())]
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "known_groups.json", "w") as fh:
        json.dump(res, fh, indent=1)
    kg = res["known_groups"]
    lines = ["# Validation from the dataset alone (5_paper/known_groups.py)", "",
             f"{res['laws']:,} comparable laws with a degree score (ceremonial laws left out).", "",
             "| group | gap (SD) | p | laws | jurisdictions | 2008-12 | 2013-18 | 2019-24 | equal gaps, p |",
             "|---|---|---|---|---|---|---|---|---|"]
    for g, r in kg.items():
        bp = r.get("by_period", {})
        lines.append(f"| {g} | {r['gap']:+.2f} | {r['p']:.2g} | {r['laws']} | {r['jurisdictions']} | "
                     + " | ".join(f"{bp[k]:+.2f}" if k in bp else "" for k in ("2008-2012", "2013-2018", "2019-2024"))
                     + f" | {r['equal_p']:.2f} |" if "equal_p" in r else
                     f"| {g} | {r['gap']:+.2f} | {r['p']:.2g} | {r['laws']} | {r['jurisdictions']} | | | | |")
    lines += ["", f"Split-half reliability of the law median, median over jurisdictions: "
              f"{res['reliability_median'][6]:.2f} with six or more units (range {r6.min():.2f}, {NAMES[r6.idxmin()]}, "
              f"to {r6.max():.2f}, {NAMES[r6.idxmax()]}), {res['reliability_median'][12]:.2f} with twelve or more.", "",
              rel.pivot(index="country", columns="min_units", values="reliability").round(2).to_markdown()]
    (RESULTS / "known_groups.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
