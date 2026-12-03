# %% [markdown]
# # Section 4 and Appendix A: what the corpus holds
#
# Reproduces Appendix Table A1 (sources and coverage) and the counts in Sections 4.1 and 4.4 and in Appendix B's
# "Boilerplate" paragraph, from the dataset this package builds.
#
#     python 5_paper/data_numbers.py                 (about a minute)
#
# Writes `output/paper/data_numbers.json` and `output/paper/data_numbers.md`.

# %%
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_data import JURISDICTIONS, NAMES, OUT, RESULTS  # noqa: E402

SOURCES = {"australia": "Federal Register of Legislation", "austria": "RIS", "czechia": "e-Sbírka",
           "denmark": "Retsinformation", "estonia": "Riigi Teataja", "eu": "Cellar (EUR-Lex)", "finland": "Finlex",
           "france": "Journal officiel (DILA)", "germany": "BGBl. I (OffeneGesetze; recht.bund.de)",
           "ireland": "Irish Statute Book", "italy": "Normattiva", "netherlands": "Staatsblad", "norway": "Lovdata",
           "poland": "Sejm (Dziennik Ustaw)", "spain": "BOE", "switzerland": "Fedlex", "uk": "legislation.gov.uk",
           "us": "GovInfo (Public Laws)"}


def main():
    laws = pd.read_parquet(OUT / "frankenstein_laws.parquet", columns=["doc_id", "country", "year", "comparable"])
    u = pd.read_parquet(OUT / "frankenstein_units.parquet",
                        columns=["country", "section_id", "kind", "n_words", "comparable", "formal", "boilerplate",
                                 "divergence_rest", "topic"])
    res = {}
    # Table A1: laws in the corpus and comparable laws (enacted by the legislature, as enacted, 2008-2024)
    a1 = laws.groupby("country").agg(first=("year", "min"), last=("year", "max"), laws=("doc_id", "size"),
                                     comparable=("comparable", "sum")).reindex(JURISDICTIONS)
    a1.insert(0, "source", [SOURCES[c] for c in a1.index])
    res["table_a1"] = a1.reset_index().to_dict("records")
    res["laws"], res["comparable"] = int(len(laws)), int(laws.comparable.sum())
    # Section 4.1: sections are the units before Australian schedules and Italian annexes are split ('#u' ids)
    res["units"] = int(len(u))
    res["sections"] = int(u.section_id.str.split("#u").str[0].nunique())
    res["formal_share"] = float(u.formal.mean())
    res["schedule_word_share"] = {}
    for c in ("australia", "italy", "uk"):           # comparable laws: share of words in schedules and annexes
        g = u[(u.country == c) & u.comparable]
        res["schedule_word_share"][c] = float(g.n_words[g.kind != "section"].sum() / g.n_words.sum())
    # Boilerplate: comparable, non-formal units with a score; the top 1% by raw rest-of-law divergence, per jurisdiction
    s = u[u.comparable & ~u.formal & u.divergence_rest.notna()]
    rows = []
    for c, g in s.groupby("country"):
        top = g[g.divergence_rest >= g.divergence_rest.quantile(0.99)]
        rows.append({"country": c, "units": len(g), "boilerplate": 100 * g.boilerplate.mean(),
                     "boilerplate_top1": 100 * top.boilerplate.mean()})
    b = pd.DataFrame(rows)
    res["boilerplate"] = {"by_country": b.to_dict("records"),
                          "median_share": float(b.boilerplate.median()),
                          "median_share_top1": float(b.boilerplate_top1.median()),
                          "pooled_share": float(s.boilerplate.mean()),
                          "min_top1": b.loc[b.boilerplate_top1.idxmin(), ["country", "boilerplate_top1"]].tolist(),
                          "max_top1": b.loc[b.boilerplate_top1.idxmax(), ["country", "boilerplate_top1"]].tolist()}
    # Section 4.4: every non-formal section of the comparable new, amending and budget laws is coded
    res["coded_sections"] = int(u.topic.notna().sum())
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "data_numbers.json", "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    t = a1.rename(index=NAMES).assign(years=lambda d: d["first"].astype(str) + "-" + d["last"].astype(str))
    bp = res["boilerplate"]
    sw = res["schedule_word_share"]
    L = ["# What the corpus holds (5_paper/data_numbers.py)", "",
         f"{res['laws']:,} laws, {res['sections']:,} sections ({res['units']:,} units once Australian schedules and "
         f"Italian annexes are split), {res['comparable']:,} comparable laws. Formal units: "
         f"{100 * res['formal_share']:.1f}% of units. Words in schedules and annexes (comparable laws): Australia "
         f"{100 * sw['australia']:.1f}%, Italy {100 * sw['italy']:.1f}%, UK {100 * sw['uk']:.1f}%. Topic-coded "
         f"sections: {res['coded_sections']:,}.", "",
         f"Boilerplate, median across jurisdictions: {bp['median_share']:.1f}% of units and "
         f"{bp['median_share_top1']:.1f}% of the 1% most divergent (pooled over all units: {100 * bp['pooled_share']:.1f}%); "
         f"top 1% from {bp['min_top1'][1]:.0f}% ({NAMES[bp['min_top1'][0]]}) to {bp['max_top1'][1]:.0f}% "
         f"({NAMES[bp['max_top1'][0]]}).", "",
         "## Table A1", "", t[["source", "years", "laws", "comparable"]].to_markdown(), "",
         "## Boilerplate by jurisdiction", "", b.round(1).to_markdown(index=False)]
    (RESULTS / "data_numbers.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:6]))


if __name__ == "__main__":
    main()
