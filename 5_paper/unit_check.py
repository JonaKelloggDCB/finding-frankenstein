# %% [markdown]
# # Section 6.1 and Appendix D: does the degree score flag the laws whose one topic code misleads?
#
# Reproduces Figure 5 (`fig_unit_check.pdf`), every number in Section 6.1 and Appendix D's "Unit check" paragraph.
#
#     python 5_paper/unit_check.py [--fig DIR]                (under a minute)
#
# Writes `output/paper/unit_check.json`, `output/paper/unit_check.md` and the figure (to `output/paper/figures/`
# unless `--fig` says otherwise).
#
# All 18 jurisdictions (no government data needed); the comparable new, amending and budget laws with a degree
# score and a coded title, which is the paper sample of the codebook: 21,210 laws. Section codes are CAP v5 with US
# tariff-schedule headings recoded as foreign trade; `topic_raw` gives the uncorrected check.
#
# 1. **Title coverage**: the share of a law's sections whose code equals the code of its title, compared across
#    fifths of the degree score within jurisdiction, and regressed on the score with country, year and law-type
#    fixed effects and the log number of sections (HC1 errors, since laws are the units).
# 2. **Attention by unit**: each topic's share of laws (by title code) against its share of sections, per
#    jurisdiction: the rank correlation across topics, and the topic that gains most when sections are counted.

# %%
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_data import ENGLISH, NAMES, RESULTS, build  # noqa: E402

TOPICS = {1: "Macroeconomics", 2: "Civil rights", 3: "Health", 4: "Agriculture", 5: "Labour", 6: "Education",
          7: "Environment", 8: "Energy", 9: "Immigration", 10: "Transportation", 12: "Law and crime",
          13: "Social welfare", 14: "Housing", 15: "Domestic commerce", 16: "Defence", 17: "Technology",
          18: "Foreign trade", 19: "International affairs", 20: "Government operations", 21: "Public lands",
          23: "Culture", 0: "No policy content"}


def load():
    law, u = build()
    u["match"] = (u.v5 == u.title_v5).astype(int)
    u["match_raw"] = (u.v5_raw == u.title_v5).astype(int)
    cov = u.groupby("doc_id").agg(coverage=("match", "mean"), coverage_raw=("match_raw", "mean"))
    return law.merge(cov.reset_index(), on="doc_id", how="left"), u


def coverage(law, col="coverage"):
    import statsmodels.formula.api as smf
    d = law.dropna(subset=["D_z", col]).copy()
    d["coverage"] = d[col]
    d["fifth"] = d.groupby("country").D_z.transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False)) + 1
    by = d.groupby("fifth").agg(laws=("doc_id", "size"), coverage=("coverage", "mean")).reset_index()
    byc = d.groupby(["country", "fifth"]).coverage.mean().unstack().round(3)
    f = "coverage ~ D_z + log_units + C(country) + C(year) + C(law_type)"
    r = smf.ols(f, data=d).fit(cov_type="HC1")
    r_w = smf.wls(f, data=d, weights=d.n_coded).fit(cov_type="HC1")
    slopes = {}
    for c, g in d.groupby("country"):       # one slope per jurisdiction (year and law-type fixed effects)
        rc = smf.ols("coverage ~ D_z + log_units + C(year) + C(law_type)", data=g).fit(cov_type="HC1")
        slopes[c] = (float(rc.params["D_z"]), float(rc.bse["D_z"]))
    out = {"laws": int(len(d)), "countries": int(d.country.nunique()), "by_fifth": by.to_dict("records"),
           "by_country": byc.reset_index().to_dict("records"),
           "slope": float(r.params["D_z"]), "slope_se": float(r.bse["D_z"]), "slope_p": float(r.pvalues["D_z"]),
           "slope_w": float(r_w.params["D_z"]), "slope_w_se": float(r_w.bse["D_z"]),
           "country_slopes": slopes,
           "n_negative_slopes": int(sum(v[0] < 0 for v in slopes.values())),
           "n_negative_sig": int(sum(v[0] + 1.96 * v[1] < 0 for v in slopes.values())),
           "n_positive_sig": int(sum(v[0] - 1.96 * v[1] > 0 for v in slopes.values())),
           "top_lower_than_bottom": int(sum(byc.loc[c, 5] < byc.loc[c, 1] for c in byc.index)),
           "not_lower": [c for c in byc.index if not byc.loc[c, 5] < byc.loc[c, 1]],
           "single_topic_laws": float((d.coverage == 1).mean()),
           "mean_coverage": float(d.coverage.mean()),
           "pooled_coverage": float((d.coverage * d.n_coded).sum() / d.n_coded.sum())}
    e, o = d[d.country.isin(ENGLISH)], d[~d.country.isin(ENGLISH)]
    re_, ro = smf.ols(f, data=e).fit(cov_type="HC1"), smf.ols(f, data=o).fit(cov_type="HC1")
    out["english_slope"], out["english_slope_se"] = float(re_.params["D_z"]), float(re_.bse["D_z"])
    out["other_slope"], out["other_slope_se"] = float(ro.params["D_z"]), float(ro.bse["D_z"])
    return out


def attention(law, u):
    rows, out = [], {}
    for c, g in u.groupby("country"):
        L = law[law.country == c]
        t = L.title_v5.value_counts(normalize=True)
        s = g.v5.value_counts(normalize=True)
        topics = sorted(set(t.index) | set(s.index))
        df = pd.DataFrame({"title": t.reindex(topics).fillna(0), "sections": s.reindex(topics).fillna(0)})
        df = df.drop(index=[0], errors="ignore")
        rho = df.rank().corr().iloc[0, 1]
        off = g[g.v5 != g.title_v5].groupby("v5").size() / g.groupby("v5").size()
        df["off_title"] = off.reindex(df.index)
        df["country"] = c
        rows.append(df.reset_index().rename(columns={"index": "topic"}))
        out[c] = {"rho": float(rho), "sections_under_other_title": float((g.v5 != g.title_v5).mean())}
    a = pd.concat(rows, ignore_index=True)
    a["gap"] = 100 * (a.sections - a.title)
    a["name"] = a.topic.map(TOPICS)
    return a, out


def figure(res, fig_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    for rec in res["coverage"]["by_country"]:
        ys = [100 * rec[k] for k in (1, 2, 3, 4, 5)]
        ax.plot(range(1, 6), ys, "-", color="#b8b8b8", lw=0.8, zorder=1)
    ax.plot([], [], "-", color="#b8b8b8", lw=0.8, label="Each jurisdiction")
    pooled = [100 * r["coverage"] for r in res["coverage"]["by_fifth"]]
    ax.plot(range(1, 6), pooled, "-o", color="black", lw=2.2, ms=4, label="All jurisdictions", zorder=3)
    ax.set_xticks(range(1, 6), ["most\ncoherent", "2", "3", "4", "most\ndisjointed"])
    ax.set_xlabel("Fifth of the degree score, within jurisdiction")
    ax.set_ylabel("% of a law's sections whose\ntopic matches its title's")
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_unit_check.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig", type=Path, default=RESULTS / "figures")
    args = ap.parse_args()
    args.fig.mkdir(parents=True, exist_ok=True)
    law, u = load()
    res = {"coverage": coverage(law)}
    raw = coverage(law, "coverage_raw")
    res["coverage_raw"] = {k: raw[k] for k in ("slope", "slope_se", "slope_p", "by_fifth", "mean_coverage")}
    a, rho = attention(law, u)
    res["attention_rho"] = rho
    top = a.sort_values("gap", ascending=False).groupby("country").head(1).set_index("country")
    res["top_gain"] = {c: {"topic": r["name"], "gap": float(r["gap"])} for c, r in top.iterrows()}
    res["attention"] = a.round(4).to_dict("records")
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "unit_check.json", "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    figure(res, args.fig)
    cv = res["coverage"]
    rhos = pd.Series({c: v["rho"] for c, v in rho.items()})
    slopes = cv["country_slopes"]
    lo, hi = min(slopes, key=lambda c: slopes[c][0]), max(slopes, key=lambda c: slopes[c][0])
    fifths = [100 * r["coverage"] for r in cv["by_fifth"]]
    L = ["# Does the degree score flag the laws whose code misleads? (5_paper/unit_check.py)", "",
         f"{cv['countries']} jurisdictions, {cv['laws']:,} laws. Mean title coverage {100 * cv['mean_coverage']:.0f}%; "
         f"fully covered {100 * cv['single_topic_laws']:.0f}%. By fifth of the degree score: "
         + ", ".join(f"{x:.0f}%" for x in fifths) + ".", "",
         f"Slope: {100 * cv['slope']:.1f} points per SD (s.e. {100 * cv['slope_se']:.1f}); weighted by sections "
         f"{100 * cv['slope_w']:.1f} (s.e. {100 * cv['slope_w_se']:.1f}); without the tariff correction "
         f"{100 * res['coverage_raw']['slope']:.1f} (s.e. {100 * res['coverage_raw']['slope_se']:.1f}). English "
         f"{100 * cv['english_slope']:.1f}, other languages {100 * cv['other_slope']:.1f}.", "",
         f"Negative in {cv['n_negative_slopes']} of {cv['countries']} jurisdictions (significantly in "
         f"{cv['n_negative_sig']}; significantly positive in {cv['n_positive_sig']}); from {100 * slopes[lo][0]:.1f} "
         f"({NAMES[lo]}) to {100 * slopes[hi][0]:.1f} ({NAMES[hi]}). Most disjointed fifth below the most coherent in "
         f"{cv['top_lower_than_bottom']}; not in {', '.join(NAMES[c] for c in cv['not_lower'])}.", "",
         f"Attention: rank correlation of topic shares, laws against sections, median {rhos.median():.2f}, from "
         f"{rhos.min():.2f} ({NAMES[rhos.idxmin()]}) to {rhos.max():.2f} ({NAMES[rhos.idxmax()]}).", "",
         "Topic that gains most when sections are counted: "
         + "; ".join(f"{NAMES[c]} {v['topic']} ({v['gap']:+.1f})" for c, v in sorted(res["top_gain"].items())), "",
         pd.DataFrame(cv["by_country"]).to_markdown(index=False)]
    (RESULTS / "unit_check.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:12]))


if __name__ == "__main__":
    main()
