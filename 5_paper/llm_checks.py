# %% [markdown]
# # Section 5: Figure 4, the rest of "Known groups", and "Agreement with LLM readings"
#
# The law score against LLM readings of whole laws, in three samples of laws read by Claude:
#
# * **Known groups** (106 laws): 53 budget laws, miscellaneous-provisions acts and Italian decree-law conversions,
#   each with an ordinary law of the same jurisdiction, year within two and the closest number of units (UK, US,
#   Germany, France, Italy, Spain, Poland, the Netherlands; 3-40 units). Read article by article (Sonnet, titles
#   shown) and as a whole (Sonnet, title hidden, one score per law). Figure 4: how well each reading, the law score
#   and topic diversity separate conversions and miscellaneous-provisions acts from their controls.
# * **Random laws** (96 laws, 12 per jurisdiction in the same eight, four per tercile of the law score; 5-25 units):
#   with the known-group laws, the 200 "complete laws" on which topic diversity is set against the law score.
# * **The object sample** (72 laws, four per jurisdiction in all 18, one per quartile of the law score; 5-25 units):
#   two Sonnet runs, Haiku, and on 18 of the laws GPT and Gemini, asked how far each article acts on a different
#   object from the rest of the law (title hidden). "Agreement with LLM readings".
#
#     python 5_paper/llm_checks.py                (seconds)
#
# Writes `output/paper/llm_checks.json` and `output/paper/llm_checks.md`. Figure 4 itself is drawn in the LaTeX
# source from these numbers.
#
# **Deposited inputs** (`5_paper/inputs/`), copied from the law-scraper project; LLM runs cannot be repeated exactly:
#
# * `llm_laws.csv`: the three samples (law, jurisdiction, known group and whether the law is the group law or its
#   control, quartile for the object sample), as drawn by law-scraper's `known_groups_llm.py`, `law_level_llm.py`
#   and `object_llm.py`.
# * `llm_scores.csv`: every article score (0-100) of every run, by law and article number (and the unit's
#   section_id), and the whole-law scores (article 0). Prompts and the sampling code are in those scripts.
# * `llm_topics_v5.parquet`: CAP v5 probabilities for every article of the 202 known-group and random laws, coded on
#   the text the LLM saw (articles cut at 250 words, original language), for topic diversity
#   (law-scraper's `patchwork_benchmark.py label`).
#
# The law scores (law medians of length-adjusted rest-of-law divergence) are recomputed from the dataset.
#
# **Not kept:** the script that computed Figure 4's AUCs and intervals. Here each is the AUC of the
# within-jurisdiction z-score over the 64 conversion and miscellaneous-provisions laws and their controls, with a
# bootstrap over laws (seed 5); see the README for how this compares with the paper.

# %%
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paper_data import OUT, RESULTS  # noqa: E402

INPUTS = HERE / "inputs"


def auc(pos, neg) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    return float(((pos[:, None] > neg).sum() + 0.5 * (pos[:, None] == neg).sum()) / (len(pos) * len(neg)))


def zscore(d: pd.DataFrame, col: str) -> pd.Series:
    return d.groupby("country")[col].transform(lambda x: (x - x.mean()) / x.std())


# %% [markdown]
# ## The law scores, recomputed
#
# The law median of `divergence_rest_adj` over the law's comparable non-formal units, as each sample was drawn:
# boilerplate units out in the known-group and object samples, kept in the random sample.

# %%
def law_scores() -> pd.DataFrame:
    u = pd.read_parquet(OUT / "frankenstein_units.parquet",
                        columns=["doc_id", "comparable", "formal", "boilerplate", "year", "divergence_rest_adj"])
    u = u[u.comparable & ~u.formal & u.year.between(2008, 2024)]
    return pd.DataFrame({"rest": u[~u.boilerplate.astype(bool)].groupby("doc_id").divergence_rest_adj.median(),
                         "rest_with_boilerplate": u.groupby("doc_id").divergence_rest_adj.median()})


def diversity(g: pd.DataFrame) -> pd.Series:
    """P(two random articles of the law differ in CAP major topic): from hard codes, and from the code
    probabilities (soft); articles that v5 codes as no topic (p0 >= 0.5) dropped."""
    P = [c for c in g.columns if c.startswith("p") and c != "p0"]
    p = g[P].to_numpy(float)[g.p0.to_numpy() < 0.5]
    n = len(p)
    if n < 3:
        return pd.Series(dict(hard=np.nan, soft=np.nan))
    k = np.bincount(p.argmax(1), minlength=p.shape[1])
    q = p / p.sum(1, keepdims=True)
    s = q @ q.T
    return pd.Series(dict(hard=1 - (k * (k - 1)).sum() / (n * (n - 1)), soft=1 - (s.sum() - np.trace(s)) / (n * (n - 1))))


# %% [markdown]
# ## Figure 4 and the 200 complete laws

# %%
def known_groups(laws: pd.DataFrame, scores: pd.DataFrame, rest: pd.DataFrame) -> dict:
    sec = scores[scores.n > 0].groupby(["sample", "doc_id"]).score.mean()
    whole = scores[scores.run == "sonnet_whole_law"].set_index("doc_id").score
    tv = pd.read_parquet(INPUTS / "llm_topics_v5.parquet").groupby("doc_id").apply(diversity, include_groups=False)
    K = laws[laws["sample"] == "known_groups"].copy()
    K["rest"] = K.doc_id.map(rest.rest)
    K["direct"], K["secavg"] = K.doc_id.map(whole), K.doc_id.map(sec["known_groups"])
    K["topic"] = K.doc_id.map(tv.soft)
    cols = {"rest": "law score (this paper)", "direct": "LLM, whole law (title hidden)",
            "secavg": "LLM, average of articles", "topic": "topic diversity (CAP v5)"}
    for c in cols:
        K[c + "_z"] = zscore(K, c)
    s = K[K.group.isin(["misc", "conv"])].reset_index(drop=True)
    rng = np.random.default_rng(5)
    draws = [rng.integers(0, len(s), len(s)) for _ in range(2000)]
    fig4 = {}
    for c, name in cols.items():
        g, z = s.is_group.to_numpy() == 1, s[c + "_z"].to_numpy()
        bs = [auc(z[i][g[i]], z[i][~g[i]]) for i in draws]
        fig4[c] = {"name": name, "auc": auc(z[g], z[~g]), "lo": float(np.percentile(bs, 2.5)),
                   "hi": float(np.percentile(bs, 97.5)), "auc_raw": auc(s[c][g], s[c][~g])}
    # the 200 complete laws: known groups and random laws, gaps against matched controls (within-jurisdiction SD)
    R = laws[laws["sample"] == "random"].copy()
    R["rest"] = R.doc_id.map(rest.rest_with_boilerplate)
    L = pd.concat([K[["doc_id", "country", "group", "is_group", "rest"]], R[["doc_id", "country", "group", "is_group", "rest"]]],
                  ignore_index=True)
    L["llm"] = L.doc_id.map(pd.concat([sec["known_groups"], sec["random"]]))
    L = L.merge(tv, left_on="doc_id", right_index=True).dropna(subset=["llm", "rest", "soft"])
    gaps = {}
    for c in ("rest", "soft", "hard", "llm"):
        L[c + "_z"] = zscore(L, c)
    for g, d in L[L.group != "random"].groupby("group"):
        gaps[g] = {"n": len(d), **{c: float(smf.ols(f"{c}_z ~ is_group + C(country)", d).fit(cov_type="HC1").params["is_group"])
                                   for c in ("rest", "soft", "hard", "llm")}}
    return {"laws": len(K), "auc_laws": len(s), "figure4": fig4, "complete_laws": len(L), "gaps": gaps,
            "rest_check": K[["doc_id", "rest"]].to_dict("records")}


# %% [markdown]
# ## Agreement with LLM readings: the object sample

# %%
def object_sample(laws: pd.DataFrame, scores: pd.DataFrame, rest: pd.DataFrame) -> dict:
    O = laws[laws["sample"] == "object"].set_index("doc_id")
    O["rest"] = O.index.map(rest.rest)
    art = scores[scores["sample"] == "object"].pivot_table(index=["doc_id", "n"], columns="run", values="score")
    lm = art.groupby("doc_id").mean()
    O = O.join(lm)
    O["m"] = O[["s1", "s2"]].mean(axis=1)
    z = O.groupby("country")[["rest", "m"]].rank()
    z = z - z.groupby(O.country).transform("mean")
    rng = np.random.default_rng(23)
    for _ in range(2000):                 # the working script drew 2,000 bootstrap samples of 15 laws first
        rng.integers(0, 15, 15)
    bs = []
    for _ in range(2000):
        i = rng.integers(0, len(z), len(z))
        bs.append(z.rest.iloc[i].corr(z.m.iloc[i]))
    models = ["s1", "h1", "gem", "gpt"]                     # Sonnet (first run), Haiku, Gemini, GPT
    common = art.dropna(subset=models)
    pairs = {f"{a}~{b}": float(lm[a].corr(lm[b])) for i, a in enumerate(models) for b in models[i + 1:]}
    return {"laws": len(O), "articles": int(art.s1.notna().sum()), "jurisdictions": int(O.country.nunique()),
            "r_within_country": float(z.rest.corr(z.m)),
            "ci": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
            "runs_law_pearson": float(lm.s1.corr(lm.s2)), "runs_article_spearman": float(spearmanr(art.s1, art.s2, nan_policy="omit")[0]),
            "models_law_pearson": pairs, "models_laws": {m: int(lm[m].notna().sum()) for m in models},
            "levels_common": {m: float(common[m].mean()) for m in models + ["s2"]},
            "common_laws": int(common.index.get_level_values(0).nunique()),
            "rest_check": O.rest.reset_index().to_dict("records")}


def main() -> None:
    laws = pd.read_csv(INPUTS / "llm_laws.csv")
    scores = pd.read_csv(INPUTS / "llm_scores.csv")
    rest = law_scores()
    res = {"known_groups": known_groups(laws, scores, rest), "object": object_sample(laws, scores, rest)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "llm_checks.json").write_text(json.dumps(res, indent=1, default=str))
    k, o = res["known_groups"], res["object"]
    f = pd.DataFrame(k["figure4"]).T
    names = {"s1": "Sonnet", "h1": "Haiku", "gem": "Gemini", "gpt": "GPT"}
    L = ["# LLM readings (5_paper/llm_checks.py)", "",
         f"## Figure 4 ({k['laws']} known-group laws; AUC over the {k['auc_laws']} conversions and miscellaneous-provisions "
         "acts and their controls, within-jurisdiction z-scores, bootstrap over laws)", "",
         "| reading | AUC | 95% interval | AUC on raw scores |", "|---|---|---|---|"]
    L += [f"| {r['name']} | {r.auc:.2f} | {r.lo:.2f}-{r.hi:.2f} | {r.auc_raw:.2f} |" for _, r in f.iterrows()]
    g = k["gaps"]
    L += ["", f"On {k['complete_laws']} complete laws (known groups and random laws), gap of the group laws over their "
          "controls in within-jurisdiction SD (topic diversity from v5's probabilities; from its codes in brackets):", "",
          "| group | laws | law score | topic diversity | LLM, articles |", "|---|---|---|---|---|"]
    L += [f"| {name} | {g[k_]['n']} | {g[k_]['rest']:+.2f} | {g[k_]['soft']:+.2f} ({g[k_]['hard']:+.2f}) | {g[k_]['llm']:+.2f} |"
          for k_, name in (("misc", "miscellaneous provisions"), ("conv", "Italian conversions"), ("budget", "budget"))]
    L += ["", f"## Agreement with LLM readings ({o['laws']} laws, {o['jurisdictions']} jurisdictions, {o['articles']} articles)", "",
          f"Law score against Sonnet's mean article score (two runs), within-country ranks: r = {o['r_within_country']:.2f} "
          f"[{o['ci'][0]:.2f}, {o['ci'][1]:.2f}]. Two Sonnet runs: law means r = {o['runs_law_pearson']:.2f}, articles "
          f"Spearman {o['runs_article_spearman']:.2f}. Different models, law means (Pearson, Sonnet's first run): "
          + ", ".join(f"{names[a.split('~')[0]]}-{names[a.split('~')[1]]} {v:.2f}" for a, v in o["models_law_pearson"].items())
          + f". Mean article score on the {o['common_laws']} laws all four read: "
          + ", ".join(f"{names.get(m, 'Sonnet (second run)')} {v:.1f}" for m, v in o["levels_common"].items()) + "."]
    (RESULTS / "llm_checks.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
