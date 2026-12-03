# %% [markdown]
# # Section 5, "Planted sections" and "Reliability and stability"; Figure A1; Appendix B, "Title divergence"
#
# The one test with true ground truth: a section taken from another law is planted in a host law, and the measure
# should find it. Everything here is recomputed from the units this package builds, with the TF-IDF weights of
# `3_divergence.py` (fitted per language exactly as in the build); nothing comes from outside the dataset.
#
# * **Within the law** (`a1`): into each of up to 400 host laws per jurisdiction (comparable, 2-60 non-formal units of
#   10+ words) one unit is planted from another law of the same jurisdiction, enacted within five years and of
#   similar length (within a factor of two of the host's median unit). Both divergences are recomputed on the
#   augmented law (raw, unadjusted: everything compared sits in the same law). The within-law AUC is the mean over
#   hosts of the planted unit's percentile among the host's own units (ties count half). The same run gives the
#   swapped-title check (each host's units scored against another law's title) and the shuffled-law check (real laws
#   against laws assembled from random units), all three in Figure A1, and the planted AUC by period.
# * **Placebo** (`placebo`): the same design run again with a different stream of draws, scoring one of the host's
#   own units as if it were the planted one. The paper's median, its range across jurisdictions and the placebo come
#   from this second run; Figure A1 and the AUC by period from the first. The two runs draw different hosts.
# * **The law score** (`law`): 150 hosts per jurisdiction in eight jurisdictions, 5-60 units, with one and with three
#   units planted from three other laws; does the law's median rest-of-law divergence rise?
# * **Refits by period** (`refit`): the TF-IDF refitted separately on 2008-12, 2013-18 and 2019-24, against one fit on
#   all years (each fit on 10,000 units of the jurisdiction); law rankings compared, and the drift of the average
#   level over time. In the ten jurisdictions the working run covered (REFIT): it ran out of memory in France and
#   Poland, and the other six were not run. Denmark shows why: some of its annexes run to two million characters.
#
#     python 5_paper/planted.py                       (about 25 minutes; 18 GB of memory)
#     python 5_paper/planted.py --only a1 placebo     some parts; results are merged into the saved JSON
#
# Writes `output/paper/planted.json`, `output/paper/planted.md` and `output/paper/figures/fig_div_synthetic.png`.
# Ported from the law-scraper project's `validate_divergence.py`, `a1_within_law.py`, `concentration_candidates.py
# planted` and `validate_time_stability.py`; the seeds and the order of draws are theirs, so the same hosts and donors
# are drawn.

# %%
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_data import JURISDICTIONS, NAMES, OUT, RESULTS, ROOT  # noqa: E402

warnings.filterwarnings("ignore")


def _divergence_module():
    """3_divergence.py (its name starts with a digit, so it is loaded by path)."""
    spec = importlib.util.spec_from_file_location("divergence", ROOT / "3_divergence.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


DIV = _divergence_module()
from common.build import load_country, stop_words  # noqa: E402  (3_divergence.py put ROOT on the path)

LANG = {c: load_country(c).LANGUAGE for c in JURISDICTIONS + ["canada"]}
ORDER = sorted(JURISDICTIONS, key=lambda c: LANG[c])        # by language, as the working scripts ran them
LAW_COUNTRIES = ["us", "uk", "germany", "france", "italy", "spain", "poland", "netherlands"]
REFIT = ["australia", "czechia", "germany", "ireland", "italy", "norway", "spain", "switzerland", "uk", "us"]
PERIODS = [(2008, 2012), (2013, 2018), (2019, 2024)]
_VEC: dict[str, object] = {}


def char_vectorizer(lang: str):
    """The build's character 4-gram TF-IDF for a language (every speaker in the fit, Canada with English)."""
    if lang not in _VEC:
        group = sorted(c for c in JURISDICTIONS if LANG[c] == lang)
        if lang == "en" and DIV.ENGLISH_FIT_INCLUDES_CANADA:
            group = sorted(group + ["canada"])
        _VEC[lang] = DIV.fit_language(group, lang)
    return _VEC[lang]


def period(y: int) -> str | None:
    return next((f"{a}-{b}" for a, b in PERIODS if a <= y <= b), None)


# %% [markdown]
# ## The units the planted tests use
#
# Comparable laws with a purpose title; operative units of 10 or more words that are not formal (boilerplate units are
# kept: the tests compare units within one law). Rows are in law order.

# %%
def load(country: str) -> pd.DataFrame:
    d = pd.read_parquet(OUT / "units" / f"{country}.parquet",
                        columns=["doc_id", "section_id", "country", "year", "law_type", "comparable", "kind",
                                 "purpose_title", "heading", "section_index", "n_words", "text", "formal"])
    d = d[d.comparable & d.year.between(2008, 2024) & (d.n_words >= 10) & ~d.formal]
    d = d[d.purpose_title.fillna("").str.strip() != ""]
    return d.drop(columns="formal").sort_values(["doc_id", "section_index"]).reset_index(drop=True)


def title_distance(X, T) -> np.ndarray:
    div = DIV.title_distance(X, T)
    div[np.asarray(X.getnnz(axis=1)).ravel() == 0] = np.nan     # no 4-gram features: no score
    return div


def measures(df: pd.DataFrame, char) -> pd.DataFrame:
    """Raw title and rest-of-law divergence for rows grouped contiguously by doc_id."""
    X = char.transform(df.text.tolist())
    df = df.copy()
    df["div_title"] = title_distance(X, char.transform(df.purpose_title.fillna("").tolist()))
    df["div_rest"] = DIV.rest_distance(X, df.doc_id.tolist())
    return df


def auc(pos, neg) -> float:
    from sklearn.metrics import roc_auc_score
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if len(pos) < 10 or len(neg) < 10:
        return np.nan
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


def percentile(target: float, natives: np.ndarray) -> float:
    """Share of the law's own units below the planted one, ties half: this law's contribution to the AUC."""
    natives = natives[~np.isnan(natives)]
    if np.isnan(target) or len(natives) == 0:
        return np.nan
    return float(((natives < target).sum() + 0.5 * (natives == target).sum()) / len(natives))


# %% [markdown]
# ## One planted unit per host, the swapped title and the shuffled law

# %%
def a1_planted(d: pd.DataFrame, hosts: list[str], char, rng) -> pd.DataFrame:
    laws = d.groupby("doc_id").agg(year=("year", "first"), med=("n_words", "median"))
    rows, records = [], []
    for k, h in enumerate(hosts):
        host = d[d.doc_id == h]
        y, med = laws.at[h, "year"], laws.at[h, "med"]
        cand = d[(d.doc_id != h) & (d.year.sub(y).abs() <= 5) & d.n_words.between(med / 2, med * 2)]
        if cand.empty:
            continue
        donor = cand.iloc[rng.integers(len(cand))]
        aug = host.copy()
        aug["planted"] = False
        plant = donor.to_frame().T.assign(doc_id=h, purpose_title=host.purpose_title.iloc[0], planted=True)
        aug = pd.concat([aug, plant]).sample(frac=1, random_state=k)       # at a random position
        aug["doc_id"] = f"aug{k}"
        rows.append(aug)
        records.append({"aug": f"aug{k}", "host": h, "donor": donor.doc_id, "host_year": int(y)})
    aug = measures(pd.concat(rows, ignore_index=True).sort_values("doc_id", kind="stable"), char)
    aug = aug.merge(pd.DataFrame(records), left_on="doc_id", right_on="aug")
    for m in ("div_title", "div_rest"):
        aug[f"{m}_within"] = np.nan
        for _, g in aug.groupby("doc_id"):
            i = g.index[g.planted]
            aug.loc[i, f"{m}_within"] = percentile(float(g.loc[g.planted, m].iloc[0]),
                                                   g.loc[~g.planted, m].to_numpy(float))
    return aug


def a2_swapped(d: pd.DataFrame, hosts: list[str], char, rng) -> float:
    """Law-level AUC of median title divergence: another law's title (same type, within two years) vs its own."""
    laws = d.groupby("doc_id").agg(year=("year", "first"), ltype=("law_type", "first"),
                                   title=("purpose_title", "first"))
    sub = d[d.doc_id.isin(hosts)].copy()
    other = {}
    for h in hosts:
        c = laws[(laws.index != h) & (laws.year.sub(laws.at[h, "year"]).abs() <= 2)]
        if pd.notna(laws.at[h, "ltype"]) and (c.ltype == laws.at[h, "ltype"]).sum() >= 5:
            c = c[c.ltype == laws.at[h, "ltype"]]
        if not c.empty:
            other[h] = c.title.iloc[rng.integers(len(c))]
    sub = sub[sub.doc_id.isin(list(other))]
    X = char.transform(sub.text.tolist())
    sub["own"] = title_distance(X, char.transform(sub.purpose_title.tolist()))
    sub["swap"] = title_distance(X, char.transform(sub.doc_id.map(other).tolist()))
    law = sub.groupby("doc_id")[["own", "swap"]].median().dropna()
    return auc(law.swap, law.own)


def a3_shuffled(d: pd.DataFrame, hosts: list[str], char, rng) -> float:
    """Law-level AUC of median rest-of-law divergence: laws of random units vs the real hosts, same sizes."""
    real = d[d.doc_id.isin(hosts)]
    fake = []
    for k, (h, n) in enumerate(real.groupby("doc_id").size().items()):
        f = d.iloc[rng.choice(len(d), n, replace=False)].copy()
        f["doc_id"] = f"fake{k}"
        fake.append(f)
    both = measures(pd.concat([real] + fake, ignore_index=True).sort_values("doc_id", kind="stable"), char)
    med = both.groupby("doc_id").div_rest.median()
    is_fake = med.index.str.startswith("fake")
    return auc(med[is_fake], med[~is_fake])


def hosts_of(d: pd.DataFrame, rng, n_hosts: int = 400, lo: int = 2, hi: int = 60) -> list[str]:
    n = d.groupby("doc_id").size()
    pool = n[(n >= lo) & (n <= hi)].index.to_numpy()
    return list(rng.choice(pool, min(n_hosts, len(pool)), replace=False))


def run_a1() -> dict:
    rng = np.random.default_rng(7)
    rows, per_host = {}, []
    for c in ORDER:
        char, d = char_vectorizer(LANG[c]), load(c)
        hosts = hosts_of(d, rng)
        a1 = a1_planted(d, hosts, char, rng)
        pl = a1[a1.planted]
        rows[c] = {"hosts": int(len(pl)), "rest": float(pl.div_rest_within.mean()),
                   "title": float(pl.div_title_within.mean()),
                   "swapped_title": a2_swapped(d, hosts, char, rng), "shuffled": a3_shuffled(d, hosts, char, rng)}
        per_host.append(pl[["host", "host_year", "div_rest_within", "div_title_within"]].assign(country=c))
        print("a1", c, {k: round(v, 3) for k, v in rows[c].items()}, flush=True)
    t = pd.DataFrame(rows).T
    ph = pd.concat(per_host)
    ph["period"] = ph.host_year.map(period)
    by_period = ph.groupby("period")[["div_rest_within", "div_title_within"]].mean()
    return {"by_country": t.reset_index(names="country").to_dict("records"),
            "median": {k: float(t[k].median()) for k in ("rest", "title", "swapped_title", "shuffled")},
            "by_period": {p: {"rest": float(r.div_rest_within), "title": float(r.div_title_within),
                              "hosts": int((ph.period == p).sum())} for p, r in by_period.iterrows()}}


# %% [markdown]
# ## The placebo run

# %%
def run_placebo() -> dict:
    rng, rng_placebo = np.random.default_rng(7), np.random.default_rng(20261104)
    rows = {}
    for c in ORDER:
        char, d = char_vectorizer(LANG[c]), load(c)
        a1 = a1_planted(d, hosts_of(d, rng), char, rng)
        res = {"rest": [], "title": [], "rest_placebo": [], "title_placebo": []}
        for _, g in a1.groupby("doc_id"):
            nat = g[~g.planted]
            if len(nat) < 2:
                continue
            i = rng_placebo.integers(len(nat))
            for m, k in (("div_title", "title"), ("div_rest", "rest")):
                vals = nat[m].to_numpy(float)
                res[k].append(percentile(float(g.loc[g.planted, m].iloc[0]), vals))
                res[f"{k}_placebo"].append(percentile(vals[i], np.delete(vals, i)))
        rows[c] = {"hosts": len(res["rest"])} | {k: float(np.nanmean(v)) for k, v in res.items()}
        print("placebo", c, {k: round(v, 3) for k, v in rows[c].items()}, flush=True)
    t = pd.DataFrame(rows).T
    return {"by_country": t.reset_index(names="country").to_dict("records"),
            "median": {k: float(t[k].median()) for k in ("rest", "title", "rest_placebo", "title_placebo")},
            "min": [t.rest.idxmin(), float(t.rest.min())], "max": [t.rest.idxmax(), float(t.rest.max())]}


# %% [markdown]
# ## The law score: one and three planted units

# %%
def rest_from_gram(K: np.ndarray) -> np.ndarray:
    k1, kii, tot = K.sum(1), np.diag(K), K.sum()
    den = np.sqrt(np.clip(tot - 2 * k1 + kii, 0, None))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, 1 - (k1 - kii) / den, np.nan)


def law_median(X) -> float:
    r = rest_from_gram((X @ X.T).toarray())
    r = r[~np.isnan(r)]
    return float(np.median(r)) if len(r) >= 5 else np.nan


def run_law(n_hosts: int = 150) -> dict:
    rng = np.random.default_rng(11)
    rows = []
    for c in sorted(LAW_COUNTRIES, key=lambda c: LANG[c]):
        char, d = char_vectorizer(LANG[c]), load(c)
        d = d[np.asarray(char.transform(d.text.tolist()).getnnz(axis=1)).ravel() > 0].reset_index(drop=True)
        X = char.transform(d.text.tolist())
        size = d.groupby("doc_id").size()
        pool = size[(size >= 5) & (size <= 60)].index.to_numpy()
        hosts = rng.choice(pool, min(n_hosts, len(pool)), replace=False)
        meta = d.groupby("doc_id").agg(year=("year", "first"), med=("n_words", "median"))
        doc, years = d.doc_id.to_numpy(), d.year.to_numpy()
        for h in hosts:
            idx = np.flatnonzero(doc == h)
            y, med = meta.at[h, "year"], meta.at[h, "med"]
            cand = np.flatnonzero((doc != h) & (np.abs(years - y) <= 5) & d.n_words.between(med / 2, med * 2).to_numpy())
            donors, laws = [], set()
            for j in rng.permutation(cand):
                if doc[j] not in laws:
                    donors.append(j)
                    laws.add(doc[j])
                if len(donors) == 3:
                    break
            if len(donors) < 3:
                continue
            rows.append({"country": c, "doc_id": h, "orig": law_median(X[list(idx)]),
                         "plant1": law_median(X[list(idx) + donors[:1]]), "plant3": law_median(X[list(idx) + donors])})
        print("law", c, len(hosts), "hosts", flush=True)
    w = pd.DataFrame(rows).sort_values(["country", "doc_id"])
    up1, up3 = (w.plant1 > w.orig).to_numpy(float), (w.plant3 > w.orig).to_numpy(float)
    boot = np.random.default_rng(5)
    v = [np.nanmean(up1[boot.integers(0, len(up1), len(up1))]) for _ in range(2000)]
    return {"hosts": int(len(w)), "jurisdictions": sorted(w.country.unique().tolist()),
            "up1": float(np.nanmean(up1)), "up1_ci": [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))],
            "up3": float(np.nanmean(up3))}


# %% [markdown]
# ## Refits by period

# %%
def run_refit(cap: int = 10_000, max_units: int = 1000) -> dict:
    import re

    import statsmodels.formula.api as smf
    from scipy.stats import spearmanr
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
    u = pd.read_parquet(OUT / "frankenstein_units.parquet",
                        columns=["country", "doc_id", "section_id", "comparable", "formal", "boilerplate", "year"])
    u = u[u.comparable & ~u.formal & ~u.boilerplate.astype(bool) & u.year.between(2008, 2024)]
    word = re.compile(DIV.WORD_RE)
    laws = []
    for c in REFIT:
        m = u[u.country == c]
        n = m.groupby("doc_id").size()
        m = m[m.doc_id.isin(n[(n >= 3) & (n <= max_units)].index)]
        # texts come from the section table, as in the working script: the pieces of split Australian schedules
        # and Italian annexes ('#u' ids) are not sections there, so they drop out
        s = pd.read_parquet(OUT / "sections" / f"{c}.parquet", columns=["section_id", "text"])
        s = s[s.section_id.isin(set(m.section_id))].merge(m[["doc_id", "section_id", "year"]], on="section_id")
        s = s.sort_values("doc_id", kind="stable").reset_index(drop=True)
        s["period"] = s.year.astype(int).map(period)
        stop = stop_words(LANG[c])
        stop = set(ENGLISH_STOP_WORDS) if stop == "english" else set(stop)
        rng = np.random.default_rng(1)

        def vec(texts):
            t = list(texts)
            t = list(rng.choice(t, cap, replace=False)) if len(t) > cap else t
            return TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 4), sublinear_tf=True, min_df=2, max_df=0.5,
                                   dtype=np.float32,
                                   preprocessor=lambda x: " ".join(w for w in word.findall((x or "").lower())
                                                                   if w not in stop)).fit(t)

        s["d_pooled"] = DIV.rest_distance(vec(s.text).transform(s.text.tolist()), s.doc_id.tolist())
        s["d_period"] = np.nan
        for p, g in s.groupby("period"):
            s.loc[g.index, "d_period"] = DIV.rest_distance(vec(g.text).transform(g.text.tolist()), g.doc_id.tolist())
        law = s.groupby("doc_id").agg(year=("year", "first"), period=("period", "first"),
                                      pooled=("d_pooled", "median"), period_fit=("d_period", "median")).dropna()
        laws.append(law.assign(country=c).reset_index())
        print("refit", c, len(law), "laws", flush=True)
        del s
    lev = pd.concat(laws, ignore_index=True)
    rho = pd.DataFrame([dict(country=c, period=p, laws=len(g), rho=spearmanr(g.pooled, g.period_fit)[0])
                        for (c, p), g in lev.groupby(["country", "period"])])
    out = {"jurisdictions": sorted(lev.country.unique().tolist()), "left_out": sorted(set(JURISDICTIONS) - set(REFIT)),
           "rho": rho.to_dict("records"), "rho_min": float(rho.rho.min()), "rho_max": float(rho.rho.max()),
           "rho_median": float(rho.rho.median())}
    for col in ("pooled", "period_fit"):
        lev[col + "_z"] = lev.groupby("country")[col].transform(lambda x: (x - x.mean()) / x.std())
        f = smf.ols(f"{col}_z ~ I(year - 2016) + C(country)", data=lev).fit(cov_type="HC1")
        out[f"drift_{col}"] = {"per_year": float(f.params["I(year - 2016)"]), "p": float(f.pvalues["I(year - 2016)"])}
    return out


# %% [markdown]
# ## Figure A1 and the summary

# %%
def figure(a1: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, orange, aqua, purple = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
    surface, ink, ink2, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": ink2, "axes.labelcolor": ink2, "xtick.color": ink2,
                         "ytick.color": ink2, "text.color": ink, "figure.facecolor": surface,
                         "axes.facecolor": surface, "savefig.facecolor": surface})
    # rounded and sorted as the working script did (its default sort, not a stable one, fixes the order of ties)
    d = pd.DataFrame(a1["by_country"]).set_index("country").astype(float).round(2).sort_values("rest")
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.axvline(0.5, color=ink2, lw=0.8, ls=":")
    for col, lab, c, mk in [("rest", "planted section (rest of law)", blue, "o"),
                            ("title", "planted section (title)", orange, "s"),
                            ("swapped_title", "swapped title", aqua, "D"), ("shuffled", "shuffled law", purple, "^")]:
        ax.scatter(d[col], y, s=20, color=c, marker=mk, label=lab, zorder=3, edgecolor=surface, lw=0.7)
    ax.set_yticks(y, [NAMES[i] for i in d.index])
    ax.set_xlim(0.45, 1.0)
    ax.set_xlabel("AUC (0.5 = chance, 1 = perfect)")
    ax.legend(frameon=False, fontsize=6.5, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, handletextpad=0.2,
              columnspacing=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color=grid, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS / "figures" / "fig_div_synthetic.png", dpi=300)
    plt.close(fig)


def summary(res: dict) -> list[str]:
    L = ["# Planted sections and stability (5_paper/planted.py)", ""]
    if "placebo" in res:
        p = res["placebo"]
        L += [f"Within-law AUC, rest-of-law divergence (placebo run): median {p['median']['rest']:.2f} across 18 "
              f"jurisdictions, from {p['min'][1]:.2f} ({NAMES[p['min'][0]]}) to {p['max'][1]:.2f} "
              f"({NAMES[p['max'][0]]}); placebo {p['median']['rest_placebo']:.2f}; title divergence "
              f"{p['median']['title']:.2f}.", ""]
    if "a1" in res:
        a = res["a1"]
        bp = a["by_period"]
        L += [f"First run (Figure A1): median within-law AUC {a['median']['rest']:.2f} (rest), {a['median']['title']:.2f} "
              f"(title); swapped title {a['median']['swapped_title']:.2f}; shuffled laws {a['median']['shuffled']:.2f}. "
              "By period of the host law: " + ", ".join(f"{k} {v['rest']:.2f}" for k, v in sorted(bp.items())) + ".", "",
              pd.DataFrame(a["by_country"]).set_index("country").rename(index=NAMES).round(2).to_markdown(), ""]
    if "law" in res:
        w = res["law"]
        L += [f"Law score: one planted unit raises the host's median rest-of-law divergence in {100 * w['up1']:.0f}% "
              f"of {w['hosts']:,} hosts in {len(w['jurisdictions'])} jurisdictions (95% interval "
              f"{100 * w['up1_ci'][0]:.0f}-{100 * w['up1_ci'][1]:.0f}), three in {100 * w['up3']:.0f}%.", ""]
    if "refit" in res:
        r = res["refit"]
        L += [f"Refits by period ({len(r['jurisdictions'])} jurisdictions: {', '.join(NAMES[c] for c in r['jurisdictions'])}): "
              f"Spearman of law medians, per-period fit against the all-years fit, {r['rho_min']:.3f} to "
              f"{r['rho_max']:.3f}, median {r['rho_median']:.3f}. Drift of the level under the all-years fit: "
              f"{r['drift_pooled']['per_year']:+.4f} SD a year (p = {r['drift_pooled']['p']:.3f}); under the "
              f"per-period fits {r['drift_period_fit']['per_year']:+.4f} (p = {r['drift_period_fit']['p']:.3f}).", ""]
    return L


def main() -> None:
    parts = {"a1": run_a1, "placebo": run_placebo, "law": run_law, "refit": run_refit}
    ap = argparse.ArgumentParser(description="planted sections, the placebo, the law score, refits by period")
    ap.add_argument("--only", nargs="*", choices=list(parts), default=list(parts))
    a = ap.parse_args()
    path = RESULTS / "planted.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    RESULTS.mkdir(parents=True, exist_ok=True)
    for k in a.only:
        res[k] = parts[k]()
        path.write_text(json.dumps(res, indent=1, default=str))     # after each part
    if "a1" in res:
        figure(res["a1"])
    L = summary(res)
    (RESULTS / "planted.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
