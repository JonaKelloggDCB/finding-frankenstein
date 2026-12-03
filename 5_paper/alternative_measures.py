# %% [markdown]
# # Appendix A, "Alternative measures" (and Section 3's r = 0.71)
#
# Three alternatives are set against the measure: the Smith-Waterman local alignment of Wilkerson, Smith and Stramp
# (2015), multilingual e5 sentence embeddings, and Jensen-Shannon divergence; and the measure's own variants
# (nearest-neighbour isolation, word instead of character n-grams, novel vocabulary, NMF topic mixes). Two tests:
#
# * **Convergence**, on a stratified sample of 1,008 units (84 from each of twelve jurisdictions): how far each
#   alternative correlates with rest-of-law and title divergence (law-scraper's `convergent_validity.py`).
# * **The real labels** of Figure A2 (French court strikes, US sections added after introduction): the within-law AUC
#   of every alternative (law-scraper's `compare_disjointedness.py`).
#
#     python 5_paper/alternative_measures.py       (about a minute; needs 5_paper/court_rulings.py's inputs)
#
# Writes `output/paper/alternative_measures.json` and `output/paper/alternative_measures.md`.
#
# **Deposited inputs** (`5_paper/inputs/alternative_measures.parquet`): the scores that need a model or hours of
# alignment, copied from the law-scraper project. For the convergence sample (`sample == "convergent"`, which also
# fixes which units were drawn): e5 divergence from the title and from the mean of up to 200 other units of the law
# (multilingual-e5-small, first 512 tokens), and Smith-Waterman divergence from the title and from the best-aligned
# other unit (first 3,000 characters; candidates must share a word 5-gram). For the labelled units
# (`sample == "labels"`): e5 rest-of-law and nearest-neighbour divergence, Smith-Waterman nearest-neighbour divergence
# (first 1,500 characters, the 20 candidates sharing most word 5-grams), and, for a 288-unit US sample, whether the
# unit counts as added or reused under the Smith-Waterman method itself (law-scraper's `validate_swalign.py`, which
# aligns against every introduced bill on GovInfo). Everything else is recomputed here from the build and from
# `cavaliers_articles.parquet`.

# %%
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paper_data import OUT, RESULTS, ROOT  # noqa: E402
from court_rulings import DIV, INPUTS, french_articles, within_auc  # noqa: E402


def norm(s: str) -> str:
    return " ".join(str(s).lower().split())


# %% [markdown]
# ## Convergence on 1,008 sampled units

# %%
def convergent() -> pd.DataFrame:
    """Per sampled unit: the build's divergences, word TF-IDF divergence from the title and the rest of the law (its
    other non-formal units; fitted per jurisdiction on the sampled laws, numbers masked) and Jensen-Shannon distance between the unit's word
    distribution and the rest of the law's, as the thesis measured them; plus the deposited e5 and SW scores."""
    from scipy.spatial.distance import jensenshannon
    from sklearn.feature_extraction.text import TfidfVectorizer
    s = pd.read_parquet(INPUTS / "alternative_measures.parquet")
    s = s[s["sample"] == "convergent"].rename(columns={"unit": "section_id"})
    build = pd.read_parquet(OUT / "frankenstein_units.parquet",
                            columns=["section_id", "n_words", "divergence_title", "divergence_rest"],
                            filters=[("section_id", "in", list(s.section_id))])
    rows = []
    for c, g in s.groupby("country"):
        sec = pd.read_parquet(OUT / "units" / f"{c}.parquet",
                              columns=["doc_id", "section_id", "section_index", "heading", "text", "purpose_title", "formal"],
                              filters=[("doc_id", "in", list(set(g.doc_id)))])
        sec = sec[~sec.formal].sort_values(["doc_id", "section_index"]).reset_index(drop=True)
        body = (sec.heading.fillna("") + " " + sec.text.fillna("")).map(norm)
        clean = body.str.replace(r"\d+", " # ", regex=True)
        titles = sec.purpose_title.fillna("").map(norm)
        vec = TfidfVectorizer(sublinear_tf=True, min_df=1, max_df=0.5).fit(pd.concat([clean, titles]))
        X, T = vec.transform(clean), vec.transform(titles)
        by_law = sec.groupby("doc_id").indices
        pos = pd.Series(sec.index, index=sec.section_id)
        for r in g.itertuples():
            i = int(pos[r.section_id])
            idx = [j for j in by_law[r.doc_id] if j != i]
            S = np.asarray(X[idx].sum(0)).ravel()
            ci = Counter(clean[i].split())
            cr = Counter(w for j in idx for w in clean[j].split())
            vocab = list(set(ci) | set(cr))
            p = np.array([ci[w] for w in vocab], float)
            q = np.array([cr[w] for w in vocab], float)
            rows.append({"country": c, "doc_id": r.doc_id, "section_id": r.section_id, "n_units_law": len(idx) + 1,
                         "word_title": 1 - float(X[i].multiply(T[i]).sum()) if T[i].nnz else np.nan,
                         "word_rest": 1 - X[i].toarray().ravel() @ S / (np.linalg.norm(S) + 1e-12),
                         "jsd_rest": jensenshannon(p / p.sum(), q / q.sum(), base=2)})
    u = pd.DataFrame(rows).merge(build, on="section_id", how="left") \
        .merge(s[["section_id", "e5_title", "e5_rest", "sw_title", "sw_rest"]], on="section_id")
    return u.rename(columns={"divergence_title": "tfidf_title", "divergence_rest": "tfidf_rest"})


ALTS = ["word_title", "e5_title", "sw_title", "tfidf_rest", "word_rest", "jsd_rest", "e5_rest", "sw_rest"]


def correlations(u: pd.DataFrame) -> pd.DataFrame:
    out = []
    for prim in ["tfidf_title", "tfidf_rest"]:
        for m in [a for a in ALTS if a != prim] + (["n_words"] if prim == "tfidf_rest" else []):
            d = u.dropna(subset=[prim, m])
            out.append({"primary": prim, "alternative": m, "n": len(d), "pearson": d[prim].corr(d[m]),
                        "spearman": d[prim].corr(d[m], method="spearman"),
                        "spearman_within_country": float(np.mean([g[prim].corr(g[m], method="spearman")
                                                                  for _, g in d.groupby("country")]))})
    for m in ["jsd_rest", "word_rest", "sw_rest", "e5_rest"]:      # what each alternative owes to length
        d = u.dropna(subset=[m])
        out.append({"primary": "n_words", "alternative": m, "n": len(d), "pearson": d.n_words.corr(d[m]),
                    "spearman": d.n_words.corr(d[m], method="spearman"),
                    "spearman_within_country": float(np.mean([g.n_words.corr(g[m], method="spearman")
                                                              for _, g in d.groupby("country")]))})
    return pd.DataFrame(out)


# %% [markdown]
# ## The real labels: every measure's within-law AUC

# %%
MEASURES = ["char_main", "char_rest", "char_nn", "word_rest", "word_nn", "novel_vocab", "nmf_js",
            "e5_rest", "e5_nn", "sw_nn", "length"]


def label_units() -> pd.DataFrame:
    """US units of the laws whose introduced bill is the base (as Figure A2), then the 5,180 French articles."""
    p = pd.read_csv(INPUTS / "us_provenance.csv")
    g = p.groupby("doc_id").added.agg(["mean", "sum", "size"])
    p = p[p.doc_id.isin(g[(g["mean"] <= 0.6) & (g["sum"] >= 1) & (g["size"] >= 4)].index)]
    us = pd.read_parquet(OUT / "frankenstein_units.parquet",
                         columns=["section_id", "heading", "text", "n_words", "divergence_rest"],
                         filters=[("country", "==", "us")])
    p = p.merge(us, on="section_id")
    from common.build import load_country
    vec = DIV.fit_language(["france"], load_country("france").LANGUAGE)
    fr = french_articles(vec)
    u = pd.concat([
        pd.DataFrame({"corpus": "us", "law": p.doc_id, "unit": p.section_id,
                      "text": p.heading.fillna("") + " " + p.text.fillna(""), "n_words": p.n_words,
                      "char_main": p.divergence_rest, "added": p.added, "reuse": p.reuse}),
        pd.DataFrame({"corpus": "france", "law": fr.dec, "unit": fr.dec + "#" + fr.label, "text": fr.text,
                      "n_words": fr.n_words, "char_main": fr.div_rest, "reason": fr.reason})], ignore_index=True)
    dep = pd.read_parquet(INPUTS / "alternative_measures.parquet")
    dep = dep[dep["sample"] == "labels"][["unit", "e5_rest", "e5_nn", "sw_nn", "added_sw", "reuse_sw"]]
    return u.merge(dep, on="unit", how="left")


def per_law(X, laws: np.ndarray, kind: str) -> np.ndarray:
    """Distance of each row from the rest of its law: 'rest' = 1 - cos(row, sum of the others), 'nn' = 1 - the
    largest cosine with any other row (isolation rather than distance from a centre). Rows are L2-normalised."""
    out = np.full(X.shape[0], np.nan)
    for law in np.unique(laws):
        idx = np.flatnonzero(laws == law)
        if len(idx) < 2:
            continue
        Xi = X[idx]
        K = Xi @ Xi.T
        K = K.toarray() if hasattr(K, "toarray") else np.asarray(K)
        if kind == "nn":
            np.fill_diagonal(K, -np.inf)
            out[idx] = 1 - K.max(1)
        else:
            dot = K.sum(1) - np.diag(K)
            S = np.asarray(Xi.sum(0)).ravel()
            rest_norm2 = (S @ S) - 2 * np.asarray(Xi @ S).ravel() + np.diag(K)
            out[idx] = 1 - dot / np.sqrt(np.maximum(rest_norm2, 1e-12))
    return out


def novel_vocab(texts: pd.Series, laws: np.ndarray) -> np.ndarray:
    """Share of a unit's word types (four letters or more) used nowhere else in its law."""
    toks = texts.str.lower().str.findall(r"[^\W\d_]{4,}").map(set)
    out = np.full(len(texts), np.nan)
    for law in np.unique(laws):
        idx = np.flatnonzero(laws == law)
        c = Counter(w for i in idx for w in toks.iat[i])
        for i in idx:
            s = toks.iat[i]
            out[i] = sum(c[w] == 1 for w in s) / len(s) if s else np.nan
    return out


def nmf_js(Xw, laws: np.ndarray) -> np.ndarray:
    """Jensen-Shannon distance between a unit's NMF topic mix (k = 40, fitted per corpus) and the rest of its law's."""
    from scipy.spatial.distance import jensenshannon
    from sklearn.decomposition import NMF
    W = NMF(n_components=40, init="nndsvda", random_state=7, max_iter=400).fit_transform(Xw)
    out = np.full(Xw.shape[0], np.nan)
    for law in np.unique(laws):
        idx = np.flatnonzero(laws == law)
        S = W[idx].sum(0)
        for i in idx:
            a, b = W[i], S - W[i]
            if a.sum() > 0 and b.sum() > 0:
                out[i] = jensenshannon(a / a.sum(), b / b.sum())
    return out


def measures(u: pd.DataFrame) -> pd.DataFrame:
    """Refit on each corpus (US units, French articles): character 4-grams and word 1-2-grams, numbers masked."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    u = u.copy()
    for corpus, g in u.groupby("corpus"):
        ix, laws = g.index.to_numpy(), g.law.to_numpy()
        clean = g.text.str.lower().str.replace(r"\d+", " # ", regex=True)
        Xc = TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 4), sublinear_tf=True, min_df=2,
                             max_df=0.5).fit_transform(clean)
        Xw = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_df=0.5).fit_transform(clean)
        u.loc[ix, "char_rest"], u.loc[ix, "char_nn"] = per_law(Xc, laws, "rest"), per_law(Xc, laws, "nn")
        u.loc[ix, "word_rest"], u.loc[ix, "word_nn"] = per_law(Xw, laws, "rest"), per_law(Xw, laws, "nn")
        u.loc[ix, "novel_vocab"] = novel_vocab(g.text, laws)
        u.loc[ix, "nmf_js"] = nmf_js(Xw, laws)
    u["length"] = u.n_words.astype(float)
    return u


def label_aucs(u: pd.DataFrame) -> pd.DataFrame:
    us, fr = u.corpus == "us", u.corpus == "france"
    tf = lambda s: s.astype("boolean").fillna(False).astype(bool)  # noqa: E731
    has = u.added_sw.notna()
    tests = [("US: added after introduction (TF-IDF label)", us & tf(u.added), us & ~tf(u.added)),
             ("US: text reused from another bill (TF-IDF label)", us & tf(u.reuse), us & ~tf(u.reuse)),
             ("US: added after introduction (Smith-Waterman label, sample)", has & tf(u.added_sw), has & ~tf(u.added_sw)),
             ("US: reused from another bill (Smith-Waterman, paper rule, sample)", has & tf(u.reuse_sw),
              has & ~tf(u.reuse_sw))]
    for lab, r in [("cavaliers (Art. 45)", "cavalier"), ("budget riders", "budget_rider"),
                   ("funnel violations", "funnel"), ("struck on the merits", "merits")]:
        tests.append((f"France: {lab}", fr & (u.reason == r), fr & (u.reason == "not struck")))
    rng = np.random.default_rng(7)
    return pd.DataFrame([{"test": t, "measure": m, **within_auc(u, "law", p, n, m, rng)}
                         for t, p, n in tests for m in MEASURES])


# %%
def main() -> None:
    cu = convergent()
    corr = correlations(cu)
    lu = measures(label_units())
    auc = label_aucs(lu)
    c = corr.set_index(["primary", "alternative"])
    w = auc.pivot(index="test", columns="measure", values="auc")[MEASURES].loc[list(dict.fromkeys(auc.test))]
    key = {"sw_rest_r": c.at[("tfidf_rest", "sw_rest"), "pearson"],
           "e5_rest_r": c.at[("tfidf_rest", "e5_rest"), "pearson"],
           "jsd_length_spearman": c.at[("n_words", "jsd_rest"), "spearman"],
           "sw_nn_cavaliers_auc": w.at["France: cavaliers (Art. 45)", "sw_nn"],
           "e5_rest_cavaliers_auc": w.at["France: cavaliers (Art. 45)", "e5_rest"],
           "char_main_cavaliers_auc": w.at["France: cavaliers (Art. 45)", "char_main"],
           "best_on_cavaliers": w.loc["France: cavaliers (Art. 45)"].drop("length").idxmax()}
    res = {"sample": {"units": len(cu), "laws": int(cu.doc_id.nunique()), "countries": int(cu.country.nunique())},
           "labels": {"us_units": int((lu.corpus == "us").sum()), "us_laws": int(lu[lu.corpus == "us"].law.nunique()),
                      "fr_articles": int((lu.corpus == "france").sum()), "sw_sample": int(lu.added_sw.notna().sum())},
           "key": key, "correlations": corr.to_dict("records"), "aucs": auc.to_dict("records")}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "alternative_measures.json").write_text(json.dumps(res, indent=1, default=float))
    L = ["# Alternative measures (5_paper/alternative_measures.py)", "",
         f"Convergence sample: {len(cu):,} units in {cu.doc_id.nunique()} laws, {cu.country.nunique()} jurisdictions. "
         f"Smith-Waterman rest-of-law divergence against the measure: r = {key['sw_rest_r']:.2f}; e5 against the "
         f"measure: r = {key['e5_rest_r']:.2f}; Jensen-Shannon divergence against section length: Spearman "
         f"{key['jsd_length_spearman']:.2f}.", "",
         f"Real labels: {res['labels']['us_units']:,} US units in {res['labels']['us_laws']} laws and "
         f"{res['labels']['fr_articles']:,} French articles. On cavaliers, Smith-Waterman AUC {key['sw_nn_cavaliers_auc']:.2f}, "
         f"e5 {key['e5_rest_cavaliers_auc']:.2f}, the measure {key['char_main_cavaliers_auc']:.2f}; best measure on "
         f"cavaliers: {key['best_on_cavaliers']}.", "",
         "## Correlations (convergence sample)", "", corr.round(3).to_markdown(index=False), "",
         "## Within-law AUC on the real labels", "", w.round(3).to_markdown(), "",
         "With intervals:", "", auc.round(3).to_markdown(index=False)]
    (RESULTS / "alternative_measures.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:5]))
    print(w.round(3).to_string())


if __name__ == "__main__":
    main()
