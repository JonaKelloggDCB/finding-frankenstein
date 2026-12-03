# %% [markdown]
# # Step 3: disjointedness scores (divergence of each unit from the rest of its law and from the law's title)
#
# Sections that act on the same object share vocabulary: defined terms, named bodies, the acts they amend. A unit's
# lexical distance from the rest of its law therefore stands in for the distance between their objects.
#
# **Representation.** TF-IDF over character 4-grams of the words left after stop-words are removed, so that word
# stems and compound parts match in inflected and compounding languages (Finnish, German, Estonian) as in English.
# Weights are fitted once per language, on an equal-sized sample of each jurisdiction's sections (at most 60,000
# operative sections each, drawn with seed 1), so that Germany does not set Austria's and Switzerland's weights.
#
# **Measures, per unit** (formal units get none):
# * divergence_rest   1 - cosine(unit, sum of the law's other non-formal units). Undefined for a law with one unit
#                     and identical for the two units of a law with two, so law scores need three.
# * divergence_title  1 - cosine(unit, the law's purpose title); NaN when the unit has no 4-gram features (number
#                     tables) or the title shares none with the vocabulary.
# * Length adjustment, in two stages within each jurisdiction (raw divergence falls mechanically with unit length
#   and with the number of units in a law): (1) the measure on a spline of log unit words, each law weighted
#   equally; (2) the law median of (1)'s residual on a spline of log title words (title) or log non-formal units
#   (rest). *_resid is the residual (mean 0 in each jurisdiction; for within-jurisdiction designs), *_adj adds back
#   the jurisdiction's prediction at a reference law (80-word unit, 10-word title, 10 units), *_dev is the unit's
#   resid minus its law's mean resid (needs 2 scored units for title, 3 for rest).
# * n_similar_families / boilerplate: the number of other law families in the jurisdiction with a near-identical unit
#   (word TF-IDF cosine >= 0.6, numbers masked; a family = laws whose titles differ only in numbers), and
#   boilerplate = 15 or more. Template text ("This Act binds the Crown", PAYGO statements) is kept and flagged.
#
# The law's degree of disjointedness (the median of divergence_rest_resid over its non-formal, non-boilerplate units)
# is computed in step 4.
#
# **Canada.** The published English weights were fitted with Canada's sections in the sample (consolidated text, not
# part of the dataset). ENGLISH_FIT_INCLUDES_CANADA = True reproduces the published scores exactly;
# `--without-canada` fits the English weights on the five English-language jurisdictions alone.
#
#     python 3_divergence.py                     (about 1.5 hours for all jurisdictions; needs output/sections, units)
#     python 3_divergence.py norway poland       some jurisdictions (a language's weights still use all its speakers)
#     python 3_divergence.py --without-canada

# %%
import gc
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from common.build import OPERATIVE, load_country, stop_words  # noqa: E402

OUT = Path(os.getenv("FRANKENSTEIN_OUT", ROOT / "output"))
JURISDICTIONS = ["australia", "austria", "czechia", "denmark", "estonia", "eu", "finland", "france", "germany",
                 "ireland", "italy", "netherlands", "norway", "poland", "spain", "switzerland", "uk", "us"]
ENGLISH_FIT_INCLUDES_CANADA = True
FIT_CAP = 60_000                      # operative sections per jurisdiction in a language's fitting sample
REF_UNIT, REF_TITLE, REF_NUNITS = 80, 10, 10
BOILERPLATE_SIM, BOILERPLATE_FAMILIES, BOILERPLATE_MIN_WORDS = 0.6, 15, 8


# %% [markdown]
# ## The vectorizer, one per language

# %%
WORD_RE = r"(?u)\b[^\W\d_]{2,}\b"


def fit_language(countries: list[str], language: str):
    """Character 4-gram TF-IDF fitted on up to FIT_CAP operative sections of each country of the language."""
    import re

    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
    texts: list[str] = []
    for c in countries:
        part = pd.read_parquet(OUT / "sections" / f"{c}.parquet", columns=["kind", "text"])
        part = part[part["kind"].isin(OPERATIVE)]
        texts += part.sample(min(FIT_CAP, len(part)), random_state=1)["text"].tolist()
    stop = stop_words(language)
    stop = set(ENGLISH_STOP_WORDS) if stop == "english" else set(stop)
    word = re.compile(WORD_RE)

    def drop_stop_words(text: str) -> str:
        return " ".join(w for w in word.findall((text or "").lower()) if w not in stop)

    return TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 4), preprocessor=drop_stop_words, sublinear_tf=True,
                           min_df=2, max_df=0.5, dtype=np.float32).fit(texts)


# %% [markdown]
# ## Distances

# %%
def title_distance(X, T) -> np.ndarray:
    """1 - cosine(unit, title); rows are L2-normalised, so the row-wise dot product is the cosine."""
    div = 1.0 - np.asarray(X.multiply(T).sum(axis=1)).ravel()
    div[np.asarray(T.sum(axis=1)).ravel() == 0] = np.nan   # the title shares no feature with the vocabulary
    return div


def rest_distance(X, doc_ids) -> np.ndarray:
    """1 - cosine(unit, sum of the law's other units), law by law (rows of a law must be contiguous). With unit rows
    x_i and S the sum of the law's rows: x_i.(S - x_i) = (K 1)_i - K_ii and |S - x_i|^2 = 1'K1 - 2 (K 1)_i + K_ii,
    where K is the law's Gram matrix."""
    out = np.full(X.shape[0], np.nan)
    ids = np.asarray(doc_ids)
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    for a, b in zip(starts, np.r_[starts[1:], len(ids)]):
        if b - a < 2:
            continue
        K = (X[a:b] @ X[a:b].T).toarray()
        row, diag = K.sum(axis=1), np.diag(K)
        num, den2 = row - diag, K.sum() - 2 * row + diag
        with np.errstate(invalid="ignore", divide="ignore"):
            cos = num / np.sqrt(den2 * diag)
        cos[(diag == 0) | (den2 <= 1e-12)] = np.nan
        out[a:b] = 1.0 - cos
    return out


def similar_families(text: pd.Series, title: pd.Series) -> np.ndarray:
    """Per unit: the number of other law families with a near-identical unit (word TF-IDF cosine >= 0.6)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    text = text.fillna("").reset_index(drop=True)
    ok = (text.str.split().str.len() >= BOILERPLATE_MIN_WORDS).to_numpy()
    out = np.zeros(len(text), dtype=np.int32)
    if ok.sum() < 2:
        return out
    clean = text[ok].str.lower().str.replace(r"\d+", " # ", regex=True)
    X = TfidfVectorizer(min_df=2, max_df=0.5, sublinear_tf=True, max_features=100_000,
                        dtype=np.float32).fit_transform(clean)
    family = (title.reset_index(drop=True)[ok].fillna("").str.lower()
              .str.replace(r"[^\w\s]|\d|_", " ", regex=True).str.split().str.join(" "))
    fam = pd.factorize(family)[0]
    idx = np.flatnonzero(ok)
    for a in range(0, X.shape[0], 3000):
        K = (X[a:a + 3000] @ X.T).tocoo()
        keep = (K.data >= BOILERPLATE_SIM) & (fam[K.row + a] != fam[K.col])
        pairs = pd.DataFrame({"r": K.row[keep] + a, "f": fam[K.col[keep]]}).drop_duplicates()
        counts = pairs.r.value_counts()
        out[idx[counts.index.to_numpy()]] = counts.to_numpy()
    return out


# %% [markdown]
# ## One jurisdiction: raw measures, then the two-stage length adjustment

# %%
def raw_measures(country: str, char) -> pd.DataFrame:
    d = pd.read_parquet(OUT / "units" / f"{country}.parquet",
                        columns=["country", "doc_id", "section_id", "section_index", "kind", "year", "law_type",
                                 "comparable", "purpose_title", "text", "n_words", "split", "formal"])
    X = char.transform(d.text.tolist())
    d["divergence_title"] = title_distance(X, char.transform(d.purpose_title.fillna("").tolist()))
    d["no_features"] = np.asarray(X.getnnz(axis=1)).ravel() == 0   # number tables, all-stop-word text
    d.loc[d.no_features, "divergence_title"] = np.nan
    keep = ~d.formal.to_numpy()
    body = d[keep]
    d["divergence_rest"] = np.nan
    d.loc[body.index, "divergence_rest"] = rest_distance(X[keep], body.doc_id.tolist())
    d.loc[d.formal, "divergence_title"] = np.nan
    d["n_units"] = d.doc_id.map(body.groupby("doc_id").size()).fillna(0).astype(int)    # non-formal units
    d["title_words"] = d.purpose_title.fillna("").str.split().str.len()
    d["n_similar_families"] = similar_families(d.text, d.purpose_title)
    d["boilerplate"] = d.n_similar_families >= BOILERPLATE_FAMILIES
    return d.drop(columns=["text", "purpose_title", "section_index"])


def two_stage(g: pd.DataFrame, y: str, x2: str, ref2: float) -> tuple[pd.Series, pd.Series]:
    """Stage 1 on unit length within laws, stage 2 on a law-level variable across laws (comparable laws train)."""
    import statsmodels.formula.api as smf
    g = g[g[y].notna() & (g.n_words > 0) & (g[x2] > 0)].copy()
    g["log_sw"], g["log_x2"], g["yy"] = np.log(g.n_words), np.log(g[x2]), g[y]
    train = g[g.comparable] if g.comparable.sum() >= 2000 else g
    m1 = smf.wls("yy ~ cr(log_sw, df=4)", data=train, weights=1 / train.groupby("doc_id").doc_id.transform("size")).fit()
    s_lo, s_hi = train.log_sw.min(), train.log_sw.max()
    g["r1"] = g.yy - m1.predict(g.assign(log_sw=g.log_sw.clip(s_lo, s_hi)))
    law = g.groupby("doc_id").agg(r1=("r1", "median"), log_x2=("log_x2", "first"),
                                  comparable=("comparable", "first")).reset_index()
    ltrain = law[law.comparable] if law.comparable.sum() >= 200 else law
    m2 = smf.ols("r1 ~ cr(log_x2, df=4)", data=ltrain).fit()
    lo, hi = ltrain.log_x2.min(), ltrain.log_x2.max()
    law["eff"] = m2.predict(law.assign(log_x2=law.log_x2.clip(lo, hi)))
    resid = g.r1 - g.doc_id.map(law.set_index("doc_id").eff)
    ref1 = float(m1.predict(pd.DataFrame({"log_sw": [np.clip(np.log(REF_UNIT), s_lo, s_hi)]})).iloc[0])
    ref = float(m2.predict(pd.DataFrame({"log_x2": [np.clip(np.log(ref2), lo, hi)]})).iloc[0])
    return resid, resid + ref1 + ref


def adjust(d: pd.DataFrame) -> pd.DataFrame:
    for y, x2, ref, n_min in (("divergence_title", "title_words", REF_TITLE, 2),
                              ("divergence_rest", "n_units", REF_NUNITS, 3)):
        resid, adj = two_stage(d, y, x2, ref)
        d[f"{y}_resid"], d[f"{y}_adj"] = resid, adj      # aligned on the index; NaN where the measure is missing
        by_law = d.groupby("doc_id")[f"{y}_resid"]
        d[f"{y}_dev"] = (d[f"{y}_resid"] - by_law.transform("mean")).where(by_law.transform("count") >= n_min)
    return d


# %%
def main(countries: list[str]) -> None:
    (OUT / "divergence").mkdir(parents=True, exist_ok=True)
    language = {c: load_country(c).LANGUAGE for c in countries}
    for lang in sorted(set(language.values())):
        group = sorted(c for c in JURISDICTIONS if load_country(c).LANGUAGE == lang)    # every speaker fits the weights
        if lang == "en" and ENGLISH_FIT_INCLUDES_CANADA:
            group = sorted(group + ["canada"])
        char = fit_language(group, lang)
        for c in (c for c in countries if language[c] == lang):
            d = adjust(raw_measures(c, char))
            d.to_parquet(OUT / "divergence" / f"{c}.parquet", index=False)
            print(f"{c}: {len(d):,} units, {d.divergence_rest.notna().sum():,} scored, "
                  f"{d.boilerplate.mean():.1%} boilerplate", flush=True)
            gc.collect()
        del char


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="divergence scores, per jurisdiction")
    ap.add_argument("countries", nargs="*", default=JURISDICTIONS)
    ap.add_argument("--without-canada", action="store_true",
                    help="fit the English weights on the five English-language jurisdictions only")
    a = ap.parse_args()
    if a.without_canada:
        ENGLISH_FIT_INCLUDES_CANADA = False
    main(a.countries)
