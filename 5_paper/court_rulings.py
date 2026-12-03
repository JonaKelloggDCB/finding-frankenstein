# %% [markdown]
# # Section 5, "Court rulings" and "The section level"; Table 3; Figure A2
#
# Labels with their own legal or historical definition, against which the measure is checked:
#
# * **French cavaliers.** Articles the Conseil constitutionnel struck under Article 45 (no link, even indirect, with
#   the bill), and, as checks that should not score high, articles struck for other reasons. A struck article never
#   reaches the promulgated law, so the 56 reviewed laws are scored on the text Parliament adopted. At the law level:
#   do the 15 laws with cavaliers score higher than the 41 without, and does removing the cavaliers lower a law's
#   score more often than removing as many random articles? At the section level: Figure A2's French rows and
#   Table 3, where the measure is set against e5 embeddings and two Claude models.
# * **US sections added after introduction** (115th-116th Congress): enacted sections not found in the bill as
#   introduced, and text reused from other introduced bills (Figure A2).
# * **Italian Constitutional Court**: seven provisions struck under Article 77(2) as unrelated to their decree.
# * **Hitchhikers** (Casas, Denny and Wilkerson 2020): bills enacted inside another law, 110th-113th Congress.
#
# Everything is scored with the build's character 4-gram TF-IDF (raw divergence: every comparison is within one law).
#
#     python 5_paper/court_rulings.py              (about two minutes)
#
# Writes `output/paper/court_rulings.json`, `output/paper/court_rulings.md` and
# `output/paper/figures/fig_div_reallabels_rest.png`.
#
# **Deposited inputs** (`5_paper/inputs/`), copied from the law-scraper project, because they cannot be rebuilt from
# the dataset:
#
# * `cavaliers_articles.parquet`: the 5,180 articles of the 56 adopted texts (texte adopté, Assemblée nationale) that
#   the Conseil reviewed, split into articles, with the reason each struck article was struck (from the decisions).
#   The working script `validate_cavaliers.py` fetched and split them; struck articles exist only in these texts.
# * `cavaliers_scores.csv`: per article of the 15 laws with cavaliers, the scores of four LLM runs (Claude Haiku and
#   Sonnet, each with a neutral prompt and with the court's own test; one fresh agent per law, articles cut at 250
#   words, prompts in law-scraper's `cavaliers_race.py`) and the e5 divergences (multilingual-e5-small, rest of law
#   and title). LLM runs cannot be repeated exactly; e5 needs the model.
# * `us_provenance.csv`: for each enacted US unit of the 115th-116th Congresses, its best match in the law's own bill
#   as introduced and in any other introduced bill (word TF-IDF cosine over every GovInfo bill version; law-scraper's
#   `validate_provenance.py`); added = no match of 0.5 in its own bill, reuse = a match of 0.5 in another.
# * `hitchhikers.csv`: units of the 110th-113th Congress host laws, matched to Casas et al.'s hitchhiker bills
#   (law-scraper's `find_hitchhikers.py`), with both bills' CAP major topics from the Congressional Bills Project and
#   the e5 divergences.
#
# The Italian rulings are listed in this file (CASES), read from giurcost.org on 19 November 2026.
#
# The random draws follow the working scripts (seed 7 for the intervals, 11 for the placebo removals), in the same
# order, so the intervals reproduce theirs.

# %%
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paper_data import NAMES, OUT, RESULTS, ROOT  # noqa: E402

INPUTS = HERE / "inputs"
MIN_UNITS = 5


def _divergence_module():
    spec = importlib.util.spec_from_file_location("divergence", ROOT / "3_divergence.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


DIV = _divergence_module()
from common.build import is_formal  # noqa: E402


def within_auc(d: pd.DataFrame, law: str, pos: pd.Series, neg: pd.Series, col: str, rng, rprec: bool = False) -> dict:
    """Per law, P(a labelled unit scores above an unlabelled one), ties half; averaged over laws weighted by labelled
    units; 95% interval from 2,000 bootstrap draws of laws. R-precision: the share of labelled units among the law's
    k highest-scored units, k = its labelled units."""
    rows = []
    for _, g in d.groupby(law):
        p = g.loc[pos[g.index], col].dropna().to_numpy(float)
        n = g.loc[neg[g.index], col].dropna().to_numpy(float)
        if len(p) and len(n):
            top = (g[col].rank(ascending=False, method="first") <= len(p)) & pos[g.index]
            rows.append(((p[:, None] > n).mean() + 0.5 * (p[:, None] == n).mean(), top.sum() / len(p), len(p)))
    a = np.array(rows)
    bs = [np.average(a[i, 0], weights=a[i, 2]) for i in (rng.integers(0, len(a), len(a)) for _ in range(2000))]
    out = {"auc": float(np.average(a[:, 0], weights=a[:, 2])), "lo": float(np.percentile(bs, 2.5)),
           "hi": float(np.percentile(bs, 97.5)), "laws": len(a), "n": int(a[:, 2].sum())}
    if rprec:
        out["rprec"] = float(np.average(a[:, 1], weights=a[:, 2]))
    return out


def pair_auc(pos, neg) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    return float(((pos[:, None] > neg).sum() + 0.5 * (pos[:, None] == neg).sum()) / (len(pos) * len(neg)))


# %% [markdown]
# ## French cavaliers: the adopted texts

# %%
def french_articles(char) -> pd.DataFrame:
    a = pd.read_parquet(INPUTS / "cavaliers_articles.parquet")
    titles = pd.read_parquet(OUT / "frankenstein_laws.parquet", columns=["doc_id", "purpose_title"]) \
        .set_index("doc_id").purpose_title.fillna("")
    parts = []
    for dec, g in a.groupby("dec", sort=False):
        doc = g.doc_id.iloc[0]
        X = char.transform(g.text.tolist())
        parts.append(g.assign(n_words=g.text.str.split().str.len(),
                              div_title=DIV.title_distance(X, char.transform([titles.get(doc, "")] * len(g))),
                              div_rest=DIV.rest_distance(X, [doc] * len(g))))
    return pd.concat(parts)


def french_labels(a: pd.DataFrame) -> list[dict]:
    """Figure A2, French rows: each kind of struck article against the untouched articles of its law."""
    rng = np.random.default_rng(7)
    a = a.reset_index(drop=True)
    neg = a.reason == "not struck"
    out = []
    for test, reason in [("France: cavaliers (Art. 45)", "cavalier"), ("France: budget riders", "budget_rider"),
                         ("France: funnel violations", "funnel"), ("France: struck on the merits", "merits")]:
        for m, col in (("rest", "div_rest"), ("title", "div_title")):
            out.append({"test": test, "measure": m, **within_auc(a, "dec", a.reason == reason, neg, col, rng)})
    return out


def law_median(X) -> float:
    K = (X @ X.T).toarray()
    k1, kii, tot = K.sum(1), np.diag(K), K.sum()
    den = np.sqrt(np.clip(tot - 2 * k1 + kii, 0, None))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(den > 0, 1 - (k1 - kii) / den, np.nan)
    r = r[~np.isnan(r)]
    return float(np.median(r)) if len(r) >= MIN_UNITS else np.nan


def race_units(a: pd.DataFrame) -> pd.DataFrame:
    """The 15 laws with cavaliers; articles struck for other reasons than relatedness or budget are dropped, so that
    cavaliers are compared with untouched articles; n numbers the rest (the LLMs saw these numbers)."""
    has = a.groupby("dec").reason.apply(lambda r: (r == "cavalier").any())
    u = a[a.dec.isin(has[has].index) & a.reason.isin(["not struck", "cavalier", "budget_rider"])].copy()
    u["n"] = u.groupby("dec").cumcount() + 1
    return u.reset_index(drop=True)


def french_law_level(a: pd.DataFrame, u: pd.DataFrame, char) -> dict:
    """The 15 laws with cavaliers against the 41 without; and the 15 with and without their cavaliers, against a
    placebo that removes as many random untouched articles (20 draws per law)."""
    deg = a.groupby("dec").apply(lambda g: pd.Series({
        "degree": (lambda s: float(np.median(s)) if len(s) >= MIN_UNITS else np.nan)(g.div_rest.dropna().to_numpy()),
        "has": bool((g.reason == "cavalier").any())}), include_groups=False)
    rng = np.random.default_rng(11)
    falls, placebo = [], []
    for dec, g in u.sort_values(["dec", "n"]).groupby("dec"):
        g = g.reset_index(drop=True)
        X = char.transform(g.text.fillna("").tolist())
        ok = np.asarray(X.getnnz(axis=1)).ravel() > 0
        cav = (g.reason == "cavalier").to_numpy()
        with_ = law_median(X[np.flatnonzero(ok)])
        falls.append(law_median(X[np.flatnonzero(ok & ~cav)]) < with_)
        p = []
        for _ in range(20):
            drop = rng.choice(np.flatnonzero(ok & ~cav), min(int(cav.sum()), int((ok & ~cav).sum()) - MIN_UNITS),
                              replace=False)
            m = ok.copy()
            m[drop] = False
            p.append(law_median(X[np.flatnonzero(m)]) < with_)
        placebo.append(p)
    return {"laws_with": int(deg.has.sum()), "laws_without": int((~deg.has.astype(bool)).sum()),
            "auc_with_vs_without": pair_auc(deg.degree[deg.has.astype(bool)], deg.degree[~deg.has.astype(bool)]),
            "falls_without_cavaliers": int(np.sum(falls)), "of": len(falls),
            "falls_in_placebo": float(np.mean(np.array(placebo, float).mean(axis=0)))}


# %% [markdown]
# ## Table 3: the measure, embeddings and LLMs on the cavaliers

# %%
METHODS = {"div_rest": "Rest-of-law divergence (this paper)", "div_title": "Title divergence",
           "e5_rest": "Embeddings (e5), rest of law", "e5_title": "Embeddings (e5), title",
           "llm_claude-haiku": "Claude Haiku, court's test", "llm_claude-haiku-neutral": "Claude Haiku",
           "llm_claude-sonnet": "Claude Sonnet, court's test", "llm_claude-sonnet-neutral": "Claude Sonnet"}


def table3(u: pd.DataFrame) -> list[dict]:
    s = pd.read_csv(INPUTS / "cavaliers_scores.csv").pivot_table(index=["dec", "n"], columns="method", values="score")
    u = u.merge(s.reset_index(), on=["dec", "n"], how="left")
    u["cavalier"] = u.reason == "cavalier"
    u["formal"] = [is_formal(None, t, n) for t, n in zip(u.text, u.n_words)]
    keep = ~u.formal & (u.n_words >= 20)            # as the dataset's units: formal and very short articles out
    rng = np.random.default_rng(7)
    out = []
    for label, d in (("all articles", u), ("formal and <20-word articles dropped", u[keep])):
        for m in METHODS:
            x = d[d.dec.isin(d.dropna(subset=[m]).dec)].dropna(subset=[m]).reset_index(drop=True)
            out.append({"articles": label, "method": m, "n_articles": len(x),
                        **within_auc(x, "dec", x.cavalier, ~x.cavalier, m, rng, rprec=True)})
    return out


# %% [markdown]
# ## US: sections added after introduction, and hitchhikers

# %%
def us_units() -> pd.DataFrame:
    return pd.read_parquet(OUT / "frankenstein_units.parquet", columns=["section_id", "divergence_rest", "divergence_title"],
                           filters=[("country", "==", "us")])


def us_provenance(units: pd.DataFrame) -> list[dict]:
    """Laws whose introduced bill is really the base (at most 60% of units added, at least one, four or more units)."""
    p = pd.read_csv(INPUTS / "us_provenance.csv").merge(units, on="section_id", how="left")
    g = p.groupby("doc_id").added.agg(["mean", "sum", "size"])
    b = p[p.doc_id.isin(g[(g["mean"] <= 0.6) & (g["sum"] >= 1) & (g["size"] >= 4)].index)].reset_index(drop=True)
    rng = np.random.default_rng(7)
    return [{"test": test, "measure": m, **within_auc(b, "doc_id", b[flag], ~b[flag], col, rng)}
            for test, flag in (("US: added after introduction", "added"), ("US: text reused from another bill", "reuse"))
            for m, col in (("rest", "divergence_rest"), ("title", "divergence_title"))]


def hitchhikers(units: pd.DataFrame) -> dict:
    h = pd.read_csv(INPUTS / "hitchhikers.csv").merge(units, on="section_id", how="left").reset_index(drop=True)
    rng = np.random.default_rng(7)
    out = {m: within_auc(h.dropna(subset=[m]).reset_index(drop=True), "doc_id",
                         h.dropna(subset=[m]).reset_index(drop=True).hitchhiker,
                         ~h.dropna(subset=[m]).reset_index(drop=True).hitchhiker, m, rng, rprec=True)
           for m in ("divergence_rest", "e5_rest")}
    hh = h[h.hitchhiker]
    out["units"], out["hitchhiker_units"], out["host_laws"] = len(h), len(hh), int(h.doc_id.nunique())
    out["share_on_host_topic"] = float(1 - hh.offtopic.mean())
    bills = hh.drop_duplicates(["doc_id", "hh_bill"])
    out["bills"], out["bills_on_host_topic"] = len(bills), float(1 - bills.offtopic.mean())
    return out


# %% [markdown]
# ## Italian Constitutional Court, Article 77(2)
#
# Provisions Parliament inserted when converting a decree-law, which the Court struck (or upheld) as unrelated to the
# decree. Each inserted block of the conversion annex is split into its articles or paragraphs; a provision's
# distance from the whole decree is ranked among the other inserted units of the same level in its law (and,
# second, among the decree's own articles, each left out of the decree, plus the inserted units).

# %%
P = "italy.normattiva."
# (ruling, outcome, conversion law, decree, article amended or None for a new article, inserted provision)
CASES = [
    ("22/2012 + 245/2022", "struck", "legge-2011-02-26-10", "decreto-legge-2010-12-29-225", "2", "2-quater"),
    ("32/2014", "struck", "legge-2006-02-21-49", "decreto-legge-2005-12-30-272", None, "Art. 4-bis"),
    ("32/2014", "struck", "legge-2006-02-21-49", "decreto-legge-2005-12-30-272", None, "Art. 4-vicies ter"),
    ("94/2016", "struck", "legge-2006-02-21-49", "decreto-legge-2005-12-30-272", None, "Art. 4-quater"),
    ("154/2015", "struck", "legge-2008-02-28-31", "decreto-legge-2007-12-31-248", "26", "7-ter"),
    ("247/2019", "struck", "legge-2018-12-17-136", "decreto-legge-2018-10-23-119", None, "Art. 25-septies"),
    ("113/2023", "struck", "legge-2018-12-01-132", "decreto-legge-2018-10-04-113", None, "Art. 29-bis"),
    ("251/2014", "upheld", "legge-2005-12-02-248", "decreto-legge-2005-09-30-203", None, "Art. 11-nonies"),
    ("226/2019", "upheld", "legge-2010-08-04-127", "decreto-legge-2010-07-06-103", None, "Art. 1-bis"),
    ("44/2025", "upheld", "legge-2018-09-21-108", "decreto-legge-2018-07-25-91", None, "Art. 4-bis"),
    ("44/2025", "upheld", "legge-2023-12-15-191", "decreto-legge-2023-10-18-145", "13", "1-bis"),
]
INSERT = re.compile(r"(inserit|aggiunt|premess)\w*", re.I)       # "is inserted / added / put before"
MIN_WORDS = 25
ARTCTX = re.compile(r"[Aa]ll'articolo\s+(\d+[\w-]*(?:\s+(?:bis|ter|quater|quinquies|sexies|septies|octies|novies|decies))?)")
SUF = (r"(?:-?\s?(?:bis|ter|quater|quinquies|sexies|septies|octies|novies|decies|undecies|duodecies|terdecies|"
       r"quaterdecies|quinquiesdecies|sexiesdecies|septiesdecies|duodevicies|undevicies|vicies|tricies)"
       r"(?:\s(?:semel|bis|ter|quater|quinquies|sexies|septies|octies|novies))?)?")
ART_H = re.compile(r"(?i)(?:^|(?<=[\.»\);:]\s))\s*art(?:icolo)?\.?\s*\d+" + SUF + r"\b")
COM_H = re.compile(r"(?:^|(?<=[\.»\);:]\s))\s*\d+" + SUF + r"\.\s")


def key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def guillemets(annex: str) -> str:
    """Older annexes (to about 2011) quote with plain '"': a quote right after a colon opens a passage, any other
    closes one. Converted to « » so that nesting can be tracked."""
    if "«" in annex:
        return annex
    return "".join(("«" if annex[:k].rstrip().endswith(":") else "»") if ch == '"' else ch for k, ch in enumerate(annex))


def blocks(annex: str) -> list[dict]:
    """Top-level «» blocks that the annex inserts, with the article they amend (for inserted paragraphs)."""
    a = guillemets(annex)
    out, depth, start, top = [], 0, 0, list(a)
    for k, ch in enumerate(a):
        if ch == "«":
            if depth == 0:
                start = k
            depth += 1
        elif ch == "»" and depth:
            depth -= 1
            if depth == 0:
                for j in range(start + 1, k):
                    top[j] = " "            # quoted text masked, so the article amended is read from instructions
                body = a[start + 1:k]
                lead = a[max(0, start - 160):start]
                lead = lead[lead.rfind(";") + 1:] if ";" in lead else lead
                if INSERT.search(lead) and len(body.split()) >= MIN_WORDS:
                    ctx = ARTCTX.findall("".join(top[:start]))
                    out.append(dict(start=start, article=ctx[-1] if ctx else None, body=body))
    return out


def inserted_units(annex: str) -> list[dict]:
    """Each inserted block split into its articles ('art') and paragraphs ('comma'), at quotation depth 0."""
    out = []
    for b in blocks(annex):
        body, depth, mask = b["body"], 0, []
        for ch in body:
            if ch == "«":
                depth += 1
            mask.append(depth)
            if ch == "»" and depth:
                depth -= 1
        for level, rx in [("art", ART_H), ("comma", COM_H)]:
            heads = [m for m in rx.finditer(body) if mask[m.start()] == 0]
            if level == "comma":   # an article heading also ends a paragraph
                heads = sorted(heads + [m for m in ART_H.finditer(body) if mask[m.start()] == 0], key=lambda m: m.start())
            for i, m in enumerate(heads):
                if level == "comma" and ART_H.match(m.group()):
                    continue
                text = body[m.start():heads[i + 1].start() if i + 1 < len(heads) else len(body)]
                if len(text.split()) >= 15:
                    out.append(dict(level=level, article=b["article"], label=key(m.group()), body=text))
    return out


def italy_court(char) -> dict:
    s = pd.read_parquet(OUT / "sections" / "italy.parquet", columns=["doc_id", "kind", "text"])
    rows = []
    for conv in sorted({c[2] for c in CASES}):
        dec = next(c[3] for c in CASES if c[2] == conv)
        D = s[(s.doc_id == P + dec) & (s.kind == "section")].text.fillna("").tolist()
        XD = char.transform(D)
        own = DIV.rest_distance(XD, [dec] * len(D))                  # decree articles, each against the rest
        whole = np.asarray(XD.sum(0)).ravel()
        whole /= np.linalg.norm(whole)
        bl = pd.DataFrame(inserted_units(" ".join(s[(s.doc_id == P + conv) & (s.kind == "annex")].text.fillna(""))))
        for ruling, outcome, _, _, art, k in [c for c in CASES if c[2] == conv]:
            row = dict(ruling=ruling, outcome=outcome, law=conv, provision=(f"art. {art}, " if art else "") + k,
                       found=False)
            if not bl.empty:
                bl["distance"] = 1 - char.transform(bl.body.tolist()) @ whole
                pool = bl[bl.level == ("comma" if art else "art")]
                hit = pool[(pool.label == key(k)) & ((pool.article.fillna("").map(key) == key(art)) if art else True)]
                if not hit.empty:
                    h = hit.iloc[0]
                    both = np.r_[own, pool.distance.to_numpy()]
                    row.update(found=True, units_in_law=len(pool), words=len(h.body.split()),
                               percentile=float(pool.distance.rank(pct=True)[h.name]),
                               pct_vs_text=float((both < h.distance).mean() + 0.5 * (both == h.distance).mean()))
            rows.append(row)
    r = pd.DataFrame(rows)
    st = r[r.found & (r.outcome == "struck")]
    return {"cases": r.to_dict("records"), "struck_found": len(st), "rulings": int(st.ruling.nunique()),
            "laws": int(st.law.nunique()), "percentile_mean": float(st.percentile.mean()),
            "percentile_mean_rounded": float(st.percentile.round(2).mean()),
            "pct_vs_text_mean": float(st.pct_vs_text.mean())}


# %% [markdown]
# ## Figure A2 and the summary

# %%
FIG_ORDER = ["France: cavaliers (Art. 45)", "France: budget riders", "US: added after introduction",
             "France: struck on the merits", "US: text reused from another bill", "France: funnel violations"]


def figure(labels: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, surface, ink, ink2, grid = "#2a78d6", "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": ink2, "axes.labelcolor": ink2, "xtick.color": ink2,
                         "ytick.color": ink2, "text.color": ink, "figure.facecolor": surface,
                         "axes.facecolor": surface, "savefig.facecolor": surface})
    t = labels[labels.measure == "rest"].set_index("test")
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.axvline(0.5, color=ink2, lw=0.8, ls=":")
    for i, test in enumerate(FIG_ORDER):
        r, yy = t.loc[test], len(FIG_ORDER) - 1 - i
        ax.plot([r.lo, r.hi], [yy, yy], color=blue, lw=1.6, solid_capstyle="round")
        ax.scatter(r.auc, yy, color=blue, marker="o", s=24, zorder=3, edgecolor=surface, lw=0.7)
    ax.set_yticks(range(len(FIG_ORDER)),
                  [f"{o}  (n={int(t.loc[o, 'n'])}, {int(t.loc[o, 'laws'])} laws)" for o in FIG_ORDER][::-1])
    ax.set_xlim(0, 1)
    ax.axhline(2.5, color=grid, lw=0.8)
    ax.text(0.01, 2.62, "should score high", ha="left", fontsize=6.5, color=ink2)
    ax.text(0.01, 2.38, "should not score high", ha="left", fontsize=6.5, color=ink2, va="top")
    ax.set_xlabel("Within-law AUC with 95% interval (clustered by law)")
    ax.set_ylim(-0.6, len(FIG_ORDER) - 0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color=grid, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS / "figures" / "fig_div_reallabels_rest.png", dpi=300)
    plt.close(fig)


def main() -> None:
    from paper_data import JURISDICTIONS
    from common.build import load_country
    vec = {lang: DIV.fit_language(sorted(c for c in JURISDICTIONS if load_country(c).LANGUAGE == lang), lang)
           for lang in ("fr", "it")}
    a = french_articles(vec["fr"])
    race = race_units(a)
    units = us_units()
    res = {"french_labels": french_labels(a), "french_laws": french_law_level(a, race, vec["fr"]),
           "table3": table3(race), "us_labels": us_provenance(units), "hitchhikers": hitchhikers(units),
           "italy": italy_court(vec["it"]),
           "articles": {"laws": int(a.dec.nunique()), "articles": len(a), "race_laws": int(race.dec.nunique()),
                        "race_articles": len(race), "cavaliers": int((race.reason == "cavalier").sum())}}
    labels = pd.DataFrame(res["french_labels"] + res["us_labels"])
    figure(labels)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "court_rulings.json").write_text(json.dumps(res, indent=1, default=str))

    fl, it, hh, ar = res["french_laws"], res["italy"], res["hitchhikers"], res["articles"]
    t3 = pd.DataFrame(res["table3"])
    t3 = t3.assign(cell=t3.apply(lambda r: f"{r.auc:.2f} [{r.lo:.2f}, {r.hi:.2f}]", axis=1))
    w = t3[t3.articles == "all articles"].set_index("method")
    rows = []
    for m, court in (("div_rest", None), ("e5_rest", None), ("llm_claude-haiku-neutral", "llm_claude-haiku"),
                     ("llm_claude-sonnet-neutral", "llm_claude-sonnet")):
        rows.append(f"| {METHODS[m]} | {w.at[m, 'cell']} | {w.at[m, 'rprec']:.2f} | "
                    f"{w.at[court, 'auc']:.2f} |" if court else f"| {METHODS[m]} | {w.at[m, 'cell']} | {w.at[m, 'rprec']:.2f} | -- |")
    drop = t3[t3.articles != "all articles"].set_index("method").auc - w.auc
    L = ["# Court rulings and the section level (5_paper/court_rulings.py)", "",
         f"French laws reviewed by the Conseil constitutionnel: {ar['laws']} adopted texts, {ar['articles']:,} articles. "
         f"The {fl['laws_with']} with cavaliers against the {fl['laws_without']} without: law-level AUC "
         f"{fl['auc_with_vs_without']:.2f}. Removing the cavaliers lowers the law score in {fl['falls_without_cavaliers']} "
         f"of {fl['of']} laws; removing as many random articles, in {100 * fl['falls_in_placebo']:.0f}% (20 draws per law).", "",
         f"## Table 3 ({ar['race_laws']} laws, {ar['cavaliers']} cavaliers, {ar['race_articles']:,} articles)", "",
         "| Method | AUC [95% CI] | R-precision | AUC, court's test |", "|---|---|---|---|"] + rows + [
         "", f"Dropping formal and very short articles ({len(race_units(a)) - int(t3[(t3.articles != 'all articles') & (t3.method == 'div_rest')].n_articles.iloc[0])}) "
         f"changes no estimate by more than {drop.abs().max():.3f}.", "",
         "All methods:", "", t3[["articles", "method", "auc", "lo", "hi", "rprec", "laws", "n"]].round(3).to_markdown(index=False), "",
         "## Figure A2 (within-law AUC, 95% interval from a bootstrap over laws)", "",
         labels.round(3).to_markdown(index=False), "",
         f"## Italian Constitutional Court", "",
         f"{it['struck_found']} struck provisions from {it['rulings']} rulings in {it['laws']} conversion laws: mean "
         f"percentile among the law's inserted units {it['percentile_mean']:.3f} ({it['percentile_mean_rounded']:.3f} "
         f"from percentiles rounded to two places, as the working script printed them); among the decree's articles and "
         f"the inserted units {it['pct_vs_text_mean']:.3f}.", "",
         pd.DataFrame(it["cases"]).round(3).to_markdown(index=False), "",
         "## Hitchhikers", "",
         f"{hh['hitchhiker_units']:,} hitchhiker units in {hh['host_laws']} host laws ({hh['units']:,} units). Within-law "
         f"AUC: rest-of-law divergence {hh['divergence_rest']['auc']:.2f} [{hh['divergence_rest']['lo']:.2f}, "
         f"{hh['divergence_rest']['hi']:.2f}], e5 {hh['e5_rest']['auc']:.2f}. Hitchhiker units whose bill shares the host "
         f"bill's CAP major topic: {100 * hh['share_on_host_topic']:.0f}% (hitchhiker bills: "
         f"{100 * hh['bills_on_host_topic']:.0f}% of {hh['bills']})."]
    (RESULTS / "court_rulings.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:12]))


if __name__ == "__main__":
    main()
