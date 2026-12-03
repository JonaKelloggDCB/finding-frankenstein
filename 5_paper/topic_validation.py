# %% [markdown]
# # Section 3.4 and Appendix C: validating the topic codes; Figure A3; title divergence in Appendix B
#
# CAP v5 codes every section title-blind. Its codes are checked on a held-out sample of 56 laws from ten jurisdictions
# (605 non-formal units; 388 of them also coded by two LLMs, Claude Sonnet and Haiku, title-blind, with a codebook
# that summarises the CAP master codebook), and at scale:
#
# * **Sections** (Figure A3b): Cohen's kappa of v5, the keyword lexicon and the two LLMs (law-scraper's
#   `validate_topics.py score`).
# * **Whole laws** (Figure A3a): each LLM reads a law as one running text, title withheld, and gives its topic mix;
#   the mix implied by v5's section codes is compared with it (`validate_whole_law.py score`).
# * **Translation**: a round trip through German (120 English sections), and v5 on the original language against v5
#   on an English translation (the translation pilot, `translation_calibration/zs.py`).
# * **Environment and energy**: the codes Section 6.2 relies on, on the held-out sample, against the lexicon at scale
#   (Australia, Ireland and the UK; the lexicon check in law-scraper's `left_green.py`) and in tariff tables
#   (`tariff_check.py`).
# * **Title divergence** (Appendix B): sections whose topic differs from their title's are more divergent from the
#   title within their law (`validate_mismatch.py score`).
#
#     python 5_paper/topic_validation.py        (about two minutes; the tariff check reads every unit's text)
#
# Writes `output/paper/topic_validation.json`, `output/paper/topic_validation.md` and
# `output/paper/figures/topic_validation.pdf` (Figure A3).
#
# **Deposited inputs** (`5_paper/inputs/`), copied from law-scraper's `eval/topic_validation/` and
# `data/analysis/translation_calibration/`; no texts:
#
# * `topic_sample.parquet`: the 605 units of the held-out sample (drawn with seed 20261118 by
#   `validate_topics.py sample` from law-scraper's November build), with v5's code on the English text (original or
#   Claude translation; the translations are not deposited), v5 before and after the round trip through German, the
#   keyword lexicon's topic weights (the lexicon is law-scraper's `analysis/taxonomy.py`, not part of this package),
#   the fiscal flag of law-scraper's `analysis/fiscal.py` on the English text, and the law title's codes (v5 on the
#   English title: top code and any code with p >= 0.2; Claude Opus: one or more codes).
# * `topic_llm_codes.csv`: the LLM section codes (`kind == "section"`; coder `sonnet` and `haiku` on the original text,
#   `sonnet_en` and `haiku_en` on the English translation of non-English units) and the whole-law topic mixes
#   (`kind == "whole_law"`, percent per CAP code).
# * `topic_checks_at_scale.parquet`: the keyword lexicon's top topic for the 49,861 coded Australian, Irish and UK
#   sections where it has a signal (`sample == "lexicon"`), and the 2,199 sections of the translation pilot
#   (`sample == "translation_pilot"`, eleven languages): v5 on the original, v5 on a Claude Sonnet translation, and
#   Sonnet's code of the original text.
#
# LLM codes cannot be repeated exactly. The random draws follow the working scripts (seed 20261119 for the whole-law
# baselines and intervals, 3 for the title-divergence intervals).

# %%
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paper_data import GREEN, JURISDICTIONS, NAMES, OUT, RESULTS  # noqa: E402

INPUTS = HERE / "inputs"
SEED = 20261119
CODERS = ("sonnet", "haiku")
MTB = "us.govinfo.plaw-115publ239"        # Miscellaneous Tariff Bill Act of 2018


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    u = pd.read_parquet(INPUTS / "topic_sample.parquet")
    u["v5f"] = np.where(u.fiscal, 1, u.v5)            # fiscal recode: fiscal sections -> Macroeconomics (1)
    c = pd.read_csv(INPUTS / "topic_llm_codes.csv")
    ai = c[c.kind == "section"][["uid", "coder", "topic", "topic2", "confidence"]].reset_index(drop=True)
    ai["topic"] = ai.topic.astype(int)
    sh = c[c.kind == "whole_law"][["doc_id", "coder", "topic", "pct"]]
    sh = sh.assign(topic=sh.topic.astype(int))
    return u, ai, sh


def ai_english(ai: pd.DataFrame, u: pd.DataFrame) -> pd.DataFrame:
    """LLM codes on English text: originals for English units, codes of the translation for the rest."""
    eng = set(u.uid[u.language == "English"])
    a = ai[ai.coder.isin(["sonnet_en", "haiku_en"]) | (ai.coder.isin(CODERS) & ai.uid.isin(eng))].copy()
    a["coder"] = a.coder.str.replace("_en", "", regex=False)
    return a


def kappa(a, b) -> tuple[float, float]:
    a, b = np.asarray(a, int), np.asarray(b, int)
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in set(a) | set(b))
    return float(po), float((po - pe) / (1 - pe))


def kappa_ci(a, b) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    a, b = np.asarray(a, int), np.asarray(b, int)
    ks = [kappa(a[i], b[i])[1] for i in (rng.integers(0, len(a), len(a)) for _ in range(1000))]
    return float(np.percentile(ks, 2.5)), float(np.percentile(ks, 97.5))


# %% [markdown]
# ## Sections: v5, the lexicon and two LLMs (Figure A3b)

# %%
def sections(u: pd.DataFrame, ai: pd.DataFrame) -> tuple[list[dict], pd.DataFrame]:
    w = ai_english(ai, u).pivot(index="uid", columns="coder", values="topic") \
        .join(u.set_index("uid")[["v5", "v5f", "lex_top", "law_type", "language"]])
    w = w[w.v5.notna()]
    lx = w[w.lex_top.notna()]
    rows = []
    for lab, a, b in [("v5 vs Sonnet", w.v5, w.sonnet), ("v5 vs Haiku", w.v5, w.haiku),
                      ("v5 + fiscal recode vs Sonnet", w.v5f, w.sonnet), ("Lexicon vs Sonnet", lx.lex_top, lx.sonnet),
                      ("Lexicon vs Haiku", lx.lex_top, lx.haiku), ("Sonnet vs Haiku", w.sonnet, w.haiku)]:
        po, k = kappa(a, b)
        lo, hi = kappa_ci(a, b)
        rows.append({"comparison": lab, "n": len(a), "agree": po, "kappa": k, "lo": lo, "hi": hi})
    return rows, w


def confusion_budget(w: pd.DataFrame) -> dict:
    """The main disagreement: in budget laws v5 says 20 (Government Operations) where Sonnet says 1."""
    b = w[w.law_type == "budget"]
    off = w[w.v5 != w.sonnet]
    return {"budget_units": int(len(b)), "budget_v5_20_sonnet_1": int(((b.v5 == 20) & (b.sonnet == 1)).sum()),
            "disagreements": int(len(off)), "all_v5_20_sonnet_1": int(((off.v5 == 20) & (off.sonnet == 1)).sum()),
            "top_confusions": {f"v5 {int(a)} / Sonnet {int(s)}": int(n) for (a, s), n in
                               off.groupby(["v5", "sonnet"]).size().sort_values(ascending=False).head(6).items()}}


# %% [markdown]
# ## Whole laws: topic mixes (Figure A3a)

# %%
def _norm(c: Counter) -> dict:
    c = {k: v for k, v in c.items() if k}              # topic 0 carries no topic
    s = sum(c.values())
    return {k: v / s for k, v in c.items()} if s else {}


def _shares(labels, w=None) -> dict:
    w = np.ones(len(labels)) if w is None else np.asarray(w, float)
    tot = Counter()
    for k, x in zip(labels, w):
        if k == k:
            tot[int(k)] += x
    return _norm(tot)


def _ov(p: dict, q: dict) -> float:
    return sum(min(p.get(k, 0), q.get(k, 0)) for k in set(p) | set(q)) if p and q else np.nan


def _top(p: dict):
    return max(p, key=p.get) if p else None


def _ci(x) -> tuple:
    x = np.asarray([v for v in x if v == v], float)
    rng = np.random.default_rng(SEED)
    b = [rng.choice(x, len(x)).mean() for _ in range(2000)]
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), len(x)


def whole_law(u: pd.DataFrame, ai: pd.DataFrame, sh: pd.DataFrame) -> list[dict]:
    """Overlap = sum_k min(P_k, Q_k) between two topic mixes of a law; baseline = against a random other law (500
    draws per law). In the working script's order, so that the baselines and intervals reproduce."""
    L = {(c, d): _norm(Counter(dict(zip(g.topic, g.pct)))) for (c, d), g in sh.groupby(["coder", "doc_id"])}
    T = {}
    for doc, g in u.groupby("doc_id"):
        tot = Counter()
        for d in u.lex_json[g.index].map(json.loads):
            tot.update({int(k): v for k, v in d.items()})
        T[doc] = _norm(tot)
    docs = sorted(u.doc_id.unique())
    rng = np.random.default_rng(SEED)
    res = []

    def add(label, mw, pairs, key):
        ov = [_ov(p, q) for p, q in pairs]
        top = [_top(p) == _top(q) for p, q in pairs if p and q]
        base = []
        for p, q in pairs:
            others = [d for d in docs if T.get(d)]
            base.append(np.mean([_ov(p, T[d] if key == "T" else L.get((key, d), {})) for d in rng.choice(others, 500)]))
        m, lo, hi, n = _ci(ov)
        res.append({"comparison": label, "min_words": mw, "laws": n, "overlap": m, "lo": lo, "hi": hi,
                    "top_same": float(np.mean(top)), "baseline": float(np.nanmean(base))})

    for mw in (5, 10, 20):
        k = u[(u.n_words >= mw) & u.v5.notna()]
        S = {d: _shares(g.v5) for d, g in k.groupby("doc_id")}
        Sw = {d: _shares(g.v5, g.n_words) for d, g in k.groupby("doc_id")}
        for c in CODERS:
            add(f"v5 sections (count) vs {c} whole law", mw, [(S.get(d, {}), L.get((c, d), {})) for d in docs], c)
            add(f"v5 sections (words) vs {c} whole law", mw, [(Sw.get(d, {}), L.get((c, d), {})) for d in docs], c)
        add("v5 sections (words) vs keyword tokens", mw, [(Sw.get(d, {}), T.get(d, {})) for d in docs], "T")
        Sf = {d: _shares(g.v5f, g.n_words) for d, g in k.groupby("doc_id")}
        for c in CODERS:
            add(f"v5+fiscal sections (words) vs {c} whole law", mw,
                [(Sf.get(d, {}), L.get((c, d), {})) for d in docs], c)
    for c in CODERS:
        add(f"{c} whole law vs keyword tokens", "-", [(L.get((c, d), {}), T.get(d, {})) for d in docs], "T")
    add("sonnet vs haiku whole law", "-", [(L.get(("sonnet", d), {}), L.get(("haiku", d), {})) for d in docs], "haiku")
    # the practical ceiling: the same LLM's section codes against its whole-law reading (fully LLM-coded laws)
    x = u[["uid", "doc_id"]].merge(ai_english(ai, u), on="uid")
    full = u.groupby("doc_id").size()
    for c in CODERS:
        g = x[x.coder == c]
        ok = [d for d, h in g.groupby("doc_id") if len(h) == full[d]]
        m, lo, hi, n = _ci([_ov(_shares(g[g.doc_id == d].topic), L.get((c, d), {})) for d in ok])
        res.append({"comparison": f"{c} sections vs {c} whole law", "min_words": "-", "laws": n, "overlap": m,
                    "lo": lo, "hi": hi, "top_same": np.nan, "baseline": np.nan})
    return res


def figure(wl: list[dict], sec: list[dict]) -> None:
    """Figure A3, as the working script drew it."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = {(d["comparison"], d["min_words"]): d for d in wl}
    A = [("v5 sections vs Sonnet\n(whole law)", ("v5 sections (words) vs sonnet whole law", 5)),
         ("v5 sections vs Haiku\n(whole law)", ("v5 sections (words) vs haiku whole law", 5)),
         ("v5 + fiscal recode vs\nSonnet (whole law)", ("v5+fiscal sections (words) vs sonnet whole law", 5)),
         ("v5 sections vs\nkeyword tokens", ("v5 sections (words) vs keyword tokens", 5)),
         ("Sonnet sections vs\nSonnet whole law", ("sonnet sections vs sonnet whole law", "-")),
         ("Sonnet vs Haiku\n(whole law)", ("sonnet vs haiku whole law", "-"))]
    base = r[("v5 sections (words) vs sonnet whole law", 5)]["baseline"]
    s = {d["comparison"]: d for d in sec}
    B = [("v5 vs Sonnet", "v5 vs Sonnet"), ("v5 vs Haiku", "v5 vs Haiku"),
         ("v5 + fiscal recode\nvs Sonnet", "v5 + fiscal recode vs Sonnet"), ("Lexicon vs Sonnet", "Lexicon vs Sonnet"),
         ("Sonnet vs Haiku", "Sonnet vs Haiku"), ("Human coders", None)]
    plt.rcParams.update({"font.family": "serif", "font.size": 9})
    f, ax = plt.subplots(1, 2, figsize=(7.2, 3.4))
    ink, ref = "#2b2b2b", "#9a9a9a"
    for i, (lab, key) in enumerate(A):
        m, lo, hi = r[key]["overlap"], r[key]["lo"], r[key]["hi"]
        ax[0].errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", color=ink, ms=4, capsize=2, lw=1)
        ax[0].text(min(hi + 0.03, 0.95), i, f"{m:.2f}", va="center", fontsize=8)
    ax[0].axvline(base, color=ref, ls="--", lw=0.8)
    ax[0].text(base + 0.015, -0.55, "random-law baseline", color=ref, fontsize=7, va="center")
    ax[0].set_yticks(range(len(A)), [a for a, _ in A])
    ax[0].set_ylim(len(A) - 0.5, -0.8)
    ax[0].set_xlim(0, 1)
    ax[0].set_xlabel("Topic-mix overlap per law")
    ax[0].set_title("(a) Law level", loc="left", fontsize=9)
    for i, (lab, key) in enumerate(B):
        if key is None:
            ax[1].text(0.03, i, "to do (two-coder sample)", va="center", color=ref, fontsize=8, style="italic")
            continue
        k, lo, hi = s[key]["kappa"], s[key]["lo"], s[key]["hi"]
        ax[1].errorbar(k, i, xerr=[[k - lo], [hi - k]], fmt="o", color=ink, ms=4, capsize=2, lw=1)
        ax[1].text(min(hi + 0.03, 0.95), i, f"{k:.2f}", va="center", fontsize=8)
    ax[1].set_yticks(range(len(B)), [b[0] for b in B])
    ax[1].set_ylim(len(B) - 0.5, -0.8)
    ax[1].set_xlim(0, 1)
    ax[1].set_xlabel(r"Cohen's $\kappa$ per section")
    ax[1].set_title("(b) Section level", loc="left", fontsize=9)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="x", color="#e6e6e6", lw=0.6)
        a.set_axisbelow(True)
    f.tight_layout()
    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
    f.savefig(RESULTS / "figures" / "topic_validation.pdf", bbox_inches="tight")
    plt.close(f)


# %% [markdown]
# ## Translation

# %%
def translation(u: pd.DataFrame, ai: pd.DataFrame) -> dict:
    rt = u[u.v5_rt.notna()]
    z = pd.read_parquet(INPUTS / "topic_checks_at_scale.parquet", filters=[("sample", "==", "translation_pilot")])
    d = (z.v5_translation == z.llm_original).astype(int) - (z.v5_original == z.llm_original).astype(int)
    # the same comparison on the held-out sample's non-English units: the dataset's v5 code (original language)
    # and v5 on the English translation, both against Sonnet's code of the original text
    son = ai[ai.coder == "sonnet"].set_index("uid").topic
    x = u[u.language != "English"].assign(sonnet=lambda t: t.uid.map(son)).dropna(subset=["sonnet"])
    v5o = pd.read_parquet(OUT / "frankenstein_units.parquet", columns=["section_id", "topic_raw"],
                          filters=[("section_id", "in", list(x.section_id))]).set_index("section_id").topic_raw
    x = x.assign(v5_original=x.section_id.map(v5o)).dropna(subset=["v5_original"])
    return {"round_trip_units": int(len(rt)), "round_trip_same": float((rt.v5_cut == rt.v5_rt).mean()),
            "round_trip_kappa": kappa(rt.v5_cut, rt.v5_rt)[1],
            "pilot_sections": int(len(z)), "pilot_languages": int(z.language.nunique()),
            "pilot_original_vs_llm": float((z.v5_original == z.llm_original).mean()),
            "pilot_translation_vs_llm": float((z.v5_translation == z.llm_original).mean()),
            "pilot_difference_se": float(d.std() / np.sqrt(len(d))),
            "pilot_original_vs_translation": float((z.v5_original == z.v5_translation).mean()),
            "heldout_nonenglish_units": int(len(x)),
            "heldout_original_vs_llm": float((x.v5_original == x.sonnet).mean()),
            "heldout_translation_vs_llm": float((x.v5 == x.sonnet).mean())}


# %% [markdown]
# ## Environment and energy

# %%
def environment(u: pd.DataFrame, ai: pd.DataFrame) -> dict:
    """How rare codes 7 and 8 are in the held-out sample, and who agrees on them."""
    out = {}
    for lab, sub, src in [("english_200", u.ai_sub & (u.language == "English"), "english"),
                          ("all_388", u.ai_sub, "english")]:
        w = ai_english(ai, u).pivot(index="uid", columns="coder", values="topic")
        x = u[sub].set_index("uid").join(w)
        both7 = (x.sonnet == 7) & (x.haiku == 7)
        out[lab] = {"units": int(len(x)), "sonnet_7": int((x.sonnet == 7).sum()), "haiku_7": int((x.haiku == 7).sum()),
                    "both_7": int(both7.sum()), "sonnet_8": int((x.sonnet == 8).sum()),
                    "haiku_8": int((x.haiku == 8).sum()), "v5_7": int((x.v5 == 7).sum()), "v5_8": int((x.v5 == 8).sum()),
                    "v5_7_and_both_7": int(((x.v5 == 7) & both7).sum()),
                    "v5_7_and_sonnet_7": int(((x.v5 == 7) & (x.sonnet == 7)).sum())}
    return out


def lexicon_at_scale() -> dict:
    """v5's green codes (after the tariff correction, as in Section 5) against the keyword lexicon."""
    lx = pd.read_parquet(INPUTS / "topic_checks_at_scale.parquet", columns=["sample", "section_id", "lexicon_topic"],
                         filters=[("sample", "==", "lexicon")])
    v = pd.read_parquet(OUT / "frankenstein_units.parquet", columns=["section_id", "topic"],
                        filters=[("topic_scope", "==", True), ("country", "in", ["australia", "ireland", "uk"])])
    x = lx.merge(v.dropna(subset=["topic"]), on="section_id")
    out = {"n": int(len(x))}
    for k, codes in GREEN.items():
        a, b = x.topic.isin(codes), x.lexicon_topic.astype(int).isin(codes)
        out[k] = {"lex_pos": int(b.sum()), "v5_pos": int(a.sum()), "both": int((a & b).sum()),
                  "v5_given_lex": float((a & b).sum() / max(b.sum(), 1)),
                  "lex_given_v5": float((a & b).sum() / max(a.sum(), 1))}
    return out


GOODS = re.compile(r"(?<![\d.,/-])\d{4}(?:\.\d{2}\.\d{2}|\.\d{4}|\.\d{2}| \d{2} \d{2}| \d{2})(?!\d)")


def tariffs() -> dict:
    """US duty suspensions (the corrected error) and, elsewhere, coded sections that list two or more goods codes
    (tariff or Combined Nomenclature numbers), as a share of each jurisdiction's environment and energy codes."""
    fu = pd.read_parquet(OUT / "frankenstein_units.parquet", columns=["country", "doc_id", "section_id", "topic_raw",
                                                                     "tariff_heading"],
                         filters=[("topic_scope", "==", True)]).dropna(subset=["topic_raw"])
    t = fu[fu.tariff_heading]
    laws = pd.read_parquet(OUT / "frankenstein_laws.parquet", columns=["doc_id", "country", "degree_z"])
    us = laws[(laws.country == "us")].dropna(subset=["degree_z"])
    out = {"us": {"sections": int(len(t)), "in_mtb": int((t.doc_id == MTB).sum()),
                  "v5_environment": int((t.topic_raw == 7).sum()), "v5_trade": int((t.topic_raw == 18).sum()),
                  "mtb_more_coherent_than": float((us.degree_z > us.set_index("doc_id").degree_z[MTB]).mean())},
           "goods_codes": []}
    for c in JURISDICTIONS:
        u = pd.read_parquet(OUT / "units" / f"{c}.parquet", columns=["section_id", "heading", "text"])
        f = fu[fu.country == c].merge(u, on="section_id")
        n = (f.heading.fillna("") + " " + f.text.fillna("")).map(lambda s: len(GOODS.findall(s)))
        tl = f[n >= 2]
        all7, all8 = int((f.topic_raw == 7).sum()), int((f.topic_raw == 8).sum())
        out["goods_codes"].append({"country": c, "units": len(f), "tariff_like": len(tl),
                                   "tl_7": int((tl.topic_raw == 7).sum()), "all_7": all7,
                                   "share_7": (tl.topic_raw == 7).sum() / max(all7, 1),
                                   "tl_8": int((tl.topic_raw == 8).sum()), "all_8": all8,
                                   "share_8": (tl.topic_raw == 8).sum() / max(all8, 1)})
    return out


# %% [markdown]
# ## Title divergence and topic mismatch (Appendix B)

# %%
def mismatch(u: pd.DataFrame, ai: pd.DataFrame) -> dict:
    """A section is off its title when its code is not among the title's codes (v5: section and title by v5; LLM:
    Sonnet on the section's original text, Claude Opus on the title). Within-law AUC of title divergence."""
    rng = np.random.default_rng(3)
    sset = lambda s: {int(x) for x in str(s).split(";") if x not in ("", "nan", "None")}  # noqa: E731
    son = ai[ai.coder == "sonnet"].set_index("uid").topic
    x = u[u.v5.notna()].assign(sonnet=lambda t: t.uid.map(son))
    m = pd.read_parquet(OUT / "frankenstein_units.parquet", columns=["section_id", "divergence_title",
                                                                     "divergence_title_adj"],
                        filters=[("section_id", "in", list(x.section_id))])
    x = x.merge(m, on="section_id", how="left")
    flag = lambda sec, tt: [None if pd.isna(k) or not T else int(int(k) not in T)  # noqa: E731
                            for k, T in zip(sec, map(sset, tt))]
    x["f_v5"], x["f_llm"] = flag(x.v5, x.title_v5), flag(x.sonnet, x.title_llm)

    def wauc(d, lab, col):
        rows = []
        for _, g in d.dropna(subset=[lab, col]).groupby("doc_id"):
            p, n = g.loc[g[lab] == 1, col].to_numpy(), g.loc[g[lab] == 0, col].to_numpy()
            if len(p) and len(n):
                rows.append(((p[:, None] > n).mean() + 0.5 * (p[:, None] == n).mean(), len(p)))
        a = np.array(rows)
        bs = [np.average(a[i, 0], weights=a[i, 1]) for i in (rng.integers(0, len(a), len(a)) for _ in range(2000))]
        return {"auc": float(np.average(a[:, 0], weights=a[:, 1])), "lo": float(np.percentile(bs, 2.5)),
                "hi": float(np.percentile(bs, 97.5)), "laws": len(a)}

    b = x.dropna(subset=["f_v5", "f_llm"])
    return {"units": int(len(x)), "off_share_v5": float(np.mean(x.f_v5)), "off_share_llm": float(b.f_llm.mean()),
            "v5_flag_adj": wauc(x, "f_v5", "divergence_title_adj"), "v5_flag_raw": wauc(x, "f_v5", "divergence_title"),
            "llm_flag_adj": wauc(b, "f_llm", "divergence_title_adj")}


# %%
def main() -> None:
    u, ai, sh = load()
    sec, w = sections(u, ai)
    wl = whole_law(u, ai, sh)
    figure(wl, sec)
    res = {"sample": {"laws": int(u.doc_id.nunique()), "units": len(u), "countries": int(u.country.nunique()),
                      "llm_coded": int(u.ai_sub.sum()), "english": int((u.language == "English").sum())},
           "sections": sec, "confusion": confusion_budget(w), "whole_law": wl,
           "translation": translation(u, ai), "environment": environment(u, ai), "lexicon": lexicon_at_scale(),
           "tariffs": tariffs(), "mismatch": mismatch(u, ai)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "topic_validation.json").write_text(json.dumps(res, indent=1, default=float))

    s = {d["comparison"]: d for d in sec}
    r = {(d["comparison"], d["min_words"]): d for d in wl}
    v5w, ceil = r[("v5 sections (words) vs sonnet whole law", 5)], r[("sonnet sections vs sonnet whole law", "-")]
    tr, env, lx, ta, mm = res["translation"], res["environment"], res["lexicon"], res["tariffs"], res["mismatch"]
    g = pd.DataFrame(ta["goods_codes"])
    gx = g[g.country != "us"].sort_values("share_7", ascending=False).iloc[0]
    e2, e3 = env["english_200"], env["all_388"]
    L = ["# Topic validation (5_paper/topic_validation.py)", "",
         f"Held-out sample: {res['sample']['laws']} laws from {res['sample']['countries']} jurisdictions, "
         f"{res['sample']['units']} non-formal units, {res['sample']['llm_coded']} coded by two LLMs.", "",
         "## Sections (Figure A3b)", "",
         f"v5 agrees with Sonnet on {100 * s['v5 vs Sonnet']['agree']:.0f}% of {s['v5 vs Sonnet']['n']} sections "
         f"(kappa {s['v5 vs Sonnet']['kappa']:.2f}); the lexicon reaches kappa {s['Lexicon vs Sonnet']['kappa']:.2f} on the "
         f"{s['Lexicon vs Sonnet']['n']} sections where it has a signal; Sonnet and Haiku agree at kappa "
         f"{s['Sonnet vs Haiku']['kappa']:.2f}. In budget laws, v5 says 20 where Sonnet says 1 in "
         f"{res['confusion']['budget_v5_20_sonnet_1']} of {res['confusion']['budget_units']} sections.", "",
         pd.DataFrame(sec).round(3).to_markdown(index=False), "",
         "## Whole laws (Figure A3a)", "",
         f"v5's section mix overlaps with Sonnet's whole-law reading at {v5w['overlap']:.2f} "
         f"[{v5w['lo']:.2f}, {v5w['hi']:.2f}] ({v5w['laws']} laws), against {v5w['baseline']:.2f} for a random other law; "
         f"Sonnet's own section codes reach {ceil['overlap']:.2f} ({ceil['laws']} fully LLM-coded laws).", "",
         pd.DataFrame(wl).round(3).to_markdown(index=False), "",
         "## Translation", "",
         f"Round trip through German: same v5 code for {100 * tr['round_trip_same']:.0f}% of {tr['round_trip_units']} "
         f"sections. Translation pilot ({tr['pilot_sections']:,} sections, {tr['pilot_languages']} languages): v5 on the "
         f"original agrees with Sonnet's code of the original on {100 * tr['pilot_original_vs_llm']:.1f}%, v5 on the "
         f"translation on {100 * tr['pilot_translation_vs_llm']:.1f}% (difference s.e. "
         f"{100 * tr['pilot_difference_se']:.1f} points). On the held-out sample's {tr['heldout_nonenglish_units']} "
         f"non-English sections: {100 * tr['heldout_original_vs_llm']:.1f}% (the dataset's v5 code, original language) "
         f"against {100 * tr['heldout_translation_vs_llm']:.1f}% (v5 on the translation).", "",
         "## Environment and energy", "",
         f"Of the {e2['units']} English LLM-coded sections, both LLMs code {e2['both_7']} as environment "
         f"(energy: Sonnet {e2['sonnet_8']}, Haiku {e2['haiku_8']}); v5 codes {e2['v5_7']} as environment, "
         f"{e2['v5_7_and_both_7']} of them the same. Of all {e3['units']}: Sonnet {e3['sonnet_7']}, v5 {e3['v5_7']}, "
         f"{e3['v5_7_and_sonnet_7']} the same.", "",
         f"Lexicon at scale ({lx['n']:,} Australian, Irish and UK sections): v5 codes as environment "
         f"{100 * lx['g7']['v5_given_lex']:.0f}% of the lexicon's environment sections, the lexicon agrees with "
         f"{100 * lx['g7']['lex_given_v5']:.0f}% of v5's ({100 * lx['g78']['v5_given_lex']:.0f} and "
         f"{100 * lx['g78']['lex_given_v5']:.0f}% for environment and energy).", "",
         f"US tariff headings: {ta['us']['sections']:,} sections, {ta['us']['in_mtb']:,} in the Miscellaneous Tariff Bill "
         f"Act of 2018; v5 codes {ta['us']['v5_environment']} as environment and {ta['us']['v5_trade']} as trade. The Act "
         f"is more coherent than {100 * ta['us']['mtb_more_coherent_than']:.0f}% of US laws. Outside the US, the largest "
         f"share of environment codes on sections listing two or more goods codes: {100 * gx.share_7:.1f}% "
         f"({NAMES[gx.country]}).", "", g.round(4).to_markdown(index=False), "",
         "## Title divergence and topic mismatch (Appendix B)", "",
         f"Within-law AUC of (adjusted) title divergence for sections off their title's topic: v5 codes "
         f"{mm['v5_flag_adj']['auc']:.2f} [{mm['v5_flag_adj']['lo']:.2f}, {mm['v5_flag_adj']['hi']:.2f}] "
         f"({mm['v5_flag_adj']['laws']} laws; raw divergence {mm['v5_flag_raw']['auc']:.2f}), LLM codes "
         f"{mm['llm_flag_adj']['auc']:.2f} [{mm['llm_flag_adj']['lo']:.2f}, {mm['llm_flag_adj']['hi']:.2f}] "
         f"({mm['llm_flag_adj']['laws']} laws)."]
    (RESULTS / "topic_validation.md").write_text("\n".join(L) + "\n")
    print("\n".join(l for l in L if not l.startswith("|")))


if __name__ == "__main__":
    main()
