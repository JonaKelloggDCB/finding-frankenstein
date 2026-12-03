# %% [markdown]
# # Section 6.2 and Appendix D: what rides and what is relabeled
#
# Reproduces Table 4, Figure 6 (`fig_ride_relabel.pdf`), Appendix Tables A2 and A3 and every number in Section 6.2
# and in Appendix D's paragraphs "Sample", "Coding", "Agreement" and "Green content" (the tariff counts there come
# from `topic_validation.py`), including the sixteen-jurisdiction AUCs of the last paragraph.
#
#     python 5_paper/rides_relabelled.py [--fig DIR]        (about two minutes)
#
# Writes `output/paper/rides_relabelled.json` (every estimate), `output/paper/rides_relabelled.md` (readable) and
# the figure (to `output/paper/figures/` unless `--fig` says otherwise).
#
# **Input deposited here:** `inputs/money_rule_codes.csv`, one row per sampled section (1,200), with the LLM codes:
# `direction` (pay_more, pay_less, receive_more, receive_less, mixed or none), `who` (broad or narrow), `quote`
# (the operative words), `coder`, and for 50 sections a blind second coding (`hc_*`; `hc_low_conf` = 1 where the
# second coder was unsure). The sample (Appendix D, "Sample") was drawn from the exploration split of laws, seed
# 20261202, in the four English-language jurisdictions. Claude Sonnet subagents coded each section in batches of
# 40, seeing a neutral identifier, the heading and the text only; Claude Opus did the second coding. Every outcome
# (topic codes, off-title, rest-of-law deviation, degree) is recomputed here from the package build.
#
# Working scripts this ports (law-scraper `scripts/`): `concealment_pilot.py` (Table 4, Table A2, agreement),
# `ride_relabel.py` (Figure 6, Table A3, carriers, example percentiles, green-vocabulary check) and the
# within-law AUC of `left_green.py` (the sixteen-jurisdiction screen). Random draws follow their seeds and order.
#
# Not here: the 25-section test set the coder was checked on before coding (Appendix D, "Agreement"), and the
# protocol itself, which is the project note "Pre-registration draft - what rides in the fine print".

# %%
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paper_data import GREEN, NO_GOV, RESULTS, build  # noqa: E402

EN = ["australia", "ireland", "uk", "us"]
CLS = {"pay_more": "cost", "receive_less": "cost", "pay_less": "benefit", "receive_more": "benefit"}
HIDDEN = {"receive_less", "pay_less"}       # post hoc: hard to trace (benefit cuts, tax reliefs)
SUSPECT = r"appropriat|States, units of local|local government|construed|Indian tribes"   # known over-coding
SEED_RIDE, B_RIDE = 20261203, 1999          # ride_relabel.py
SEED_SCREEN, B_SCREEN = 20261201, 999       # left_green.py
IRA = "us.govinfo.plaw-117publ169"          # Inflation Reduction Act of 2022 (titled as a reconciliation act)
CARRIERS = {
    "australia.frl.c2015a00061": "Biosecurity Act 2015",
    "australia.frl.c2019a00012": "Industrial Chemicals Act 2019",
    "australia.frl.c2024a00034": "New Vehicle Efficiency Standard Act 2024",
    "australia.frl.c2024a00085": "Net Zero Economy Authority Act 2024",
    "australia.frl.c2024a00121": "Future Made in Australia (Guarantee of Origin) Act 2024",
    "us.govinfo.plaw-113publ76": "Consolidated Appropriations Act, 2014",
    "us.govinfo.plaw-114publ113": "Consolidated Appropriations Act, 2016",
    "us.govinfo.plaw-115publ141": "Consolidated Appropriations Act, 2018",
    "us.govinfo.plaw-116publ94": "Further Consolidated Appropriations Act, 2020",
    "us.govinfo.plaw-116publ260": "Consolidated Appropriations Act, 2021",
    "us.govinfo.plaw-117publ328": "Consolidated Appropriations Act, 2023",
    "us.govinfo.plaw-118publ42": "Consolidated Appropriations Act, 2024",
    "us.govinfo.plaw-117publ263": "NDAA for Fiscal Year 2023",
    "us.govinfo.plaw-117publ58": "Infrastructure Investment and Jobs Act",
    IRA: "Inflation Reduction Act of 2022",
}
EXAMPLES = {   # the four sections Section 6.2 names
    ("australia.frl.c2012a00160", "Sch. 3A"): "start-up scholarship indexation pause",
    ("ireland.statute_book.2022-43", "s. 17"): "income-tax exemption, community employment supervisors",
    ("us.govinfo.plaw-112publ25", "Sec. 502"): "end of graduate loan interest subsidies",
    ("australia.frl.c2015a00152", "s. 8"): "foreign acquisitions fee schedule",
}
GREENWORDS = re.compile(r"environment|climate|energy|emission|carbon|renewabl|greenhouse|net zero|biodiversity|ozone|"
                        r"pollut|nature|water|fuel|electric|hydrogen|clean|conservation|heritage|wildlife|marine|ocean|"
                        r"forest|waste|recycl|petroleum|oil|gas|nuclear|mining|mineral|safeguard|guarantee of origin|"
                        r"vehicle efficiency", re.I)


# %% [markdown]
# ## Part 1. What rides: least squares with absorbed fixed effects, equal jurisdiction weights, CR1 by law

# %%
def _codes(s):
    return pd.factorize(s.astype(str))[0]


def _demean(M, groups, tol=1e-9, maxit=500):
    M = M.astype(float).copy()
    if not groups:
        return M - M.mean(0)
    for _ in range(maxit):
        delta = 0.0
        for g in groups:
            cnt = np.bincount(g)
            for j in range(M.shape[1]):
                adj = (np.bincount(g, weights=M[:, j]) / cnt)[g]
                delta = max(delta, np.abs(adj).max())
                M[:, j] -= adj
        if delta < tol:
            break
    return M


def feols(d, y, xs, fes=("country",), cluster="doc_id"):
    """OLS with absorbed fixed effects, each jurisdiction weighted equally (1/n per jurisdiction), CR1 by law."""
    d = d.dropna(subset=[y, *xs, *fes, cluster])
    w = (1.0 / d.groupby("country")[y].transform("size")).to_numpy()
    M = _demean(np.column_stack([d[y].to_numpy(float)] + [d[x].to_numpy(float) for x in xs]),
                [_codes(d[f]) for f in fes])
    sw = np.sqrt(w)
    yd, Xd = M[:, 0] * sw, M[:, 1:] * sw[:, None]
    XtXi = np.linalg.pinv(Xd.T @ Xd)
    b = XtXi @ Xd.T @ yd
    e = yd - Xd @ b
    cl = _codes(d[cluster])
    G = cl.max() + 1
    S = np.column_stack([np.bincount(cl, weights=Xd[:, j] * e, minlength=G) for j in range(Xd.shape[1])])
    se = np.sqrt(np.diag(XtXi @ (S.T @ S) @ XtXi * G / (G - 1)))
    return {"b": float(b[0]), "se": float(se[0]), "n": int(len(d)), "laws": int(G)}


def what_rides(u: pd.DataFrame) -> dict:
    codes = pd.read_csv(HERE / "inputs" / "money_rule_codes.csv", dtype=str)
    d = codes.merge(u[["doc_id", "section_id", "v5", "title_v5", "divergence_rest_dev", "D_z"]],
                    on=["doc_id", "section_id"], how="left", validate="1:1")
    assert d.v5.notna().all(), "a coded section is missing from the build"
    d["off_title"] = (d.v5 != d.title_v5).astype(float)
    d["cost"] = d.direction.map(CLS).eq("cost").astype(int)
    d["narrow"] = d.who.eq("narrow").astype(int)
    d["cost_narrow"] = d.cost * d.narrow
    m = d[d.direction.isin(CLS)].copy()
    m["hidden"] = m.direction.isin(HIDDEN).astype(int)
    m["instrument"] = np.where(m.direction.str.startswith("pay"), "tax", "spend")
    out = {"counts": d.direction.value_counts().to_dict(),
           "counts_by_country": pd.crosstab(d.country, d.direction).to_dict(orient="index")}

    # agreement with the blind second coder
    h = d[d.hc_item.notna()].copy()
    h["hc_low_conf"] = h.hc_low_conf.astype(float)
    money = (h.direction != "none") == (h.hc_direction != "none")
    both = h[(h.direction != "none") & (h.hc_direction != "none")]
    out["agreement"] = {
        "sections": int(len(h)), "money_rule": float(money.mean()),
        "money_rule_sure": float(money[h.hc_low_conf == 0].mean()), "sure_n": int((h.hc_low_conf == 0).sum()),
        "both_money_n": int(len(both)),
        "cost_benefit": float((both.direction.map(CLS).fillna("mixed") == both.hc_direction.map(CLS).fillna("mixed")).mean()),
        "direction": float((both.direction == both.hc_direction).mean()),
        "breadth": float((both.who == both.hc_who).mean())}

    Y = ["divergence_rest_dev", "off_title", "D_z"]
    spec = {y: feols(m, y, ["cost", "narrow", "cost_narrow"], fes=("country", "v5")) for y in Y}
    rows = {"costs_vs_benefits": (m, "cost", ("country",)),
            "cuts_vs_expansions": (m[m.direction.isin(["receive_less", "receive_more"])], "cost", ("country",)),
            "reliefs_vs_increases": (m[m.direction.isin(["pay_less", "pay_more"])], "hidden", ("country",)),
            "hidden_vs_visible": (m, "hidden", ("country", "instrument"))}
    table4, loo = {}, {}
    for name, (s, x, fes) in rows.items():
        table4[name] = {y: feols(s, y, [x], fes=fes) for y in Y}
        if name != "costs_vs_benefits":
            loo[name] = {c: feols(s[s.country != c], "divergence_rest_dev", [x], fes=fes) for c in EN}
    sus = m.quote.fillna("").str.contains(SUSPECT, case=False)
    cuts = m[m.direction.isin(["receive_less", "receive_more"])]
    out.update(prespecified=spec, table4=table4, table_a2=loo,
               cuts_without_suspect={"dropped": int((sus & m.direction.isin(["receive_less", "receive_more"])).sum()),
                                     **feols(cuts[~sus.loc[cuts.index]], "divergence_rest_dev", ["cost"])},
               benefit_cuts_by_country=m[m.direction == "receive_less"].country.value_counts().to_dict())
    return out


# %% [markdown]
# ## Part 2. What was relabeled: within-law AUC of green sections in laws whose title is not green

# %%
def group(r):
    if r.country == "australia":
        if r.date < pd.Timestamp("2013-09-18"):
            return "AU Labor 2008-13"
        return "AU Coalition 2013-22" if r.date < pd.Timestamp("2022-05-23") else "AU Labor 2022-24"
    return f"{r.country} " + ("2008-15" if r.year <= 2015 else "2016-24")


ORDER = ["AU Labor 2008-13", "AU Coalition 2013-22", "AU Labor 2022-24", "ireland 2008-15", "ireland 2016-24",
         "uk 2008-15", "uk 2016-24", "us 2008-15", "us 2016-24"]
AFTER = ["AU Coalition 2013-22", "AU Labor 2022-24"]


def pairwise_auc(pos, neg):
    return (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()


def what_relabelled(law: pd.DataFrame, u: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.Series]:
    L = law[law.country.isin(EN)].copy()
    L["date"] = pd.to_datetime(L.date, format="mixed")    # one Irish law has a year only
    L["grp"] = L.apply(group, axis=1)
    L["au_sub"] = np.where(L.country != "australia", "",
                           np.where(L.date < pd.Timestamp("2010-09-14"), "AU majority 2008-10",
                                    np.where(L.date < pd.Timestamp("2013-09-18"), "AU minority 2010-13", "AU after 2013")))
    U = u[u.doc_id.isin(set(L.doc_id)) & ~u.boilerplate.fillna(False).astype(bool)].dropna(subset=["divergence_rest_dev"])
    U = U.merge(L[["doc_id", "grp", "au_sub"]], on="doc_id")
    U["g"] = U.v5.isin([7, 8]).astype(int)
    out = {"sd_deviation": float(U.divergence_rest_dev.std())}

    auc = {}
    for doc, g in U[U.T_g78 == 0].groupby("doc_id"):
        pos, neg = g.divergence_rest_dev[g.g == 1].to_numpy(), g.divergence_rest_dev[g.g == 0].to_numpy()
        if len(pos) and len(neg):
            auc[doc] = pairwise_auc(pos, neg)
    A = L.set_index("doc_id").loc[list(auc)].assign(auc=pd.Series(auc))
    rng = np.random.default_rng(SEED_RIDE)

    def boot(a):
        a = np.asarray(a)
        return np.array([a[rng.integers(0, len(a), len(a))].mean() for _ in range(B_RIDE)])

    def iv(x):
        return [float(np.quantile(x, .025)), float(np.quantile(x, .975))]

    G = L[L.g78_n > 0]
    rows, draws = [], {}
    for k in ORDER:
        a = A[A.grp == k].auc
        draws[k] = boot(a)
        g = G[G.grp == k]
        rows.append({"group": k, "laws_green": len(g), "off_laws_pct": 100 * (1 - g.T_g78).mean(),
                     "green_sections": int(g.g78_n.sum()),
                     "off_sections_pct": 100 * (g.g78_n * (1 - g.T_g78)).sum() / g.g78_n.sum(),
                     "auc": a.mean(), "lo": np.quantile(draws[k], .025), "hi": np.quantile(draws[k], .975),
                     "auc_laws": len(a)})
    T = pd.DataFrame(rows)
    out["table_a3"] = T.to_dict(orient="records")

    others, pre, post = A[A.country != "australia"].auc, A[A.grp == "AU Labor 2008-13"].auc, A[A.grp.isin(AFTER)].auc
    bo, bpre, bpost = boot(others), boot(pre), boot(post)
    out["pooled"] = {"others": {"auc": others.mean(), "ci": iv(bo), "laws": len(others)},
                     "au_before": {"auc": pre.mean(), "ci": iv(bpre), "laws": len(pre)},
                     "au_after": {"auc": post.mean(), "ci": iv(bpost), "laws": len(post)},
                     "after_minus_others": {"diff": post.mean() - others.mean(), "ci": iv(bpost - bo)},
                     "after_minus_before": {"diff": post.mean() - pre.mean(), "ci": iv(bpost - bpre)},
                     "before_minus_others": {"diff": pre.mean() - others.mean(), "ci": iv(bpre - bo)}}
    for k in ("AU majority 2008-10", "AU minority 2010-13"):
        a = A[A.au_sub == k].auc
        out["pooled"][k] = {"auc": a.mean(), "ci": iv(boot(a)), "laws": len(a)}

    out["carriers"] = {CARRIERS[d]: {"auc": float(A.auc[d]), "green_sections": int(A.g78_n[d]),
                                     "coded_sections": int(A.n_coded[d]), "title_v5": int(A.title_v5[d])}
                       for d in CARRIERS if d in A.index}
    v = U.divergence_rest_dev.to_numpy()
    sec = u.set_index("section_id").divergence_rest_dev      # section ids are "<doc_id>#<section>"
    out["examples"] = {lab: {"deviation": float(sec["#".join(key)]), "share_below": float(np.mean(v < sec["#".join(key)]))}
                       for key, lab in EXAMPLES.items()}

    # Appendix D: without laws whose titles use green vocabulary. Re-seeded, as when the check was first run.
    rng = np.random.default_rng(SEED_RIDE)
    A["greenword"] = A.title.fillna("").str.contains(GREENWORDS)
    au = A[A.country == "australia"]
    chk = {"au_greenword_laws": int(au.greenword.sum()), "au_laws": int(len(au))}
    for lab, AA in (("all", A), ("no_green_words", A[~A.greenword])):
        for k in ORDER[:3]:       # draws kept so the order matches the working script
            a = AA[AA.grp == k].auc
            if len(a) > 2:
                boot(a)
        o, po, pr = AA[AA.country != "australia"].auc, AA[AA.grp.isin(AFTER)].auc, AA[AA.grp == "AU Labor 2008-13"].auc
        bo2, bpo2, bpr2 = boot(o), boot(po), boot(pr)
        chk[lab] = {"au_after": {"auc": po.mean(), "laws": len(po)},
                    "after_minus_others": {"diff": po.mean() - o.mean(), "ci": iv(bpo2 - bo2)},
                    "after_minus_before": {"diff": po.mean() - pr.mean(), "ci": iv(bpo2 - bpr2)},
                    "before_minus_others": {"diff": pr.mean() - o.mean(), "ci": iv(bpr2 - bo2)}}
    out["green_vocabulary_check"] = chk
    return out, T, A.auc


# %% [markdown]
# ## The sixteen-jurisdiction screen (last paragraph of Appendix D), as `left_green.py` computed it

# %%
def within_law_auc(u, k, title_green: int):
    s = u.dropna(subset=["divergence_rest_dev"])
    s = s[(s[f"T_{k}"] == title_green) & ~s.boilerplate.fillna(False).astype(bool)]
    aucs, laws = [], []
    for doc, g in s.groupby("doc_id"):
        pos, neg = g.divergence_rest_dev[g[k] == 1].to_numpy(), g.divergence_rest_dev[g[k] == 0].to_numpy()
        if len(pos) and len(neg):
            aucs.append(pairwise_auc(pos, neg))
            laws.append(doc)
    return pd.Series(aucs, index=laws)


def screen(u, k, B=B_SCREEN, seed=SEED_SCREEN):
    """Off- and on-title AUCs. The left x period draws are made, as in the working script, only to keep the
    random sequence; the paper reports none of them."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, tg in (("off_title", 0), ("on_title", 1)):
        a = within_law_auc(u, k, tg)
        bs = [a.iloc[rng.integers(0, len(a), len(a))].mean() for _ in range(B)]
        out[name] = {"auc": float(a.mean()), "lo": float(np.quantile(bs, .025)), "hi": float(np.quantile(bs, .975)),
                     "laws": int(len(a))}
        meta = u.drop_duplicates("doc_id").set_index("doc_id").loc[a.index]
        for _, grp in meta.groupby(["left", "late"]):
            aa = a.loc[grp.index]
            [aa.iloc[rng.integers(0, len(aa), len(aa))].mean() for _ in range(B)]
    return out


def ira_health(u):
    ira = u[u.doc_id == IRA]
    health = ira[ira.v5 == 3].dropna(subset=["divergence_rest_dev"])
    return {"health_sections": int(len(health)),
            "in_more_divergent_half": int((health.divergence_rest_dev > ira.divergence_rest_dev.median()).sum())}


# %% [markdown]
# ## Figure 6

# %%
def figure(T: pd.DataFrame, fig_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
    BLUE, GREY, INK = "#2a78d6", "#9a9a9a", "#3d3d3d"
    LAB = {"AU Labor 2008-13": "Labor 2008–13", "AU Coalition 2013-22": "Coalition 2013–22",
           "AU Labor 2022-24": "Labor 2022–24", "ireland 2008-15": "2008–15", "ireland 2016-24": "2016–24",
           "uk 2008-15": "2008–15", "uk 2016-24": "2016–24", "us 2008-15": "2008–15", "us 2016-24": "2016–24"}
    HEAD = {"AU Labor 2008-13": "Australia", "ireland 2008-15": "Ireland", "uk 2008-15": "UK", "us 2008-15": "US"}
    y, ys = 0, []
    for k in ORDER:
        if k in HEAD and k != ORDER[0]:
            y += 0.6
        ys.append(y)
        y += 1
    ys = -np.array(ys)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 3.3), sharey=True, gridspec_kw={"width_ratios": [1, 1.35]})
    for yy, r in zip(ys, T.itertuples()):
        col = BLUE if r.group.startswith("AU") else INK
        a1.plot([0, r.off_laws_pct], [yy, yy], color=GREY, lw=0.6, alpha=.5)
        a1.plot(r.off_laws_pct, yy, "o", color=col, ms=5)
        a2.plot([r.lo, r.hi], [yy, yy], color=col, lw=1.6)
        a2.plot(r.auc, yy, "o", color=col, ms=5)
    a2.axvline(0.5, color=GREY, lw=0.8, ls=":")
    a1.set_xlim(0, 100)
    a1.set_xticks([0, 25, 50, 75, 100])
    a2.set_xlim(0.3, 0.75)
    a2.set_xticks([0.4, 0.5, 0.6, 0.7])
    a1.set_yticks(ys)
    a1.set_yticklabels([LAB[k] for k in ORDER])
    for yy, k in zip(ys, ORDER):
        if k in HEAD:
            a1.annotate(HEAD[k], xy=(0, yy + 0.75), xycoords=("axes fraction", "data"), xytext=(-4, 0),
                        textcoords="offset points", ha="right", va="center", fontweight="bold", annotation_clip=False)
    for ax in (a1, a2):
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    a1.set_xlabel("Laws with green content under\nanother title (%)")
    a2.set_xlabel("Green sections vs the law's other sections\n(within-law AUC, 95% interval)")
    a2.text(0.49, ys[-1] - 0.9, "← core", ha="right", va="center", fontsize=7.5, color=INK)
    a2.text(0.51, ys[-1] - 0.9, "apart →", ha="left", va="center", fontsize=7.5, color=INK)
    a2.set_ylim(ys[-1] - 1.4, ys[0] + 1.3)
    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "fig_ride_relabel.pdf")
    plt.close(fig)


# %% [markdown]
# ## Run

# %%
def write_doc(res, T):
    def cell(r):
        return f"{r['b']:+.3f} ({r['se']:.3f})"
    L = ["# What rides and what is relabeled (Section 6.2, Tables 4, A2, A3, Figure 6, Appendix D)", "",
         "Written by `5_paper/rides_relabelled.py`; every number is in `rides_relabelled.json`.", "",
         "## Table 4", "", "| Contrast | Sections | Laws | Rest-of-law deviation | Off-title | Degree (SD) |",
         "|---|---:|---:|---|---|---|"]
    for k, r in res["what_rides"]["table4"].items():
        d = r["divergence_rest_dev"]
        L.append(f"| {k} | {d['n']} | {d['laws']} | {cell(d)} | {cell(r['off_title'])} | {cell(r['D_z'])} |")
    p = res["what_rides"]["prespecified"]
    L += ["", f"Pre-specified (topic FE, breadth): deviation {cell(p['divergence_rest_dev'])}, "
              f"off-title {cell(p['off_title'])}.", "", "## Table A2 (rest-of-law deviation, without one jurisdiction)",
          "", "| Contrast | " + " | ".join(EN) + " |", "|---|" + "---|" * len(EN)]
    for k, r in res["what_rides"]["table_a2"].items():
        L.append(f"| {k} | " + " | ".join(cell(r[c]) for c in EN) + " |")
    L += ["", "## Table A3", "", "```", T.round(3).to_string(index=False), "```", "", "## Everything else", "", "```",
          json.dumps({k: v for k, v in res.items() if k != "table_a3"}, indent=1, default=float)[:20000], "```"]
    (RESULTS / "rides_relabelled.md").write_text("\n".join(L) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig", type=Path, default=RESULTS / "figures")
    args = ap.parse_args()
    law_all, u_all = build()
    res = {"what_rides": what_rides(u_all)}
    rel, T, _ = what_relabelled(law_all, u_all)
    res["what_relabelled"] = rel

    law = law_all[~law_all.country.isin(NO_GOV)].dropna(subset=["gov"])
    u = u_all[u_all.doc_id.isin(set(law.doc_id))]
    res["sixteen_jurisdictions"] = {k: screen(u, k) for k in GREEN}
    res["ira"] = ira_health(u)

    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "rides_relabelled.json", "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    write_doc(res, T)
    figure(T, args.fig)
    print((RESULTS / "rides_relabelled.md").read_text()[:6000])


if __name__ == "__main__":
    main()
