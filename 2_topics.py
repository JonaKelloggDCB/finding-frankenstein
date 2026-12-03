# %% [markdown]
# # Step 2: topic codes for sections and titles (CAP major topics, CAP v5 classifier)
#
# Each unit in topic scope, and the title of each law in scope, gets a Comparative Agendas Project (CAP) major topic
# from poltextlab's multilingual XLM-RoBERTa classifier trained on CAP-coded text (CAP v5,
# poltextlab/xlm-roberta-large-english-cap-v5).
#
# **Scope** (set in step 1, column `topic_scope` of output/units/): comparable laws (enacted by the legislature, text
# as enacted, 2008-2024) that are new, amending or budget laws; their non-formal units of five words or more; in the
# UK, Westminster Acts only. That is 525,088 units in 18 jurisdictions.
#
# **What the model sees.** A unit: its heading and text, never the law's title (title-blind), cut to the first 512
# tokens (about a fifth of units are longer). A title: the purpose title (the title without its designation). The
# text is the original language: on the paper's held-out sample v5 agreed with an LLM coder about as often on
# untranslated as on translated sections (63.6 against 65.0 per cent).
#
# **Output.** output/topics/<country>.parquet (one row per unit) and output/topics/<country>_titles.parquet (one row
# per law): `v5` is the code with the highest probability (CAP's 999 "No Policy Content" is stored as 0), `v5_p` its
# probability, p1 ... p23, p0 the probability of every code. The US correction for tariff headings is applied in
# step 4, not here.
#
# **Runtime.** About 20-36 units a second on an Apple M-series GPU, so roughly five hours for all units; a CPU is
# many times slower. A run checkpoints every 40 batches to output/topics/<country>.partial.parquet and resumes from
# it. `--rest 0.6` makes the run pause 0.6 x each batch's time after each batch (a lighter load; codes unchanged).
#
#     python 2_topics.py                      every jurisdiction
#     python 2_topics.py finland poland       some
#     python 2_topics.py --titles-only

# %%
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from common.build import load_country  # noqa: E402

OUT = Path(os.getenv("FRANKENSTEIN_OUT", ROOT / "output"))
JURISDICTIONS = ["australia", "austria", "czechia", "denmark", "estonia", "eu", "finland", "france", "germany",
                 "ireland", "italy", "netherlands", "norway", "poland", "spain", "switzerland", "uk", "us"]
MODEL = "poltextlab/xlm-roberta-large-english-cap-v5"      # gated on Hugging Face: request access from poltextlab
TOKENIZER = "xlm-roberta-large"
# the exact versions that produced the published codes (Hugging Face commits); a later upload cannot change a rerun
MODEL_REVISION = "43ecc3868474afd5943d547a12c444e5ef12eb49"
TOKENIZER_REVISION = "c23d21b0620b635a76227c604d44e43a9f0ee389"
CODES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 23, 0]   # model order; 999 -> 0
PCOLS = [f"p{c}" for c in CODES]
MAX_TOK = 512              # one window per unit
TOKEN_BUDGET = 8192        # padded tokens per batch
MAX_BATCH = 64


# %% [markdown]
# ## The model

# %%
def load_model():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=MODEL_REVISION).eval()
    names = model.config.id2label
    if len(names) != len(CODES) or names[0] != "Macroeconomics" or names[21] != "No Policy Content":
        sys.exit(f"unexpected labels in {MODEL}: {names}")
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return tok, model.to(device), device


def predict(ids: list[list[int]], tok, model, device, rest: float = 0.0, checkpoint=None) -> np.ndarray:
    """ids: token ids without special tokens, cut to MAX_TOK - 2. Returns (n, 22) probabilities. Units are batched by
    length (shortest first) so that padding is small."""
    import torch
    n = len(ids)
    probs = np.zeros((n, len(CODES)), dtype=np.float32)
    lengths = np.array([len(x) for x in ids])
    order = np.argsort(lengths, kind="stable")
    i, nb, t0 = 0, 0, time.time()
    while i < n:
        tb = time.time()
        j = i      # grow the batch while the longest member keeps it within the token budget
        while j < n and (j - i + 1) * (int(lengths[order[j]]) + 2) <= TOKEN_BUDGET and j - i < MAX_BATCH:
            j += 1
        j = max(j, i + 1)
        batch = [ids[k] for k in order[i:j]]
        width = max(len(b) for b in batch) + 2
        x = np.full((len(batch), width), tok.pad_token_id, dtype=np.int64)
        att = np.zeros_like(x)
        for r, b in enumerate(batch):
            seq = [tok.cls_token_id] + b + [tok.sep_token_id]
            x[r, :len(seq)], att[r, :len(seq)] = seq, 1
        with torch.no_grad():
            out = model(input_ids=torch.from_numpy(x).to(device),
                        attention_mask=torch.from_numpy(att).to(device)).logits.softmax(-1)
        probs[order[i:j]] = out.float().cpu().numpy()
        if rest:
            time.sleep(rest * (time.time() - tb))
        i, nb = j, nb + 1
        if checkpoint is not None and nb % 40 == 0:
            checkpoint(probs, order[:i])
        if nb % 200 == 0:
            rate = i / (time.time() - t0)
            print(f"  {i:,}/{n:,} ({rate:.1f}/s, ~{(n - i) / rate / 60:.0f} min left)", flush=True)
    return probs


def to_frame(base: pd.DataFrame, probs: np.ndarray) -> pd.DataFrame:
    out = base.copy()
    for k, col in enumerate(PCOLS):
        out[col] = probs[:, k].astype(np.float16)
    top = probs.argmax(1)
    out["v5"] = [CODES[k] for k in top]
    out["v5_p"] = probs[np.arange(len(top)), top].round(4)
    return out


# %% [markdown]
# ## Units and titles of one jurisdiction

# %%
def code_units(country: str, model_parts, rest: float) -> None:
    tok, model, device = model_parts
    u = pd.read_parquet(OUT / "units" / f"{country}.parquet",
                        columns=["doc_id", "section_id", "country", "year", "law_type", "kind", "heading", "text",
                                 "n_words", "topic_scope"])
    u = u[u.topic_scope].copy()
    u["input"] = (u.heading.fillna("").astype(str) + "\n" + u.text.fillna("").astype(str)).str.strip()
    partial = OUT / "topics" / f"{country}.partial.parquet"
    done = pd.read_parquet(partial) if partial.exists() else pd.DataFrame(columns=["section_id"])
    todo = u[~u.section_id.isin(set(done.section_id))]
    print(f"{country}: {len(u):,} units in scope, {len(done):,} already coded", flush=True)
    base = todo[["doc_id", "section_id", "country", "year", "law_type", "kind", "n_words"]].copy()
    full = [tok(s, add_special_tokens=False)["input_ids"] for s in todo.input]
    base["n_tokens"] = [len(x) for x in full]
    base["truncated"] = base.n_tokens > MAX_TOK - 2
    parts = [done] if len(done) else []

    def checkpoint(probs, finished):
        k = np.sort(finished)
        pd.concat(parts + [to_frame(base.iloc[k], probs[k])], ignore_index=True).to_parquet(partial, index=False)

    probs = predict([x[:MAX_TOK - 2] for x in full], tok, model, device, rest, checkpoint)
    out = pd.concat(parts + [to_frame(base, probs)], ignore_index=True).drop_duplicates("section_id", keep="last")
    out.to_parquet(OUT / "topics" / f"{country}.parquet", index=False)
    partial.unlink(missing_ok=True)
    print(f"{country}: {len(out):,} units coded", flush=True)


def code_titles(country: str, model_parts) -> None:
    tok, model, device = model_parts
    s = pd.read_parquet(OUT / "sections" / f"{country}.parquet",
                        columns=["doc_id", "country", "year", "law_type", "comparable", "doc_title", "purpose_title"])
    laws = s.drop_duplicates("doc_id")
    scope = set(pd.read_parquet(OUT / "units" / f"{country}.parquet", columns=["doc_id", "comparable", "law_type"])
                .query("comparable and law_type in ['new', 'amending', 'budget']").doc_id)
    laws = laws[laws.doc_id.isin(scope)].copy()
    c = load_country(country)
    if hasattr(c, "in_topic_scope"):      # the UK: Westminster Acts only, as for the units
        laws = laws[laws.doc_id.map(c.in_topic_scope).astype(bool)]
    laws["title"] = laws.purpose_title.fillna(laws.doc_title).astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    ids = [tok(t, add_special_tokens=False)["input_ids"][:MAX_TOK - 2] for t in laws.title]
    out = to_frame(laws[["doc_id", "country", "year", "law_type", "title"]], predict(ids, tok, model, device))
    out.to_parquet(OUT / "topics" / f"{country}_titles.parquet", index=False)
    print(f"{country}: {len(out):,} titles coded", flush=True)


# %%
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="CAP v5 topic codes for units and titles")
    ap.add_argument("countries", nargs="*", default=JURISDICTIONS)
    ap.add_argument("--titles-only", action="store_true")
    ap.add_argument("--rest", type=float, default=0.0, help="pause this multiple of each batch's time after it")
    a = ap.parse_args()
    (OUT / "topics").mkdir(parents=True, exist_ok=True)
    parts = load_model()
    for c in a.countries:
        code_titles(c, parts)
        if not a.titles_only:
            code_units(c, parts, a.rest)
