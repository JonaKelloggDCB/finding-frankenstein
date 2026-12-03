# Finding Frankenstein: replication code for the dataset and the paper

This folder rebuilds the Frankenstein dataset of enacted legislation: every law of 18 jurisdictions cut into the
units a reader cites (sections, articles, schedules, annexes), each unit with a topic code and a score for how far it
sits from the rest of its law, and each law with its degree of disjointedness. It is organised the way the dataset is
made: first each jurisdiction on its own (how its laws are drafted, and the parsing rules and metadata that follow from
that), then the steps that are the same everywhere (topic coding, divergence), then one combined dataset.

**Code and data.** The public repository, [github.com/JonaKelloggDCB/finding-frankenstein](https://github.com/JonaKelloggDCB/finding-frankenstein),
holds the code and these documents. The data are not in it: the per-law records, the topic codes, the dataset and the
validation inputs in `5_paper/inputs/` are version 1.0 of the Zenodo record, [doi:10.5281/zenodo.24778348](https://doi.org/10.5281/zenodo.24778348).
The record's concept DOI, [doi:10.5281/zenodo.24141842](https://doi.org/10.5281/zenodo.24141842), always resolves to
the latest version.

## Start here

| You want to | Read or run | You need | Time |
|---|---|---|---|
| know what the data is and whether it fits your question | [DATASET_CARD.md](DATASET_CARD.md) | | 10 minutes |
| see how one jurisdiction was handled | [COUNTRIES.md](COUNTRIES.md), then `1_countries/<country>.py` | | |
| use the data | [CODEBOOK.md](CODEBOOK.md): every column, and the paper's samples in Python, R and Stata | the deposited dataset | minutes |
| check that the code runs on your machine | the quick check below | the deposited records for Norway | a minute |
| reproduce the paper's tables, figures and counts from the data | [The paper's exhibits](#the-papers-exhibits): the scripts in `5_paper/` | the dataset (deposited or rebuilt) and the validation inputs in `5_paper/inputs/` | about five minutes, plus 25 for the planted sections |
| reproduce the published dataset | [route A](#two-ways-to-start), then [Running it](#running-it) | Python 3.11+, 18 GB of memory; a GPU only to recode topics | about 2 hours, plus about 5 to recode topics |
| rebuild it from the official sources | [route B](#two-ways-to-start) | patience: the scrapers wait between requests | days |

**Quick check.** Norway is the only Norwegian-language jurisdiction, so its scores can be rebuilt on their own:

```bash
pip install -r requirements.txt           # torch and transformers are only needed for step 2
python 1_countries/norway.py build        # seconds: 3,083 laws, 23,114 units
python 3_divergence.py norway             # about 20 seconds
```

statsmodels warns that a design matrix is rank-deficient; that is expected. Then compare with the deposited dataset:

```python
import pandas as pd
mine = pd.read_parquet("output/divergence/norway.parquet").set_index("section_id").divergence_rest
pub = pd.read_parquet("output/frankenstein_units.parquet", columns=["section_id", "divergence_rest"],
                      filters=[("country", "==", "norway")]).set_index("section_id").divergence_rest
print((mine - pub.reindex(mine.index)).abs().max())     # 0.0
```

## What is in this folder

```
README.md                   start here: what to read or run, and how to rebuild
DATASET_CARD.md             what the dataset is, how it was checked, what to know before using it
CODEBOOK.md                 every column of the two tables; the paper's samples in Python, R and Stata
COUNTRIES.md                one card per jurisdiction
1_countries/<country>.py    download and parse one jurisdiction, then cut its laws into sections and units
2_topics.py                 CAP major-topic codes for units and titles (CAP v5 classifier; a GPU helps)
3_divergence.py             disjointedness: each unit's divergence from the rest of its law and from the title
4_combine.py                one dataset: output/frankenstein_units.parquet and output/frankenstein_laws.parquet
5_paper/                    the paper's exhibits, recomputed from the dataset (see The paper's exhibits)
  paper_data.py             the laws and sections Section 6 uses, with the government that passed each law
  data_numbers.py           Section 4 counts, Table A1, the boilerplate shares
  known_groups.py           Section 5: known groups and split-half reliability
  planted.py                Section 5: planted sections, refits by period; Figure A1
  court_rulings.py          Section 5: court rulings and the section level; Table 3, Figure A2
  llm_checks.py             Section 5: Figure 4 and agreement with LLM readings
  alternative_measures.py   Section 4.2 and Appendix B: alternative measures
  topic_validation.py       Section 4.4 and Appendix C: the topic codes; Figure A3
  unit_check.py             Section 6.1, Figure 5
  rides_relabelled.py       Section 6.2: what rides and what is relabeled; Table 4, Figure 6, Tables A2-A3
  inputs/governments.csv    the ParlGov cabinet in office when each comparable law was enacted
  inputs/money_rule_codes.csv  the LLM codes of the 1,200 sections in Section 6.2's test of what rides
  inputs/...                the validation's labels, LLM and embedding scores and codes (see Validation inputs)
common/download.py          shared download machinery: the record schema, a polite HTTP client, storage
common/build.py             shared build rules: provisions -> sections -> units, law tags, formal units, language rules
tools/make_docs.py          rewrites CODEBOOK.md and COUNTRIES.md from a finished build
requirements.txt
```

The 18 jurisdictions: Australia, Austria, Czechia, Denmark, Estonia, the EU, Finland, France, Germany, Ireland, Italy,
the Netherlands, Norway, Poland, Spain, Switzerland, the UK and the US. `1_countries/canada.py` is a nineteenth file for a
technical reason explained below; Canada is not in the dataset.

## Each country file

Every file in `1_countries/` opens with three short paragraphs: the **drafting convention** (how that jurisdiction's
laws are structured: sections or articles, schedules and annexes, how an amending law quotes the text it inserts), the
**parsing rules** that follow from it, and the **metadata** kept (id, title, date, citation, the source's own document
type). Then comes the code, in two parts:

1. *Download and parse.* A scraper that lists a year's laws at the official source, downloads each one and parses it
   into `provisions`, the smallest citable units the source marks up (`{"label": "s. 3(2)", "heading": ..., "text": ...}`).
   Each law is saved as `data/processed/<country>/<source>/<doc_id>.json`.
2. *From provisions to sections and units.* The country's rules for merging provisions into sections (`section_key`:
   UK subsections into "s. 3", EU paragraphs into "Art. 5"), for stripping the formal designation from titles
   (`TITLE_DESIGNATION`), for law types the source itself reports, for acts made by the executive, and for splitting
   long schedules (Australia) and conversion annexes (Italy) into units (`UNIT_SPLIT`).

Rules that are the same everywhere (preambles and annexes, placeholders, formal units such as short titles and
commencement clauses, law types read off titles in each language, the comparable window 2008-2024) are in
`common/build.py`, so each country file shows only what is particular to it.

## Two ways to start

**A. From the deposited files (default).** The dataset deposit includes every law's JSON record (title, date, URL,
text and parsed provisions, with the date each was retrieved). Unpack it so that the records sit in
`data/processed/<country>/<source>/`, then run the build. The original HTML, XML and PDF downloads were not stored when
the dataset was made, except the bulk sources (the French JORF dump, the German gazette PDFs and the Norwegian
Lovtidend archives in `data/bulk/`), so the JSON records are the earliest stage everyone can start from.

**B. By scraping.** Each country file downloads from the official source:

```bash
python 1_countries/germany.py download --years 2008-2024
python 1_countries/us.py download --ids PLAW-117publ169
```

All requests go through one polite client (`common/download.py`): at least one second between requests to a host, or
the host's robots.txt Crawl-delay if longer, retries with back-off, and robots.txt is obeyed. Set
`SCRAPER_CONTACT_EMAIL` to tell the sites who is asking. The US uses a free GovInfo key if `GOVINFO_API_KEY` is set
(api.data.gov); France, Germany and Norway download bulk archives first (the French dump is about 1.6 GB). A full
scrape takes days. Sources change: laws are corrected and re-published, and access routes move (the scrapers use the
routes open today), so a fresh scrape reproduces the deposited records only as far as the sources have not changed.

## Running it

```bash
pip install -r requirements.txt
for c in australia austria czechia denmark estonia eu finland france germany ireland italy netherlands norway poland spain switzerland uk us canada; do
  python 1_countries/$c.py build
done
python 2_topics.py          # hours on a GPU; or put the deposited codes in output/topics/<country>.parquet
                            # and <country>_titles.parquet and skip this step
python 3_divergence.py      # about 1.5 hours
python 4_combine.py         # under a minute
python tools/make_docs.py   # refresh the numbers in CODEBOOK.md and COUNTRIES.md
```

`data/` and `output/` sit next to this README by default; set `FRANKENSTEIN_DATA` and `FRANKENSTEIN_OUT` to put them
elsewhere. Step 1 takes a few minutes for all jurisdictions; step 2 codes about 525,000 units at 20-36 a second on an
Apple M-series GPU (CUDA works too), checkpoints as it goes and resumes. The whole build ran on a laptop with 18 GB of
memory.

Step 2 uses CAP v5 (`poltextlab/xlm-roberta-large-english-cap-v5`; Sebők et al. 2024, doi:10.1177/08944393241259434),
which is licensed CC BY 4.0 but gated on Hugging Face. As of December 2026 the model takes no new access requests; ask
poltextlab (contact on the model page) for access. The published codes are in the dataset, so only a rerun of step 2
needs the model. `2_topics.py` pins the exact versions of the model and its tokenizer that produced the published codes,
so a later upload cannot change a rerun.

## The deposit

What the dataset deposit holds, and where each part goes:

* the per-law records, as `data/processed/<country>/<source>/<doc_id>.json` (the input to step 1), except those of
  the 36 Danish naturalisation Acts, which list private persons by name: `python 1_countries/denmark.py download --ids
  lta/<year>/<number>` fetches them from Retsinformation (their `url` gives the id), and step 4 leaves their text
  out of the dataset again;
* the topic codes, as `output/topics/<country>.parquet` and `output/topics/<country>_titles.parquet` (so step 2 can
  be skipped);
* the dataset itself as this package builds it: `output/frankenstein_units.parquet`, `output/frankenstein_laws.parquet`
  and `output/frankenstein_laws.csv`.

Everything else is rebuilt by the four steps.

## What comes out

* `output/sections/<country>.parquet`: every section of every law, with the law's tags (law_type: new, amending,
  budget, ratification or ceremonial; enacted_by: legislature, executive or council; comparable: enacted by the
  legislature, text as enacted, 2008-2024).
* `output/units/<country>.parquet`: the operative units (sections, schedules, annexes, and the pieces of split
  schedules), with `formal` and `topic_scope`.
* `output/topics/`, `output/divergence/`: the codes and scores of steps 2 and 3.
* `output/frankenstein_units.parquet` and `output/frankenstein_laws.parquet` (+ `.csv`): the dataset. Every column is
  described in [CODEBOOK.md](CODEBOOK.md); how the scores are made, at the top of `3_divergence.py`.

## The paper's exhibits

Every table, figure and number in *Finding Frankenstein* that comes from the dataset is recomputed by a script in
`5_paper/`. Each reads the dataset from `output/` (or `FRANKENSTEIN_OUT`) and writes its numbers to
`output/paper/<script>.json`, a readable summary to `output/paper/<script>.md`, and its figures to
`output/paper/figures/`.

```bash
python 5_paper/data_numbers.py           # seconds
python 5_paper/known_groups.py           # seconds
python 5_paper/planted.py                # about 25 minutes; --only a1 placebo law refit runs some parts
python 5_paper/court_rulings.py          # half a minute
python 5_paper/llm_checks.py             # seconds
python 5_paper/alternative_measures.py   # two minutes
python 5_paper/topic_validation.py       # half a minute
python 5_paper/unit_check.py             # seconds
python 5_paper/rides_relabelled.py       # ten seconds
```

| In the paper | Script | Compared with the paper on 3 December 2026 (the Supply Acts differences, and the validation differences from the 2 December working paper, are now in the paper too) |
|---|---|---|
| Section 4.1 counts; Section 4.4, 525,088 coded sections; Table A1; Appendix B, "Boilerplate" | `data_numbers.py` | every number identical |
| Section 5, "Known groups"; the budget gaps by period in "Reliability and stability"; Appendix B, "Reliability by size" | `known_groups.py` | identical, except 697 budget laws, not 692, and p = 0.66, not 0.64, for equal gaps by period (the five Supply Acts below) |
| Section 5, "Planted sections", and the planted sections and refits in "Reliability and stability"; Figure A1; the planted AUC in Appendix B, "Title divergence" | `planted.py` | identical to the working runs. The text's median of 0.90, its range from 0.81 (Italy) to 0.99 (Finland), the placebo's 0.51 and title divergence's 0.86 come from a second run with other hosts than Figure A1's, which is why Finland is 0.97 in the figure. The law score (93 per cent of 1,200 hosts, 91-94; 96 with three planted sections) and shuffled laws (0.91) are identical. Two differences from the 2 December working paper, both now corrected: the AUC by period is 0.893, 0.895 and 0.893, which it gave as 0.89, 0.90 and 0.89; and the refits cover only the ten jurisdictions the working run covered (Australia, Czechia, Germany, Ireland, Italy, Norway, Spain, Switzerland, the UK and the US), which it did not say. The others were not refitted: France and Poland ran out of memory in the working run, and Denmark, some of whose annexes run to two million characters, did here. On this build, law rankings under the two fits correlate at 0.984 to 0.999, median 0.997 (the working run's median was 0.9968, which the 2 December working paper gave as 0.996), and the level drifts by -0.0058 standard deviations a year (p = 0.019), as in the paper; the refit sample has 2 fewer UK and 9 fewer US laws than the working run of 19 November |
| Section 5, "Court rulings", "The section level" and the hitchhikers; Table 3; Figure A2 | `court_rulings.py` | Table 3, every value of Figure A2 and the law-level results (AUC 0.67; 13 of 15 laws, against 40 per cent under the placebo) identical, as are the hitchhiker AUCs (0.46; e5 0.49). Dropping the 17 formal or very short articles changes no estimate by more than 0.012, where the 2 December working paper's note to Table 3 said 0.01. The struck Italian provisions sit at the 48th percentile of their decree's articles and inserted units together, as the paper says, and at the 49th among the inserted units alone. For that version's "two-thirds of their sections share their host law's major topic": 71 per cent of hitchhiker sections, or 63 per cent of the 531 hitchhiker bills |
| Section 5, Figure 4 and the rest of "Known groups"; "Agreement with LLM readings" | `llm_checks.py` | the law score's AUC (0.86, 0.76-0.94), the gaps on 200 complete laws and the 72-law agreement (0.60, 0.43-0.73; 0.93 between two runs; mean scores from 22 to 37) identical. Not exactly reproducible: Figure 4's two LLM rows, whose script was not kept. Reconstructed from the saved scores they are 0.94 (0.87-0.99) for the whole law and 0.84 (0.74-0.93) for the article average, against the 2 December working paper's 0.93 (0.85-0.99) and 0.83 (0.69-0.93); topic diversity is 0.68 (0.55-0.82; 0.71 on raw scores) against 0.69 with no interval. Different models correlate at 0.78 to 0.85, where that version said 0.81 to 0.85 (Sonnet and GPT: 0.78) |
| Section 4.2, r = 0.71; Appendix B, "Alternative measures" | `alternative_measures.py` | every correlation, AUC and interval of the working runs reproduced. On the 1,008-section sample, rest-of-law divergence correlates with Smith-Waterman at 0.14 and with e5 at 0.71, and Jensen-Shannon divergence with length at -0.72 (Spearman); on cavaliers Smith-Waterman reaches 0.50 and e5 0.54, against 0.63, and no variant beats 0.63. Nearest-neighbour variants do better on budget riders (0.69 to 0.72, against 0.595), but on US added sections only the e5 variant does (0.69 against 0.66); the word variant ties (0.66) and the character variant does worse (0.62), which the 2 December working paper's "nearest-neighbour variants of the measure do slightly better on US added sections" passed over |
| Section 4.4, the agreement figures; Appendix C and Figure A3; the topic mismatch in Appendix B, "Title divergence"; the tariff counts in Appendix D, "Green content" | `topic_validation.py` | identical: 62 per cent and kappa 0.58 on 388 sections, 0.56 for the lexicon on 308, 0.87 between the LLMs, every value in Figure A3, the whole-law overlap (0.61, against 0.12 and 0.81), the round trip (92 per cent), the environment counts, the lexicon at scale (49,861 sections; 71 and 62 per cent, 78 and 72), the tariff counts (1,747 sections, 1,656 in one Act, 470 and 41; more coherent than 95 per cent of US laws), at most 0.9 per cent of environment codes on goods-code tables (Germany), and the mismatch AUCs (0.72, 0.76). Three statements in the 2 December working paper differ. Its Section 4.4's "63.6 against 65.0 per cent" comes from the translation pilot (2,199 sections in eleven languages), not the held-out sample, where the same comparison gives 63.8 against 62.8 per cent (188 sections). The 0.81 in Figure A3a averages the 27 laws the LLMs coded in full, not the 56 its caption named. And v5's 20 for the LLMs' 1 in budget laws is the largest single confusion, but at 24 of 149 disagreements it was not "most disagreement" |
| Section 6.1 and Figure 5; Appendix D, "Unit check" | `unit_check.py` | identical, except the section-weighted slope, -4.1 points, not -4.0 (the Supply Acts) |
| Section 6.2, Table 4 and Figure 6; Tables A2 and A3; Appendix D, "Sample", "Coding", "Agreement" and "Green content" (but its tariff counts) | `rides_relabelled.py` | every estimate, standard error, bootstrap interval, count and percentile identical (Table 4; Table A2; agreement 86, 90, 92, 92 and 88 per cent; 0.091 without the 9 suspect items; every row of Table A3; the pooled AUCs and differences; the carriers from 0.32 to 0.68; the four example sections; the green-vocabulary check; 0.55 and 0.39 across sixteen jurisdictions; 17 of the Inflation Reduction Act's 18 health sections). The working scripts ran on measures from before the Supply Acts fix, which changes none of these numbers. Not reproduced: the 25-section test set the coder was checked on before coding |
| Figures 1-3, Tables 1-2 | none: concepts, drawn in the LaTeX source | |

Who led each government comes from ParlGov (development version, `view_cabinet`, downloaded 12 October 2026): each
comparable law is matched by date to the cabinet in office, which gives `inputs/governments.csv`. Nine cabinets of
2022-24 that ParlGov did not yet list are set by hand in that file (`set_by_hand` = 1; for the new coalitions the
party count, minority status and green participation are left empty). Ireland's 2020-2025 coalition, led in turn by
Martin, Varadkar and Harris, and the US (a Congress, split where the presidency changed party) are set in
`paper_data.py`, where they can be read and changed.

**Validation inputs.** The checks in Section 5 and Appendices B and C need material from outside the dataset: court
decisions and the texts they reviewed, bill versions, LLM readings, embeddings and alignments. What was produced once
and cannot be rebuilt from the dataset is deposited in `5_paper/inputs/`, copied from the project's working code on
3 December 2026 as labels, scores and codes; everything else is recomputed from the dataset, with the TF-IDF of
`3_divergence.py` wherever a divergence has to be scored afresh. The opening comment of each script says what each of
its input files holds and which working script made it. The only texts deposited are the 5,180 articles of the 56
French texts the Conseil constitutionnel reviewed (`cavaliers_articles.parquet`), because a struck article never
reaches the promulgated law. The US bill versions behind `us_provenance.csv` are on GovInfo, the Claude translations
behind the topic codes of the held-out sample are not deposited (v5's codes on them are), and the keyword lexicon is
not part of this package (its codes for the sections the checks use are).

Three things cannot be rebuilt exactly. LLM runs cannot be repeated: the same prompt gives somewhat different scores
on another day, so the scripts compute every statistic from the saved scores, not from new runs. The e5 embeddings and
the Smith-Waterman alignments are deposited as scores, because they need the embedding model or hours of alignment;
the measures they are compared with are recomputed. And the script that computed Figure 4's two LLM rows was not
kept: `llm_checks.py` reconstructs them from the saved scores, 0.01 above the paper (table above). The random draws
follow the working scripts' seeds and order, so bootstrap intervals and sampled hosts are theirs.

## Checked against the published dataset

Rebuilt from the deposited records on 2 December 2026 and compared with the published files:

* Step 1, all 18 jurisdictions and Canada: every section and unit is identical to the published files (ids, text,
  kind, heading, law type, comparable flag, purpose title, word counts, formal flags), and the units in topic scope are
  exactly the 525,088 units that were coded.
* Download and parse: re-parsing cached or bulk originals (US, UK, Ireland, EU, Spain, Netherlands, Poland, Estonia,
  Austria, Denmark, Finland, Switzerland, Australia, France, Norway, Germany) and fetching two laws each live (Italy,
  Czechia) gives provisions identical to the deposited records.
* Step 2: a random sample of 360 units in six jurisdictions gets the published codes, with identical probabilities.
* Step 3: in all 18 jurisdictions, rest-of-law divergence and its adjusted versions, the boilerplate flags and the
  unit counts are identical. Title divergence is identical except for 514 units in 12 jurisdictions that have no
  4-gram features (number tables, a lone "…"): the published file scored them 1.0, and the build now leaves them
  missing, as the method intends. That shifts the title adjustment a little (at most 0.05 in a unit's
  divergence_title_resid). Title divergence plays no part in the degree score.
* Step 4: 125,602 laws with operative text, as in the published law table; 60,941 have a degree score, and every one is
  identical to the published value. The paper's unit-check sample (comparable new, amending and budget laws with a
  degree score and coded units) comes out at exactly its 21,210 laws.

Two corrections were made on 3 December 2026, after that comparison, so a build now differs from the published files
in these places too:

* **Supply Acts.** Australia's 16 *Supply (Parliamentary Departments) Acts* are now typed `budget`; they were typed
  `new` because the English budget rule did not recognise the phrase (`common/build.py`, `budget` pattern). Five are in
  the paper sample. Degree scores do not change, since law type plays no part in them.
* **Years.** `year` is written as a whole number in `frankenstein_laws.csv` ("2017", not "2017.0"); laws without a year
  stay empty.

## Notes

* **Canada.** Canada's federal Acts exist only in consolidated form (today's text), so Canada is not comparable and is
  not in the dataset. In the published build, Canada's sections were part of the English sample on which the
  TF-IDF weights are fitted. `3_divergence.py` keeps them in that fit (`ENGLISH_FIT_INCLUDES_CANADA = True`) so the
  published scores are reproduced exactly; set it to False to fit the English weights on the five English-language
  jurisdictions alone.
* **US tariff headings.** CAP v5 reads the chemical names in US duty suspensions (sections that insert or amend
  headings 99xx.xx.xx of the Harmonized Tariff Schedule, 1,747 of them) as environment, agriculture or health.
  `4_combine.py` recodes them to 18 (foreign trade) and keeps the model's code in `topic_raw`. Nothing similar occurs
  outside the US.
* **Not rebuilt here.** Measures from earlier versions that the paper does not use: sentence counts and relative
  section length (thesis definitions), the keyword-lexicon topics (the codes Appendix C checks v5 against are
  deposited in `5_paper/inputs/`), title divergence on whole words.
