# The Frankenstein dataset: data card

Every enacted law of 18 jurisdictions, cut into the units a reader cites (sections, articles, schedules, annexes).
Each unit has a topic code and a score for how far it sits from the rest of its law; each law has a degree of
disjointedness, the typical distance of its units from one another. The dataset was built for *Finding
Frankenstein* (working paper, December 2026), which defines and validates the measure.

| | |
|---|---|
| Jurisdictions | Australia, Austria, Czechia, Denmark, Estonia, the EU, Finland, France, Germany, Ireland, Italy, the Netherlands, Norway, Poland, Spain, Switzerland, the UK, the US ([one card each](COUNTRIES.md)) |
| Languages | 12, all kept in the original: Czech, Danish, Dutch, English, Estonian, Finnish, French, German, Italian, Norwegian, Polish, Spanish |
| Laws | 125,602, from 1922 to 2026 (each jurisdiction's span differs); 44,868 comparable (2008-2024); 21,210 in the paper sample |
| Units | 1,557,805 operative units; 525,088 of them topic-coded |
| Files | `frankenstein_laws.parquet` (16 MB) and `.csv` (57 MB), one row per law; `frankenstein_units.parquet` (1.2 GB, with the text), one row per unit. Every column: [CODEBOOK.md](CODEBOOK.md) |
| Built by | the four steps in this folder ([README.md](README.md)); a rebuild on 2 December 2026 reproduced the published files, apart from three corrections listed in the README |
| Paper's numbers | `5_paper/` recomputes the paper's tables, figures and counts that come from the dataset; the README maps each exhibit to its script |
| Version, DOI, access | Version 0.1 is on Zenodo, [doi:10.5281/zenodo.24141843](https://doi.org/10.5281/zenodo.24141843), with access restricted. This release is to be version 1.0 of the same record, so the record's concept DOI carries over; whether it opens is still to be decided |
| Citation | Kellogg, Jonathan (2026). *Cross-national corpus of enacted legislation, split into sections* (Version 1.0) [Data set]. Zenodo. [DOI of version 1.0, assigned at deposit]. Please cite the paper too: Kellogg, Jonathan (2026). *Finding Frankenstein*. Working paper |

## What a row is

**A law** is one act as it was enacted or published, not as it reads today: amendments made later are not folded
in. Laws come from each jurisdiction's official source (Australia's Federal Register of Legislation, Germany's
Bundesgesetzblatt, the US Government Publishing Office, and so on).

**A unit** is the piece of a law a reader would cite: a section, an article or a §, with its subsections merged
in, or a schedule or annex. Two kinds of long attachment are cut further, because one row would hide everything
they bundle: Australian schedules (at each amended Act's name) and the annexes of Italian conversion laws (at each
article of the decree they change). Text that an amending law inserts into another law stays with the unit that
inserts it. Preambles, recitals, tables of contents and signatures are not units.

What counts as a unit follows each jurisdiction's drafting convention. In an Austrian, Czech, Danish, Dutch,
Estonian, German or Norwegian omnibus law, one unit is often everything the law changes in one other law; in a UK
or Irish Act it is a section. The cards in [COUNTRIES.md](COUNTRIES.md) say what a unit is in each jurisdiction.

## The flags that define samples

* `comparable`: the law was enacted by the legislature, is available as enacted, and is dated 2008-2024, the
  window in which every jurisdiction has full text. Decree-laws, legislative decrees, ordonnances and EU acts of
  the Council alone are tagged by `enacted_by` and are not comparable.
* `law_type`: new, amending, budget, ratification or ceremonial, read off titles in each language and the source's
  own type. Amending laws that do not say so in the title are missed, so "amending" is a lower bound.
* `formal`: units with no policy content of their own (short title, commencement, definitions, placeholders).
  They get no scores.
* `boilerplate`: template text that recurs nearly word for word across 15 or more unrelated laws ("This Act binds
  the Crown"). Kept and scored, but left out of a law's degree.

The paper sample is the comparable new, amending and budget laws in topic scope with a degree score: 21,210 laws.
[CODEBOOK.md](CODEBOOK.md) gives the filter in Python, R and Stata.

## The measures

**Divergence from the rest of the law** (`divergence_rest`). One minus the cosine similarity between a unit and all
the law's other units, over character 4-grams of the words left after stop-words are removed. Units that act on the
same object share vocabulary (defined terms, named bodies, the acts they amend), so a unit far from the rest of its
law is likely about something else. Raw scores fall with unit length and law size; the `_resid` and `_adj` versions
take that out within each jurisdiction.

**Degree of disjointedness** (`degree`, laws). The median of the units' length-adjusted divergence, over the units
that are neither formal nor boilerplate; laws with at least three such units. A coherent law scores low, a
patchwork high.

**Topic** (`topic`, `title_topic`). The Comparative Agendas Project major topic, from poltextlab's CAP v5
classifier on the original-language text. Units are coded without seeing the law's title, so a unit's topic can be
compared with the title's. On the paper's held-out sample the classifier agreed with an LLM coder on 62 per cent
of 388 sections (kappa 0.58), and about as often on the original language as on English translations; treat a single unit's code as noisy and aggregates as the signal.

**Divergence from the title** (`divergence_title`). The same distance between a unit and the law's title. It
records headline mismatch, a related but different thing, and plays no part in the degree score.

## How it was checked

* **Coverage.** Twelve jurisdictions are checked against an independent official count or number series and match
  within a few per cent. Austria, Denmark, Estonia, Finland, the Netherlands and the EU are so far checked only
  against the source's own index, and are best used for robustness.
* **Parsing.** Re-parsing the original downloads (or fetching laws again, for Italy and Czechia) reproduces the
  deposited records.
* **Rebuild.** Every section, unit, score and degree in the published files is reproduced exactly by this package;
  the README lists the three deliberate differences (514 units with no features in title divergence, 16 Australian
  Supply Acts now typed budget, `year` written as a whole number).
* **Validity.** The paper tests the measure on planted sections, French cavaliers, budget riders, sections added to
  US bills after introduction, and known patchworks; the topic codes against LLM coders and a translation round
  trip. See its validation section and Appendices B and C.

## Know before you use it

* **Finland's unit of law differs.** Finland passes one amending Act per amended law, so it has 12,368 of the 44,868
  comparable laws, most of them small. The paper compares Finnish laws with one another only. In pooled analyses,
  weight jurisdictions equally, or the estimate is mostly a Finnish one.
* **Known gaps.** Italy has no leggi for 2005-06; Denmark has no texts before 2008; Poland ends in 2024; Spain is
  missing one organic law and eight decree-laws; Australia, Ireland and Norway are missing one to five numbered Acts
  each. German texts before about 1998 come from OCR.
* **Poland's image-only annexes.** 702 annexes are published only as PDF images; they are flagged formal and not
  scored.
* **US titles** are GovInfo's: for about a fifth of laws the long title, not the short one. US sections that amend
  tariff headings are recoded to foreign trade (`topic_raw` keeps the model's code).
* **Short laws.** Split-half reliability rises from 0.77 at six or more scored units to 0.84 at twelve or more; laws
  with three to five units are best used in aggregate.
* **Personal data.** Thirty-six Danish naturalisation Acts, which list people by name, are removed. EU sanctions
  regulations, which name designated persons, are kept as published.
* **Not the law in force.** The texts are as enacted. For the law as it stands today, use the consolidated versions
  at each source.

## Reuse

The derived data (the cut into units, the flags, scores, topic codes and law-level variables) and the code are
released under CC BY 4.0, as version 0.1 was. The texts themselves are official publications, and their terms are
the source's. Where a source attaches a licence, it applies and asks for attribution to the source. Terms below were
read from each source's own pages, or from the law that exempts official texts from copyright, on 3 December 2026;
those marked *not confirmed* still need checking against the source before access is opened.

| Jurisdiction | Terms for the texts |
|---|---|
| Australia | Federal Register of Legislation: CC BY 4.0 |
| Austria | RIS open government data: CC BY 4.0 |
| Czechia | Official works, outside copyright (Copyright Act, s. 3); e-Sbírka's own open-data terms *not confirmed* |
| Denmark | Retsinformation publishes terms for its API on retsinformation.dk; *not confirmed* |
| Estonia | Open data reuse is unconditioned by default under the Public Information Act; Riigi Teataja's own terms *not confirmed* |
| European Union | Reuse under Commission Decision 2011/833/EU; © European Union, https://eur-lex.europa.eu |
| Finland | Finlex open data: CC BY 4.0 (Finlex FAQ) |
| France | Licence Ouverte / Etalab 2.0 (DILA) |
| Germany | Laws and official gazettes are official works without copyright (UrhG s. 5); the OffeneGesetze compilation's own terms *not confirmed* |
| Ireland | Oireachtas (Open Data) PSI Licence, which applies CC BY 4.0; keep the Houses' disclaimers |
| Italy | Normattiva allows reproduction if the source is named, the text is marked as not authentic and it is free of charge |
| Netherlands | Officiële bekendmakingen (KOOP): CC0 1.0, as listed on data.overheid.nl |
| Norway | Norwegian Licence for Open Government Data (NLOD) 2.0 (Lovdata) |
| Poland | Normative acts are outside copyright (Copyright Act, art. 4); the Sejm API's own terms *not confirmed* |
| Spain | BOE reuse conditions (standard licence of 27 June 2024): commercial and non-commercial reuse, citing "Basado en datos de la Agencia Estatal Boletín Oficial del Estado" |
| Switzerland | Fedlex's terms for reuse *not confirmed*; the federal administration's legal notice reserves rights in its websites' content |
| United Kingdom | Open Government Licence v3.0: "Contains public sector information licensed under the Open Government Licence v3.0" |
| United States | Works of the US government, not subject to copyright (17 U.S.C. s. 105) |

The `url` column links every law to its official source.
