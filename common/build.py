"""Shared build rules: from each law's provisions to sections and units, with the law-level tags.

build_country(module) runs one country file's rules over its laws in <data>/processed/<country>/<source>/:

    1. sections   provisions are merged into the unit a reader cites: UK "s. 3" (its subsections merged), an EU
                  article (its paragraphs merged), a whole Schedule or Annex. The country's section_key() maps
                  each provision label to (section, kind); kind is section / schedule / annex (operative) or
                  preamble / omitted / treaty (kept, but not scored)
    2. law tags   purpose title (the country's TITLE_DESIGNATION is stripped: "LOI n° 2025-127 du 14 février 2025
                  relative à ..." -> "relative à ..."), law_type, enacted_by, comparable (below)
    3. units      long schedules and annexes are split where the country defines UNIT_SPLIT (Australia, Italy)
    4. formal     units with no policy content of their own (short title, commencement, definitions, ...) are
                  flagged; they get no divergence and no topic code

and writes <out>/sections/<country>.parquet (one row per section) and <out>/units/<country>.parquet (one row per
operative unit). The language rules (law types, stop-words) are at the bottom, one block per language.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv("FRANKENSTEIN_DATA", ROOT / "data"))
OUT = Path(os.getenv("FRANKENSTEIN_OUT", ROOT / "output"))

OPERATIVE = ("section", "schedule", "annex")      # kinds that are scored; preamble / omitted / treaty are not
INSERTED = ("«", "„", "“", "\"")                    # labels of quoted text an amending law inserts elsewhere
PLACEHOLDER_RE = re.compile(r"^\[[^\]]{0,120}\]$")   # "[Repealed ...]": kind "omitted"
TITLE_TAIL = re.compile(r"\s*\((?:\d+|Text with EEA relevance)\)\s*$", re.I)
COMPARABLE_YEARS = (2008, 2024)   # every jurisdiction has full as-enacted text in this window


# %% ------------------------------------------------------------------- 1. provisions -> sections
def section_kind(label: str, country_rule) -> tuple[str, str]:
    """Rules shared by every country, then the country's own section_key()."""
    if label in ("Preamble", "Long title") or label.startswith("Recital"):
        return ("Recitals" if label.startswith("Recital") else "Preamble"), "preamble"
    if label.startswith("Anhang"):      # German-language annexes (Austria, Switzerland)
        return label, "annex"
    return country_rule(label)


def merge_sections(doc: dict, country_rule) -> list[dict]:
    """A law's provisions merged into its sections, in document order."""
    groups: dict[str, dict] = {}
    for prov in doc.get("provisions") or []:
        label = prov.get("label", "")
        key, kind = section_kind(label, country_rule)
        if label.startswith(INSERTED) and groups:
            key = next(reversed(groups))     # inserted text («Anexo III») stays with the section that inserts it
        g = groups.get(key)
        if g is None:
            g = groups[key] = {"section_label": key, "kind": kind, "heading": "", "part": prov.get("part", ""),
                               "texts": []}
        if not g["heading"] and prov.get("heading"):
            g["heading"] = prov["heading"]
        g["texts"].append(prov.get("text", ""))
    rows = []
    for g in groups.values():
        text = "\n".join(t for t in g.pop("texts") if t)
        if not text.strip():
            continue
        g["text"], g["n_words"] = text, len(text.split())
        if PLACEHOLDER_RE.match(text.strip()):
            g["kind"] = "omitted"
        rows.append(g)
    return rows


# %% ----------------------------------------------------------------------------- 2. law tags
def purpose_title(title: str, designation: re.Pattern | None) -> str:
    """The title without its formal designation; kept whole if stripping leaves under two words."""
    title = TITLE_TAIL.sub("", title or "").strip()
    if designation is not None:
        stripped = designation.sub("", title, count=1).strip()
        if len(stripped.split()) >= 2:
            title = stripped
    return title


def law_type(c, doc_type: str, title: str, purpose: str) -> str:
    """new / amending / budget / ratification / ceremonial, checked in that order of precedence:
    ratification -> budget -> ceremonial -> amending -> new ("Act amending the Appropriation Act" is budget).
    Amending acts that do not say so in the title are missed, so `amending` is a lower bound."""
    rules = LANGUAGE_RULES[c.LANGUAGE]
    t = f"{title or ''} {purpose or ''}"
    for kind in ("ratification", "budget", "ceremonial"):
        if rules.get(kind) is not None and rules[kind].search(t):
            return kind
    if (doc_type or "") in getattr(c, "AMENDING_DOC_TYPES", ()):      # the source itself says it amends
        return "amending"
    if getattr(c, "NEW_IF_TITLE", None) is not None and c.NEW_IF_TITLE.search(t):
        return "new"
    probe = purpose if getattr(c, "AMENDING_TEST_ON", "title") == "purpose" else t
    if rules["amending"].search(probe or ""):
        return "amending"
    return "new"


def enacted_by(c, doc_type: str, title: str) -> str:
    """legislature, or executive for decree-laws, legislative decrees and ordonnances (the country's
    EXECUTIVE_DOC_TYPES); the EU file adds 'council' for acts the Council adopted alone."""
    if hasattr(c, "enacted_by"):
        return c.enacted_by(doc_type, title)
    return "executive" if (doc_type or "") in getattr(c, "EXECUTIVE_DOC_TYPES", ()) else "legislature"


def law_rows(doc: dict, c) -> list[dict]:
    """One row per section of a law, each carrying the law's tags."""
    secs = merge_sections(doc, c.section_key)
    if hasattr(c, "postprocess_sections"):
        secs = c.postprocess_sections(secs)
    date = doc.get("date") or ""
    year = int(date[:4]) if date[:4].isdigit() else None
    title = doc.get("title", "")
    purpose = purpose_title(title, getattr(c, "TITLE_DESIGNATION", None))
    by = enacted_by(c, doc.get("doc_type", ""), title)
    law = {"doc_id": doc["doc_id"], "country": c.COUNTRY, "source": doc["source"], "doc_type": doc.get("doc_type", ""),
           "year": year, "date": date, "citation": doc.get("citation", ""), "doc_title": title,
           "purpose_title": purpose, "url": doc.get("url", ""),
           "law_type": law_type(c, doc.get("doc_type", ""), title, purpose), "enacted_by": by,
           # comparable: enacted by the legislature, text as enacted (Canada's is consolidated), 2008-2024
           "comparable": bool(by == "legislature" and getattr(c, "TEXT_VERSION", "as_enacted") == "as_enacted"
                              and year is not None and COMPARABLE_YEARS[0] <= year <= COMPARABLE_YEARS[1])}
    rows, k = [], 0
    for s in secs:
        operative = s["kind"] in OPERATIVE
        k += operative
        rows.append({**law, "section_id": f"{doc['doc_id']}#{s['section_label']}", "section_label": s["section_label"],
                     "kind": s["kind"], "heading": s["heading"], "part": s["part"],
                     "section_index": k if operative else 0, "n_words": s["n_words"], "text": s["text"]})
    return rows


# %% -------------------------------------------------------------------------------- 3. units
MIN_PIECE_WORDS = 15


def _pieces(text: str, rx: re.Pattern) -> list[str]:
    cuts = sorted({m.start() for m in rx.finditer(text)} | {0})
    out: list[str] = []
    for p in (text[a:b].strip() for a, b in zip(cuts, cuts[1:] + [len(text)])):
        if not p:
            continue
        if out and len(p.split()) < MIN_PIECE_WORDS:     # short pieces join the previous one
            out[-1] = f"{out[-1]}\n{p}"
        else:
            out.append(p)
    if len(out) > 1 and len(out[0].split()) < MIN_PIECE_WORDS:   # a short preamble line joins the first piece
        out[1] = f"{out[0]}\n{out[1]}"
        out = out[1:]
    return out


def split_units(df, kind: str, rx: re.Pattern):
    """Split every `kind` row at the country's cut points. New ids <section_id>#u<k>; heading = first line."""
    import pandas as pd
    mask = df["kind"].eq(kind) & df["text"].notna()
    rows = []
    for _, r in df[mask].iterrows():
        parts = _pieces(r["text"], rx)
        if len(parts) <= 1:
            rows.append(r.to_dict())
            continue
        for k, p in enumerate(parts, 1):
            d = r.to_dict()
            d.update(section_id=f"{r['section_id']}#u{k}", text=p, n_words=len(p.split()),
                     heading=p.split("\n", 1)[0][:200], section_index=float(r["section_index"]) + k / 1000)
            rows.append(d)
    return pd.concat([df[~mask], pd.DataFrame(rows, columns=df.columns)], ignore_index=True)


# %% ------------------------------------------------------------------------- 4. formal units
# A unit is formal if its heading is a formal heading, or its text opens with a formal formula and it is short
# (definitions excepted: those can be long, but must list several terms). Deliberately conservative: delegation,
# penalties, transitional rules, repeals and financial coverage carry policy content and are not flagged.
_I = re.I | re.U
FORMAL_HEADING = re.compile(r"^\s*(?:" + "|".join([
    r"short title", r"citation", r"commencement", r"extent", r"interpretation", r"definitions?",
    r"(?:extent|short title|commencement|citation)(?:[, ]+(?:and |& )?(?:extent|short title|commencement|citation|application))+",
    r"entry into force(?: and application)?", r"addressees", r"title and commencement",
    r"short title and commencement", r"commencement and transitional provisions?",
    r"inkrafttreten(?:[, ]+au(?:ß|ss)erkrafttreten)?", r"bekanntmachungserlaubnis", r"begriffsbestimmungen?",
    r"inkrafttreten und au(?:ß|ss)erkrafttreten",
    r"entr[ée]e en vigueur", r"d[ée]finitions?",
    r"entrada en vigor", r"definiciones", r"entrata in vigore", r"definizioni",
    r"clausola di invarianza finanziaria",
    r"inwerkingtreding", r"citeertitel", r"begripsbepalingen",
    r"ikrafttredelse(?: m\.?v\.?)?", r"ikrafttr[æe]den(?: m\.?v\.?)?", r"definisjoner", r"definitioner",
    r"voimaantulo", r"m[äa][äa]ritelm[äa]t", r"rakendussätted", r"seaduse jõustumine", r"jõustumine", r"mõisted",
    r"przepisy końcowe", r"wejście w życie", r"definicje", r"účinnost", r"vymezení pojmů",
    r"(?:minor and )?consequential amendments?(?: etc\.?)?", r"modification of enactments", r"schedules?",
    r"desarrollo reglamentario", r"habilitación (?:normativa|para el desarrollo reglamentario)",
    r"títulos? competenciales?", r"salvaguarda de rango", r"incorporación de (?:normas|derecho) de la unión europea",
    r"referendum und inkrafttreten",
]) + r")\s*\.?\s*$", _I)
ANY_LENGTH_TEXT = re.compile(r"^\s*(?:\(?1\)?\s*)?(?:" + "|".join([     # formal whatever their length
    r"\[dispositions déclarées non conformes", r"l'assemblée nationale et le sénat ont (?:délibéré|adopté)",
    r"(?:załącznik(?: nr \d+\w*)?\s+)?patrz oryginał\s*$", r"\(?załącznik (?:do ustawy )?stanowi oddzielną wkładkę",
    r"dieses gesetz untersteht dem (?:fakultativen )?referendum", r"le présent(?:e)? (?:loi|arrêté) est sujet(?:te)? au référendum",
]) + r")", _I)
FORMAL_TEXT = re.compile(r"^\s*(?:\(?1\)?\s*)?(?:" + "|".join([
    r"this (?:act|part) may be cited as", r"this act is the\b", r"diese(?:s)? (?:gesetz|verordnung) (?:kann|wird) .{0,40}zitiert",
    r"deze wet wordt aangehaald als", r"denne lov kan (?:kalles|betegnes)",
    r"this (?:act|regulation|directive|decision|part|section) (?:shall )?(?:comes?|enters?|come|enter) into (?:force|operation)",
    r"this (?:regulation|directive|decision) shall enter into force",
    r"(?:dieses|das) gesetz tritt", r"(?:die|diese) (?:verordnung|gesetz) tritt", r"tritt am .{0,60}in kraft",
    r"la présente loi (?:entre|entrera) en vigueur", r"(?:le|la|les) présent(?:e|es)? .{0,40} entr(?:e|ent|era|eront) en vigueur",
    r"la presente (?:ley|legge) (?:entrará|entrerà|entra) (?:en vigor|in vigore)",
    r"(?:esta|la presente) ley entrará en vigor", r"(?:il presente decreto|la presente legge) entra in vigore",
    r"deze wet treedt in werking", r"loven trer i kraft", r"(?:denne )?lov(?:en)? tr[æe]der i kraft",
    r"tämä laki tulee voimaan", r"ustawa wchodzi w życie", r"tento zákon nabývá účinnosti", r"käesolev seadus jõustub",
    r"seadus jõustub",
    r"schedule \d+ (?:contains|makes)", r"the schedules? (?:contains?|makes?)",
    r"legislation that is specified in a schedule to this act is amended",
    r"se habilita al gobierno para (?:dictar|desarrollar)",
    r"this regulation shall be binding in its entirety", r"this (?:directive|decision) is addressed to",
]) + r")", _I)
DEFINITION_TEXT = re.compile(r"^\s*(?:\(?1\)?\s*)?(?:" + "|".join([
    r"in this (?:act|part|chapter|section|schedule)\s*[—–-]?\s*(?:,|unless|“|\"|the following|“)",
    r"in this (?:act|part|chapter)\b.{0,60}\bmeans\b", r"for the purposes? of this (?:regulation|directive|act)\b.{0,40}\b(?:means|definitions? shall apply|following definitions)",
    r"im sinne dieses gesetzes (?:ist|sind|bedeutet|bezeichnet)", r"für die zwecke dieses gesetzes",
    r"au sens (?:de la présente loi|du présent)", r"pour l'application de la présente loi, on entend",
    r"a (?:los )?efectos de (?:esta|la presente) ley,? se entiende", r"ai fini della presente legge,? si intende",
    r"in deze wet (?:en de daarop berustende bepalingen )?wordt verstaan", r"i denne lov (?:forstås|menes|betyr)",
    r"tässä laissa tarkoitetaan", r"ilekroć w ustawie jest mowa", r"użyte w ustawie określenia oznaczają",
    r"pro účely tohoto zákona se rozumí", r"käesolevas seaduses kasutatakse",
]) + r")", _I)
_TERM = re.compile(r"\bmeans\b|\bbedeutet\b|\bbezeichnet\b|on entend|si intende|se entiende|wordt verstaan|"
                   r"tarkoitetaan|oznacza|se rozumí|forstås|\n\s*(?:\d+[.)]|[a-z][.)]|\(\w{1,3}\))\s", _I)
FORMAL_MAX_WORDS = 80   # entry-into-force and citation clauses are short


def is_formal(heading, text, n_words) -> bool:
    h = heading.strip() if isinstance(heading, str) else ""
    if h and FORMAL_HEADING.match(h):
        return True
    t = text[:400] if isinstance(text, str) else ""
    if ANY_LENGTH_TEXT.match(t):
        return True
    if DEFINITION_TEXT.match(t) and not h.lower().startswith("meaning of") and len(_TERM.findall(text or "")) >= 3:
        return True
    n = n_words if isinstance(n_words, (int, float)) and n_words == n_words else 0
    return bool(FORMAL_TEXT.match(t)) and n <= FORMAL_MAX_WORDS


# %% ------------------------------------------------------------------------------ the build
SECTION_COLUMNS = ["doc_id", "country", "source", "doc_type", "year", "date", "citation", "doc_title", "purpose_title",
                   "url", "law_type", "enacted_by", "comparable", "section_id", "section_label", "kind", "heading",
                   "part", "section_index", "n_words", "text"]


def iter_laws(c, data_dir: Path = DATA):
    for path in sorted((data_dir / "processed" / c.COUNTRY).glob("*/*.json")):
        try:
            yield json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue


def build_country(c, data_dir: Path = DATA, out_dir: Path = OUT) -> None:
    import numpy as np
    import pandas as pd

    rows: list[dict] = []
    for doc in iter_laws(c, Path(data_dir)):
        rows.extend(law_rows(doc, c))
    sec = pd.DataFrame(rows, columns=SECTION_COLUMNS)
    (Path(out_dir) / "sections").mkdir(parents=True, exist_ok=True)
    sec.to_parquet(Path(out_dir) / "sections" / f"{c.COUNTRY}.parquet", index=False)

    units = sec[sec.kind.isin(OPERATIVE)].drop(columns=["source", "doc_type", "date", "citation", "url", "section_label",
                                                        "part"])
    if getattr(c, "UNIT_SPLIT", None):
        units = split_units(units, *c.UNIT_SPLIT)
    units = units.sort_values(["doc_id", "section_index"]).reset_index(drop=True)
    units["split"] = units.section_id.str.contains("#u", regex=False)
    units["formal"] = np.array([is_formal(h, t, n) for h, t, n in zip(units.heading, units.text, units.n_words)],
                               dtype=bool)
    # the comparable laws whose sections get a topic code: new, amending and budget laws, non-formal units of 5+ words
    scope = units.comparable & units.law_type.isin(["new", "amending", "budget"]) & ~units.formal & (units.n_words >= 5)
    if hasattr(c, "in_topic_scope"):
        scope &= units.doc_id.map(c.in_topic_scope).astype(bool)
    units["topic_scope"] = scope
    (Path(out_dir) / "units").mkdir(parents=True, exist_ok=True)
    units.to_parquet(Path(out_dir) / "units" / f"{c.COUNTRY}.parquet", index=False)
    print(f"{c.COUNTRY}: {sec.doc_id.nunique():,} laws, {len(sec):,} sections, {len(units):,} units "
          f"({units.formal.mean():.1%} formal, {int(units.topic_scope.sum()):,} to code)", flush=True)


def load_country(name: str):
    """Import 1_countries/<name>.py (the folder name starts with a digit, so not with a plain import)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"country_{name}", ROOT / "1_countries" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(c) -> None:
    """Command line shared by the country files:
        python 1_countries/<country>.py download --years 2008-2024    scrape the source into <data>/processed
        python 1_countries/<country>.py download --ids <id> <id>       a few laws by their source id
        python 1_countries/<country>.py build                          sections and units from <data>/processed
    <data> is ./data (or $FRANKENSTEIN_DATA); put the deposited files there to skip the download."""
    import argparse
    ap = argparse.ArgumentParser(prog=f"{c.COUNTRY}.py", description=(c.__doc__ or "").strip().split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    dl = sub.add_parser("download", help="scrape the source into <data>/processed")
    dl.add_argument("--years", help="e.g. 2008-2024 (newest first) or 2020,2022")
    dl.add_argument("--ids", nargs="*", help="source ids of single laws")
    dl.add_argument("--limit", type=int, help="stop after this many new laws per year")
    sub.add_parser("build", help="sections and units from <data>/processed")
    a = ap.parse_args()
    if a.cmd == "download":
        from common.download import parse_years, run_download
        extra = {"ids": a.ids} if a.ids else {}
        run_download(c.Scraper, c.SETTINGS, years=parse_years(a.years) if a.years else None, limit=a.limit,
                     **getattr(c, "DOWNLOAD_OPTIONS", {}), **extra)
        if hasattr(c, "after_download"):      # source-specific repairs (EU titles)
            c.after_download()
    else:
        build_country(c)


# %% -------------------------------------------------------------------- language rules
# Each country file sets LANGUAGE. Law types are read off titles with these patterns; TF-IDF (3_divergence.py) is
# fitted once per language and drops the language's stop-words (stopwordsiso) plus the drafting words below.
_R = re.I
LANGUAGE_RULES = {
    "en": dict(
        ratification=re.compile(r"\bratif|^(?:on )?the conclusion of\b|^concerning the conclusion of\b", _R),
        budget=re.compile(r"\bappropriation|\bsupply act\b|\bsupply \(parliamentary departments\) act\b|\bfinance act\b|"
                          r"\bfinance \(no\. ?\d+\) act\b|\bbudget\b|\bconsolidated fund\b|\bcontinuing appropriations\b", _R),
        ceremonial=re.compile(r"^To (?:designate|name|rename|redesignate)\b|\bto designate the\b|\bCongressional Gold "
                              r"Medal\b|\b(?:Week|Day|Month) Act\b|\bcommemorative coin|\bcommemorat", _R),
        amending=re.compile(r"\bamend|\brepeal|\breauthoriz|^To (?:extend|revoke|reauthorize|modify|make technical "
                            r"corrections)\b|\bconsequential\b|\bmiscellaneous provisions\b|^(?:supplementing|correcting"
                            r"|extending|derogating|prolonging)\b", _R),
        stop="english"),
    "de": dict(
        ratification=re.compile(r"^Gesetz zu (?:dem|den|der)\s+(?:\w+\s+)?(?:Abkommen|Vertrag|Verträgen|Übereinkommen|"
                                r"Protokoll|Zusatzprotokoll|Änderungsprotokoll|Notenwechsel|Vereinbarung|Konvention|"
                                r"Satzung)|Vertragsgesetz", _R),
        budget=re.compile(r"Haushaltsgesetz|Haushaltsbegleitgesetz|Haushaltsplan|Nachtragshaushalt|Bundesfinanzgesetz|"
                          r"Budgetbegleitgesetz|Bundesfinanzrahmengesetz", _R),
        amending=re.compile(r"Änderung|ändern|geändert|Aufhebung|aufgehoben|Anpassung|Novelle|Ergänzung|Bereinigung",
                            _R),
        stop="abs absatz artikel bundesgesetz bundesgesetzes bgbl lautet wortfolge eingefügt angefügt ersetzt entfällt "
             "geändert"),
    "fr": dict(
        ratification=re.compile(r"autorisant (?:la ratification|l'approbation|l’approbation|l'adhésion|l’adhésion)", _R),
        budget=re.compile(r"\bde finances\b|financement de la sécurité sociale|\bde règlement\b|approbation des comptes",
                          _R),
        amending=re.compile(r"\bmodifiant\b|portant modification|\bcomplétant\b|\babrogeant\b|\bactualisant\b|ratifiant"
                            r" l['’]ordonnance|\bprorogeant\b|portant (?:extension|adaptation|actualisation|réforme)",
                            _R),
        stop="a au aux avec ce ces dans de des du elle en et eux il ils je la le les leur lui ma mais me même mes moi mon "
             "ne nos notre nous on ou par pas pour qu que qui sa se ses son sur ta te tes toi ton tu un une vos votre vous "
             "c d j l à m n s t y été être est sont ont a été cette cet celle celui ceux dont où lorsque ainsi sans sous "
             "entre après avant leurs selon article articles alinéa alinéas présente loi code mots sont remplacés phrase "
             "ainsi rédigé"),
    "es": dict(
        ratification=re.compile(r"autoriza la ratificación", _R),
        budget=re.compile(r"Presupuestos Generales|créditos? extraordinarios?|suplementos? de crédito", _R),
        amending=re.compile(r"\breforma\b.*\bLey\b|se modifican?|de modificación|modificación de la|se reforma|"
                            r"de reforma de|por la que se deroga", _R),
        stop="artículo artículos apartado apartados ley leyes redactado redacción siguiente queda"),
    "it": dict(
        ratification=re.compile(r"\bratifica\b|\badesione\b.*\besecuzione\b|\besecuzione dell[ae'’ ]\s*(?:accordo|"
                                r"convenzione|trattato|protocollo|scambio)", _R),
        budget=re.compile(r"bilancio di previsione|legge di bilancio|legge finanziaria|formazione del bilancio|"
                          r"rendiconto generale|assestamento del bilancio|legge di stabilità", _R),
        amending=re.compile(r"^(?:modific|integrazion|norme integrative|proroga|abrogazione|differimento)|\bmodifiche? "
                            r"(?:alla|al|all|agli|alle|della|del|dell)\b|\bintegrazioni? (?:alla|al|della|del)\b", _R),
        stop="articolo articoli comma commi legge decreto lettera parole sostituite sostituito inserito inseriti "
             "abrogato seguente seguenti"),
    "nl": dict(
        ratification=re.compile(r"goedkeuring van (?:het|de)\b.*\b(?:verdrag|overeenkomst|protocol|akkoord)", _R),
        budget=re.compile(r"begroting|slotwet|suppletoire", _R),
        amending=re.compile(r"\bwijziging\b|tot aanpassing|tot invoeging|tot intrekking|tot aanvulling", _R),
        stop="artikel artikelen lid leden wet wetten onderdeel onderdelen vervangen ingevoegd luidt"),
    "pl": dict(
        ratification=re.compile(r"o ratyfikacji|o wypowiedzeniu", _R),
        budget=re.compile(r"ustawa budżetowa|ustawy budżetowej|okołobudżetow", _R),
        amending=re.compile(r"o zmianie|o uchyleniu|o zmianach", _R),
        stop="art ust pkt lit ustawa ustawie ustawy brzmienie otrzymuje dodaje skreśla wyrazy zmiany wprowadza "
             "następujące"),
    "cs": dict(
        ratification=re.compile(r"ratifikac", _R),
        budget=re.compile(r"o státním rozpočtu", _R),
        amending=re.compile(r"kterým se (?:mění|ruší|doplňuje)|změně zákon", _R),
        stop="zákon zákona zákonů odst písm bod bodu čl slova nahrazují zrušuje doplňuje vkládá zní znění"),
    "et": dict(
        ratification=re.compile(r"ratifitseerimise|denonsseerimise|ühinemise seadus|konventsiooni\b.*seadus", _R),
        budget=re.compile(r"aasta (?:riigi|lisa)?eelarve|lisaeelarve", _R),
        amending=re.compile(r"muutmise|kehtetuks tunnistamise|täiendamise", _R),
        stop="seadus seaduse seaduses paragrahv paragrahvi lõige lõiget lõikes punkt punkti muudetakse sõnastatakse "
             "järgmiselt täiendatakse tunnistatakse kehtetuks"),
    "fi": dict(
        ratification=re.compile(r"voimaansaattamisesta|hyväksymisestä", _R),
        budget=re.compile(r"talousarvio", _R),
        amending=re.compile(r"muuttamisesta|kumoamisesta|väliaikaisesta muuttamisesta", _R),
        stop="laki lain lakiin momentti momentin kohta muutetaan lisätään kumotaan sellaisena"),
    "da": dict(
        ratification=re.compile(r"ratifikation|tiltrædelse af (?:konvention|overenskomst|aftale)", _R),
        budget=re.compile(r"finanslov|tillægsbevillingslov", _R),
        amending=re.compile(r"om ændring|ophævelse", _R),
        stop="lov loven stk nr ændring ændres affattes indsættes ophæves udgår"),
    "no": dict(
        ratification=re.compile(r"ratifikasjon", _R),
        budget=None,                      # Norway's budget is a Storting decision, not an Act
        amending=re.compile(r"\bendring|\boppheving", _R),
        stop="lov loven paragraf ledd endringer endres skal lyde"),
}


def stop_words(language: str):
    """sklearn's English list for English; otherwise stopwordsiso's list plus the drafting words above."""
    if language == "en":
        return "english"
    import stopwordsiso
    return sorted(set(stopwordsiso.stopwords(language)) | set(LANGUAGE_RULES[language]["stop"].split()))
