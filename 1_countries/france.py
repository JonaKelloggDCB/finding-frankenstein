# %% [markdown]
# # France: lois and ordonnances as published in the Journal officiel (DILA open data)
#
# **Drafting convention.** A French law is a run of articles ("Article 1er", "Article 2", ...), often grouped
# in titles, chapters and sections. A law that changes existing codes and laws says so article by article
# ("L'article L. 123-4 du code de ... est ainsi modifié : 1° ...") and quotes the new wording. Laws that
# Parliament adopts can carry articles the Conseil constitutionnel strikes as unrelated to the bill (cavaliers
# législatifs); the published text then prints a placeholder in their place.
#
# **Parsing rules.** DILA's bulk JORF dump stores every article, section and text as its own XML file. For each
# law (nature LOI, LOI_ORGANIQUE, LOI_CONSTIT, LOI_PROGRAMME, ORDONNANCE):
# * articles are ordered by the text's structure (STRUCT) and each section's STRUCTURE_TA; any article not
#   reachable from them is appended in id order; section titles become the article's `part`;
# * each article is one provision ("Art. 12"), one line per paragraph, line break or table row;
# * a placeholder such as "[Dispositions déclarées non conformes à la Constitution ...]" is kept, and flagged
#   formal later.
#
# **Metadata.** id: the JORF text id (JORFTEXT000051168007). title: the full title, its footnote marker
# removed. date: the date of the text (signature). citation: "Loi n° 2025-127". doc_type: loi, loi_organique,
# loi_constit, loi_programme or ordonnance. Ordonnances are made by the government (enacted_by "executive"),
# so they are not comparable with acts of a legislature. Kept in `metadata`: NOR, number, publication date.
# Légifrance's API needs an OAuth key; DILA publishes the same corpus as keyless bulk archives (about 1.6 GB),
# which the download step fetches into <data>/bulk/jorf/ and indexes once.

# %%
import gzip
import html as htmllib
import json
import logging
import re
import sys
import tarfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.build import main  # noqa: E402
from common.download import DATA, BaseScraper, LegalDocument, SkipDocument  # noqa: E402

COUNTRY, LANGUAGE = "france", "fr"
SETTINGS = {"base_url": "https://echanges.dila.gouv.fr/OPENDATA/JORF/", "min_interval_seconds": 1.0}
BULK_DIR = DATA / "bulk" / "jorf"
log = logging.getLogger(__name__)

# %% [markdown]
# ## 1. Download and parse
# fetch_bulk() downloads the latest full archive (Freemium_jorf_global_*) and every daily increment after it;
# build_index() streams them once into <data>/bulk/jorf/laws.jsonl.gz, one line per law with its articles in
# order. Delete the index to rebuild it after new archives.

# %%
NATURES = ("LOI", "LOI_ORGANIQUE", "LOI_CONSTIT", "LOI_PROGRAMME", "ORDONNANCE")
_NATURE_BYTES = (b'nature="LOI', b'nature="ORDONNANCE', b"<NATURE>LOI", b"<NATURE>ORDONNANCE")
TITLE_NOTE_RE = re.compile(r"\s*\(\d+\)\s*$")


def fetch_bulk(fetcher, bulk_dir: Path = BULK_DIR) -> None:
    """The latest global archive plus every daily increment published after it; files already here are skipped."""
    bulk_dir.mkdir(parents=True, exist_ok=True)
    listing = fetcher.get(SETTINGS["base_url"], use_cache=False).text
    names = sorted(set(re.findall(r'href="([^"]+\.tar\.gz)"', listing)))
    glob = [n for n in names if n.startswith("Freemium_jorf_global_")][-1]
    stamp = glob.removeprefix("Freemium_jorf_global_").removesuffix(".tar.gz")
    for name in [glob] + [n for n in names if n.startswith("JORF_")]:
        if name.startswith("JORF_") and name.removeprefix("JORF_").removesuffix(".tar.gz") < stamp:
            continue   # already inside the global dump
        target, part = bulk_dir / name, bulk_dir / (name + ".part")
        if target.exists() and target.stat().st_size and not part.exists():
            continue
        part.touch()
        with fetcher.client.stream("GET", SETTINGS["base_url"] + name) as resp, open(target, "wb") as fh:
            for chunk in resp.iter_bytes():
                fh.write(chunk)
        part.unlink()
        print(f"fetched {name}", flush=True)


class Scraper(BaseScraper):
    jurisdiction, source, doc_type = COUNTRY, "jorf", "loi"

    def discover(self, ids: list[str] | None = None, year: int | None = None, refresh_index: bool = False,
                 **_) -> Iterable[dict]:
        index = BULK_DIR / "laws.jsonl.gz"
        if refresh_index or not index.exists():
            if not any(BULK_DIR.glob("*.tar.gz")):
                fetch_bulk(self.fetcher)
            build_index(BULK_DIR, index)
        wanted = set(ids or [])
        with gzip.open(index, "rt", encoding="utf-8") as fh:
            for line in fh:
                law = json.loads(line)
                if wanted and law["cid"] not in wanted:
                    continue
                if year and (law.get("date") or "")[:4] != str(year):
                    continue
                yield {"id": law["cid"], "payload": law}

    def fetch(self, ref: dict) -> tuple[Any, str]:
        return ref["payload"], "json"

    def parse(self, ref: dict, raw: Any) -> LegalDocument:
        law = raw
        provisions = [a for a in law["articles"] if a["text"]]
        if not provisions:
            raise SkipDocument("no article text")
        nature, num = law["nature"], law.get("num") or ""
        kind = {"LOI": "Loi", "LOI_ORGANIQUE": "Loi organique", "LOI_CONSTIT": "Loi constitutionnelle",
                "LOI_PROGRAMME": "Loi de programme", "ORDONNANCE": "Ordonnance"}.get(nature, nature.title())
        return LegalDocument(
            jurisdiction=self.jurisdiction, source=self.source, doc_type=nature.lower(), identifier=law["cid"],
            title=TITLE_NOTE_RE.sub("", law.get("title") or ""), citation=f"{kind} n° {num}" if num else kind,
            date=law.get("date") or "", language="fr", url=f"https://www.legifrance.gouv.fr/jorf/id/{law['cid']}",
            text="\n\n".join(f"{p['label']}\n{p['text']}" for p in provisions), provisions=provisions,
            metadata={k: law.get(k, "") for k in ("nor", "num", "date_publi", "nature")})


def build_index(bulk_dir: Path, index: Path) -> None:
    """Stream every archive (global dump first) into the index: one line per law, articles in order."""
    from lxml import etree
    archives = sorted(bulk_dir.glob("*.tar.gz"), key=lambda p: (not p.name.startswith("Freemium"), p.name))
    archives = [a for a in archives if a.name != "sample.tar.gz" and not a.with_name(a.name + ".part").exists()]
    if not archives:
        raise FileNotFoundError(f"no JORF archives in {bulk_dir}")
    texts: dict[str, dict] = {}       # cid -> meta + top-level struct
    sections: dict[str, dict] = {}    # SCTA id -> {title, children}
    articles: dict[str, dict] = {}    # ARTI id -> {cid, num, text}
    for archive in archives:
        log.info("reading %s", archive.name)
        with tarfile.open(archive, mode="r|gz") as tar:
            for member in tar:
                if not member.isfile() or not member.name.endswith(".xml"):
                    continue
                name = member.name
                kind = ("article" if "/article/" in name else "section" if "/section_ta/" in name
                        else "version" if "/texte/version/" in name
                        else "struct" if "/texte/struct/" in name else None)
                if kind is None:
                    continue
                data = tar.extractfile(member).read()
                if not any(b in data for b in _NATURE_BYTES):
                    continue
                try:
                    root = etree.fromstring(data)
                except etree.XMLSyntaxError:
                    continue
                if kind == "article":
                    _read_article(root, articles)
                elif kind == "section":
                    _read_section(root, sections)
                else:
                    _read_text(root, kind, texts)

    by_text: dict[str, list[str]] = {}
    for aid, art in articles.items():
        by_text.setdefault(art["cid"], []).append(aid)
    tmp = index.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as out:
        for cid, meta in texts.items():
            if meta.get("nature") not in NATURES:
                continue
            ordered = _order(meta.get("struct", []), sections, articles)
            seen = {a for a, _ in ordered}
            ordered += [(a, "") for a in sorted(by_text.get(cid, [])) if a not in seen]
            arts = []
            for k, (aid, part) in enumerate(ordered, 1):
                art = articles.get(aid)
                if not art:
                    continue
                arts.append({"label": f"Art. {art['num']}" if art["num"] else f"Art. [{k}]", "heading": "",
                             "part": part, "text": art["text"]})
            out.write(json.dumps({**{k: v for k, v in meta.items() if k != "struct"}, "cid": cid, "articles": arts},
                                 ensure_ascii=False) + "\n")
    tmp.replace(index)


def _order(children: list, sections: dict, articles: dict, path: str = "", depth: int = 0) -> list:
    out = []
    for kind, ref_id, _title in children:
        if kind == "art":
            out.append((ref_id, path))
        elif depth < 12 and ref_id in sections:
            sec = sections[ref_id]
            sub = f"{path} > {sec['title']}" if path else sec["title"]
            out += _order(sec["children"], sections, articles, sub, depth + 1)
    return out


def _children(node) -> list:
    out = []
    if node is None:
        return out
    for el in node:
        if el.tag == "LIEN_ART":
            out.append(("art", el.get("id"), ""))
        elif el.tag == "LIEN_SECTION_TA":
            out.append(("sec", el.get("id"), (el.text or "").strip()))
    return out


def _read_text(root, kind: str, texts: dict) -> None:
    cid = root.findtext(".//META_TEXTE_CHRONICLE/CID") or root.findtext(".//META_COMMUN/ID")
    if not cid:
        return
    meta = texts.setdefault(cid, {})
    meta["nature"] = root.findtext(".//META_COMMUN/NATURE") or meta.get("nature", "")
    meta["num"] = root.findtext(".//META_TEXTE_CHRONICLE/NUM") or meta.get("num", "")
    meta["nor"] = root.findtext(".//META_TEXTE_CHRONICLE/NOR") or meta.get("nor", "")
    meta["date"] = _date(root.findtext(".//META_TEXTE_CHRONICLE/DATE_TEXTE")) or meta.get("date", "")
    meta["date_publi"] = _date(root.findtext(".//META_TEXTE_CHRONICLE/DATE_PUBLI")) or meta.get("date_publi", "")
    if kind == "version":
        meta["title"] = (root.findtext(".//TITREFULL") or root.findtext(".//TITRE") or "").strip()
    else:
        meta["struct"] = _children(root.find("STRUCT"))


def _read_section(root, sections: dict) -> None:
    sid = root.findtext("ID")
    if sid:
        sections[sid] = {"title": (root.findtext("TITRE_TA") or "").strip(),
                         "children": _children(root.find("STRUCTURE_TA"))}


def _read_article(root, articles: dict) -> None:
    aid = root.findtext(".//META_COMMUN/ID")
    texte = root.find("CONTEXTE/TEXTE")
    if not aid or texte is None:
        return
    articles[aid] = {"cid": texte.get("cid"), "num": (root.findtext(".//META_ARTICLE/NUM") or "").strip(),
                     "text": _content_text(root.find("BLOC_TEXTUEL/CONTENU"))}


def _content_text(node) -> str:
    """CONTENU html -> one line per paragraph / line break / table row."""
    from lxml import etree
    if node is None:
        return ""
    raw = etree.tostring(node, encoding="unicode")
    raw = re.sub(r"<br\s*/?>|</p>|</tr>|</li>|</h\d>", "\n", raw, flags=re.I)
    raw = re.sub(r"</t[dh]>", " ", raw, flags=re.I)
    raw = htmllib.unescape(re.sub(r"<[^>]+>", "", raw))
    lines = (re.sub(r"[ \t\xa0]+", " ", ln).strip() for ln in raw.split("\n"))
    return "\n".join(ln for ln in lines if ln)


def _date(value: str | None) -> str:
    value = (value or "").strip()
    return "" if not value or value.startswith("2999") else value[:10]


# %% [markdown]
# ## 2. From provisions to sections and units
# Every article is a section.

# %%
def section_key(label: str) -> tuple[str, str]:
    return label, "section"


EXECUTIVE_DOC_TYPES = {"ordonnance"}
# "LOI n° 2025-127 du 14 février 2025 visant à ..." -> "visant à ..."
TITLE_DESIGNATION = re.compile(r"^.*?\bdu \d{1,2}(?:er)? \w+ \d{4}\s*", re.I)

# %%
if __name__ == "__main__":
    main(sys.modules[__name__])
