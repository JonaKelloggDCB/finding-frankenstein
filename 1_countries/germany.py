# %% [markdown]
# # Germany: federal laws as promulgated in the Bundesgesetzblatt Teil I (OffeneGesetze.de, recht.bund.de)
#
# **Drafting convention.** A law is printed in the federal gazette (Bundesgesetzblatt, BGBl. I) under its title
# and a "Vom <date>" line, followed by the enacting clause ("Der Bundestag hat ... das folgende Gesetz
# beschlossen:"). A new law runs in paragraphs ("§ 1"); a law that amends several laws (an Artikelgesetz) runs in
# articles ("Artikel 1  Änderung des Einkommensteuergesetzes"), each quoting the new wording („§ 9a ..."). The
# signature formula ("Die verfassungsmäßigen Rechte des Bundesrates sind gewahrt ...") ends the law; attachments
# (Anlage) can follow. An issue of the gazette holds several laws, ordinances and notices.
#
# **Parsing rules.** The gazette is a two-column PDF (1949-1990s scans with an OCR text layer).
# * Text is read band by band: blocks that span the gutter (titles, "Vom ...", signatures) stay in place and the
#   blocks between them are read left column first. Running headers and footnotes (smaller type) are dropped;
#   words hyphenated across lines are joined.
# * An issue is cut into documents at each title followed by a "Vom <date>" line; a document is a law when the
#   enacting clause follows (ordinances, notices and corrections are skipped).
# * Sections are "Artikel N" headings when the law has any, otherwise "§ N" headings. A heading counts only when
#   it stands alone as its own block and does not open a quotation, so a „§ 9a inserted into another law stays
#   with the Artikel that inserts it. A centred line under it is its heading.
# * A short law without headings is one section ("Text"). After the signatures only attachments (Anlage N) are
#   kept, as annexes.
#
# **Metadata.** id: "bgbl1-2018-40-1" (year, issue, k-th document in the issue). title and date (of the law):
# from OffeneGesetze's index for 1949-2022 (matched to the printed title), else from the PDF. citation: "BGBl. I
# 2018 S. 1234" (from 2023: "BGBl. 2023 I Nr. 5"). doc_type: gesetz. Kept in `metadata`: issue number and date,
# PDF and printed page, whether the text is OCR (before 1998). Collected: 1949 on. OffeneGesetze (Open Knowledge
# Foundation Germany) republishes the gazette PDFs with a text layer, one archive per year to 2021; since 2023
# every promulgation is its own "issue" on the official recht.bund.de (robots.txt asks for 30 s per request).

# %%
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

COUNTRY, LANGUAGE = "germany", "de"
SETTINGS = {"base_url": "https://offenegesetze.de/", "min_interval_seconds": 1.0}
BULK_DIR = DATA / "bulk" / "bgbl"      # the issue PDFs: <year>/bgbl1_<year>_<issue>.pdf, and <year>.json indexes
log = logging.getLogger(__name__)

# %% [markdown]
# ## 1. Download and parse

# %%
ARCHIVE = "https://media.offenegesetze.de/bgbl1/{year}.tar.bz2"
RECHT_FROM = 2023      # since 2023 the gazette is electronic, one promulgation per "issue", on recht.bund.de
RECHT_SITEMAP = "https://www.recht.bund.de/XMLSitemaps/Sitemap_Verkuendungen.xml"
RECHT_PDF = "https://www.recht.bund.de/bgbl/1/{year}/{number}/regelungstext.pdf?__blob=publicationFile&v=1"
API = "https://api.offenegesetze.de/v1/veroeffentlichung/"
SITE = "https://offenegesetze.de/veroeffentlichung/bgbl1/{year}/{number}#page={page}"
MONTHS = {m: i for i, m in enumerate(("januar februar märz april mai juni juli august september "
                                      "oktober november dezember").split(), 1)}
MONTHS["marz"] = 3
# OCR variants seen: "Vom 25/Februar 1985", ".Vom 19. Dezember 1985", "Vom 20. März.1985"
VOM_RE = re.compile(r"^\W{0,3}Vom\s+(\d{1,2})\s*[./,]?\s*([A-Za-zäÄ]{3,})\s*[.,]?\s*(\d{4})\s*[.,]?\s*$")
# "Der Bundestag hat ... beschlossen", "Auf Grund des Artikels 107 ... hat der Bundestag ... beschlossen"
ENACT_RE = re.compile(r"Bundestag\W{0,3}\s+hat\b.{0,160}?beschlossen|hat\s+der\s+Bundestag\b.{0,160}?beschlossen",
                      re.S)
SIGN_RE = re.compile(r"^(?:Die\s+verfassungsmäßigen\s+Rechte|Das\s+vorstehende\s+Gesetz\s+wird\s+hiermit"
                     r"|Die\s+Zustimmung\s+des\s+Bundesrates|Die\s+Rechte\s+des\s+Bundesrates)")
ART_RE = re.compile(r"^Art(?:ikel|\.)\s+(\d+[a-z]?|[IVXLC]+)\s*\.?$")
PARA_RE = re.compile(r"^§\s*(\d+[a-z]?)\s*\.?$")
ANLAGE_RE = re.compile(r"^(Anlage(?:\s+(?:\d+[a-z]?|[IVX]+|[A-Z]))?)\s*(?:\(zu .{0,80}\))?\s*$")
OTHER_DOC_RE = re.compile(r"^(?:Berichtigung|Bekanntmachung|Hinweis auf|Herausgeber|Verordnung|Erste |Zweite )")
QUOTE_OPEN = ("„", "»", "\"", "'", ",,")
TITLE_START_RE = re.compile(r"^(?!Dieses\b|Das\b|Der\b|Die\b)(?:[A-ZÄÖÜ]\w+\s+)?(?:Gesetz|Verordnung|Bekanntmachung"
                            r"|Berichtigung|Anordnung|Erlaß|Erlass|Beschluß|Beschluss|Entscheidung)"
                            r"|^[A-ZÄÖÜ]\w*(?:gesetz|ordnung)\b")
LAW_TITLE_RE = re.compile(r"^(?:[A-ZÄÖÜ]\w+\s+)?Gesetz\b|^[A-ZÄÖÜ]\w*gesetz\b|gesetz\b|Gesetz\)")
HEADER_BAND = 72        # pt from the top: running header "2010 Bundesgesetzblatt Jahrgang ..."


class Scraper(BaseScraper):
    jurisdiction, source, doc_type = COUNTRY, "bgbl", "gesetz"
    bulk_dir = BULK_DIR

    def discover(self, ids: list[str] | None = None, year: int | None = None, **_) -> Iterable[dict]:
        wanted: dict[int, set[str]] = {}
        for i in ids or []:
            m = re.match(r"^bgbl1-(\d{4})-(\d+)-(\d+)$", i)
            if not m:
                raise ValueError(f"expected an id like bgbl1-2018-40-1, got {i!r}")
            wanted.setdefault(int(m.group(1)), set()).add(i)
        years = sorted(wanted) if wanted else [year] if year else []
        if not years:
            raise ValueError("germany needs --years or --ids")
        for y in years:
            pdf_dir = self.bulk_dir / str(y)
            if y >= RECHT_FROM:
                index, pages = {}, self._recht_issues(y)
                issues = sorted(pages)
            else:
                pages = {}
                index = self._index(y)
                self._unpack_archive(y, pdf_dir)
                issues = sorted(set(index) | {_issue_no(p) for p in pdf_dir.glob("*.pdf")})
            for number in issues:
                if wanted and not any(i.startswith(f"bgbl1-{y}-{number}-") for i in wanted[y]):
                    continue
                pdf = self._issue_pdf(y, number, pdf_dir)
                if pdf is None:
                    continue
                for k, doc in enumerate(split_issue(pdf), 1):
                    did = f"bgbl1-{y}-{number}-{k}"
                    if (wanted and did not in wanted[y]) or not doc["is_law"]:
                        continue
                    yield {"id": did, "year": y, "number": number, "doc": doc, "page_url": pages.get(number, ""),
                           "entry": _match(index.get(number, []), doc)}

    def fetch(self, ref: dict) -> tuple[Any, str]:
        return ref["doc"], "json"

    def parse(self, ref: dict, raw: Any) -> LegalDocument:
        doc, entry, y, number = raw, ref.get("entry") or {}, ref["year"], ref["number"]
        provisions = sections(doc["blocks"])
        if not any(p["label"].startswith(("Art.", "§", "Text")) for p in provisions):
            raise SkipDocument("no sections")
        title = entry.get("title") or doc["title"]
        date = (entry.get("law_date") or "")[:10] or doc["date"]
        page = entry.get("page")
        citation = (f"BGBl. I {y} S. {page}" if page and y <= 2022
                    else f"BGBl. {y} I Nr. {number}" if y >= 2023 else f"BGBl. I {y} Nr. {number}")
        return LegalDocument(
            jurisdiction=self.jurisdiction, source=self.source, doc_type="gesetz",
            identifier=ref["id"], title=title, citation=citation, date=date, language="de",
            url=ref.get("page_url") or SITE.format(year=y, number=number, page=doc["pdf_page"]),
            text="\n\n".join(f"{p['label']} {p['heading']}".strip() + "\n" + p["text"] for p in provisions),
            provisions=provisions,
            metadata={"issue": number, "issue_date": (entry.get("date") or "")[:10], "pdf_page": doc["pdf_page"],
                      "printed_page": page or "", "offenegesetze_id": entry.get("id", ""), "ocr": y < 1998})

    def _unpack_archive(self, year: int, out: Path) -> None:
        """Unpack OffeneGesetze's yearly archive into <bulk>/<year>/ (once). Issues missing from an archive (all of
        2022 at the time of writing) are fetched one by one by _issue_pdf."""
        if out.is_dir() and any(out.glob("*.pdf")):
            return
        out.mkdir(parents=True, exist_ok=True)
        archive = self.bulk_dir / f"{year}.tar.bz2"
        if not archive.exists():
            try:
                data = self.fetcher.get(ARCHIVE.format(year=year), use_cache=False).content
            except Exception as exc:  # noqa: BLE001
                log.warning("no yearly archive for %s (%s); fetching issues one by one", year, exc)
                return
            tmp = archive.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(archive)
        with tarfile.open(archive, "r:bz2") as tar:
            for m in tar:
                if m.isfile() and m.name.endswith(".pdf"):
                    (out / Path(m.name).name).write_bytes(tar.extractfile(m).read())
        archive.unlink()   # the unpacked PDFs are the raw copy; don't store them twice

    def _issue_pdf(self, year: int, number: int, pdf_dir: Path) -> Path | None:
        """The issue PDF on disk, downloading it if needed (kept: it is the raw source)."""
        path = pdf_dir / f"bgbl1_{year}_{number}.pdf"
        if path.exists():
            return path
        url = (RECHT_PDF.format(year=year, number=number) if year >= RECHT_FROM
               else f"https://media.offenegesetze.de/bgbl1/{year}/{path.name}")
        try:
            data = self.fetcher.get(url, use_cache=False).content
        except Exception as exc:  # noqa: BLE001
            log.warning("could not fetch BGBl I %s Nr. %s: %s", year, number, exc)
            return None
        if not data.startswith(b"%PDF"):
            log.warning("BGBl I %s Nr. %s: not a PDF", year, number)
            return None
        pdf_dir.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def _recht_issues(self, year: int) -> dict[int, str]:
        """Teil I promulgations of a year on recht.bund.de (from its sitemap): number -> page URL."""
        if not hasattr(self, "_sitemap"):
            self._sitemap = self.fetcher.get(RECHT_SITEMAP, use_cache=False).text
        out = {}
        for loc in re.findall(r"<loc>([^<]+)</loc>", self._sitemap):
            m = re.search(rf"/bgbl/1/{year}/(\d+)/", loc)
            if m:
                out[int(m.group(1))] = loc.strip()
        return out

    def _index(self, year: int) -> dict[int, list[dict]]:
        """OffeneGesetze's entries per issue number (1949-2022; empty for later years), saved as <bulk>/<year>.json."""
        path = self.bulk_dir / f"{year}.json"
        if path.exists():
            entries = json.loads(path.read_text())
        else:
            entries, url, params = [], API, {"year": year, "kind": "bgbl1", "limit": 100}
            while url:
                data = self.fetcher.get(url, params=params, use_cache=False).json()
                entries += [{k: r.get(k) for k in ("id", "number", "order", "title", "law_date", "date", "page",
                                                   "pdf_page", "num_pages")} for r in data.get("results", [])]
                url, params = data.get("next"), None
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(entries, ensure_ascii=False))
        out: dict[int, list[dict]] = {}
        for e in entries:
            out.setdefault(int(e["number"]), []).append(e)
        return out


def _issue_no(pdf: Path) -> int:
    m = re.search(r"_(\d+)\.pdf$", pdf.name)
    return int(m.group(1)) if m else 0


def _match(entries: list[dict], doc: dict) -> dict | None:
    """The index entry for a document: the most similar title with the same law date; failing that (OCR-damaged
    title), the only law-like entry of the issue with that date."""
    words = _words(doc["title"])
    best, best_score = None, 0.0
    for e in entries:
        ew = _words(e.get("title") or "")
        score = len(words & ew) / max(1, len(words | ew))
        if (e.get("law_date") or "")[:10] == doc["date"]:
            # a short listed title ("Finanzverfassungsgesetz") contained in the printed one
            score = max(score, len(words & ew) / len(ew) if len(ew) >= 1 and words & ew else 0) + 0.5
        if score > best_score:
            best, best_score = e, score
    if best_score >= 0.8 or (best_score >= 0.6 and len(words) <= 3):
        return best
    same_day = [e for e in entries if (e.get("law_date") or "")[:10] == doc["date"]
                and LAW_TITLE_RE.search(e.get("title") or "")]
    return same_day[0] if len(same_day) == 1 else None


def _words(title: str) -> set[str]:
    return set(re.findall(r"[a-zäöüß]{3,}", title.lower()))


# ----------------------------------------------------------------------- page layout
def page_blocks(page) -> list[tuple[str, bool]]:
    """One page -> (text, centred) blocks in reading order (two-column aware, headers and footnotes dropped)."""
    blocks = [b for b in page.get_text("dict")["blocks"] if b.get("type") == 0]
    spans = [s for b in blocks for ln in b["lines"] for s in ln["spans"] if s["text"].strip()]
    if not spans:
        return []
    mid = (min(s["bbox"][0] for s in spans) + max(s["bbox"][2] for s in spans)) / 2
    raw = []
    for b in blocks:
        # OCR blocks can merge a left-column line with right-column text on the same baseline: split a line where
        # a gutter-sized gap falls near the middle
        sides: dict[str, list] = {}
        for line in b["lines"]:
            parts = _split_at_gutter(sorted((s for s in line["spans"] if s["text"]), key=lambda s: s["bbox"][0]), mid)
            parts = [p for p in (_trim(p) for p in parts) if p]
            for part in parts:
                x0, x1 = part[0]["bbox"][0], part[-1]["bbox"][2]
                side = "F" if x0 < mid - 15 and x1 > mid + 15 else "L" if (x0 + x1) / 2 < mid else "R"
                sides.setdefault(side, []).append(part)
        if "F" in sides and len(sides) > 1:   # mostly full-width block: keep it whole
            sides = {"F": [p for k in ("F", "L", "R") for p in sides.get(k, [])]}
        for lines in sides.values():
            text = _join_lines([_span_text(part) for part in lines])
            if not text:
                continue
            boxes = [s["bbox"] for part in lines for s in part]
            raw.append({"x0": min(x[0] for x in boxes), "y0": min(x[1] for x in boxes),
                        "x1": max(x[2] for x in boxes), "y1": max(x[3] for x in boxes),
                        "size": max(s["size"] for part in lines for s in part), "text": text})
    raw = [b for b in raw if not (b["y1"] < HEADER_BAND and re.search(r"Bundesgesetzblatt|^\d+$", b["text"]))]
    if not raw:
        return []
    # body type size = the most common size by amount of text; footnotes are clearly smaller
    weight: dict[float, int] = {}
    for b in raw:
        weight[round(b["size"])] = weight.get(round(b["size"]), 0) + len(b["text"])
    body = max(weight, key=weight.get)
    raw = [b for b in raw if b["size"] >= body - 1.5 or len(b["text"]) < 40]
    for b in raw:
        b["side"] = "F" if b["x0"] < mid - 15 and b["x1"] > mid + 15 else "L" if (b["x0"] + b["x1"]) / 2 < mid else "R"
    bounds = {"F": (min(b["x0"] for b in raw), max(b["x1"] for b in raw))}
    for side in ("L", "R"):
        col = [b for b in raw if b["side"] == side]
        bounds[side] = (min(b["x0"] for b in col), max(b["x1"] for b in col)) if col else bounds["F"]

    def centred(b) -> bool:
        lo, hi = bounds[b["side"]]
        left, right = b["x0"] - lo, hi - b["x1"]
        return left > 6 and right > 6 and abs(left - right) < max(20, 0.15 * (hi - lo))

    out: list[tuple[str, bool]] = []
    band: list[dict] = []

    def flush():
        out.extend((b["text"], centred(b)) for b in sorted(band, key=lambda b: (b["side"] == "R", b["y0"])))
        band.clear()

    for b in sorted(raw, key=lambda b: (b["y0"], b["x0"])):
        if b["side"] == "F":
            flush()
            out.append((b["text"], centred(b)))
        else:
            band.append(b)
    flush()
    return out


def _trim(part: list) -> list:
    while part and not part[0]["text"].strip():
        part = part[1:]
    while part and not part[-1]["text"].strip():
        part = part[:-1]
    return part


def _span_text(part: list) -> str:
    """Join a line's spans, adding the space a PDF leaves implicit as a gap between words."""
    out = ""
    for prev, cur in zip([None] + part[:-1], part):
        if (prev is not None and cur["bbox"][0] - prev["bbox"][2] > 1.5
                and not out.endswith(" ") and not cur["text"].startswith(" ")):
            out += " "
        out += cur["text"]
    return out


def _split_at_gutter(spans: list, mid: float) -> list[list]:
    """Split one line's spans where a gap of 8pt+ straddles the gutter."""
    if not spans:
        return []
    parts = [[spans[0]]]
    for prev, cur in zip(spans, spans[1:]):
        gap0, gap1 = prev["bbox"][2], cur["bbox"][0]
        if gap1 - gap0 >= 8 and gap0 <= mid + 3 and gap1 >= mid - 3 and cur["text"].strip() and prev["text"].strip():
            parts.append([cur])
        else:
            parts[-1].append(cur)
    return parts


def _join_lines(lines: list[str]) -> str:
    text = ""
    for line in (ln.strip() for ln in lines):
        if not line:
            continue
        if text.endswith("-") and line[:1].islower() and not text.endswith(" -"):
            text = text[:-1] + line           # Melde-/register -> Melderegister
        else:
            text = f"{text} {line}" if text else line
    return re.sub(r"\s+", " ", text).strip()


def split_issue(pdf: Path) -> list[dict]:
    """An issue PDF -> its documents, in order, each with blocks, title, date and a law flag."""
    import pymupdf
    stream: list[tuple[int, str, bool]] = []
    with pymupdf.open(pdf) as d:
        for pno, page in enumerate(d, 1):
            stream += [(pno, t, c) for t, c in page_blocks(page)]
    starts = []   # (title start index, "Vom" index, date)
    for i, (_, t, _c) in enumerate(stream):
        m = VOM_RE.match(t)
        if not m:
            continue
        date = _date(*m.groups())
        if not date:
            continue
        # the title: the blocks just above "Vom" on the same page, from the nearest one that reads like a title
        # ("Gesetz ...", "Zweite Verordnung ...")
        j = i
        while (j > 0 and i - j < 4 and stream[j - 1][0] == stream[i][0] and _title_like(stream[j - 1][1])
               and (not starts or j - 1 > starts[-1][1])):
            j -= 1
        if j == i:
            continue
        j = next((k for k in range(i - 1, j - 1, -1) if TITLE_START_RE.match(stream[k][1])), i - 1)
        starts.append((j, i, date))
    docs = []
    for n, (j, i, date) in enumerate(starts):
        end = starts[n + 1][0] if n + 1 < len(starts) else len(stream)
        blocks = [[t, c] for _, t, c in stream[j:end]]
        title = " ".join(t for _, t, _c in stream[j:i])
        head = " ".join(t for _, t, _c in stream[i + 1:i + 4])
        docs.append({"title": _clean_title(title), "date": date, "pdf_page": stream[j][0],
                     "blocks": blocks[i - j:], "is_law": bool(ENACT_RE.search(head))})
    return docs


SIGNATURE_LINE_RE = re.compile(r"(?:\b\w ){4,}|^(?:Berlin|Bonn)[^,]{0,20}, den |^(?:Der|Die) Bundes|^Dr\. |"
                               r"\d{1,2}\.\s?\d{1,2}\.\s?\d{4}|^\d{1,2}[.,]\s?\d{1,2}\.\s?\d{2}\b|\.\s\.\s\.")


def _title_like(t: str) -> bool:
    return (3 <= len(t) <= 400 and not t.endswith((";", ",")) and not SIGN_RE.match(t)
            and not SIGNATURE_LINE_RE.search(t[:60]) and not re.search(r"\.\s?\.\s?\.\s?\.", t))


def _clean_title(t: str) -> str:
    t = re.sub(r"^[\s.,·•*]+", "", t)
    t = re.sub(r"\s*\*\)?\s*$", "", t)
    return re.sub(r"\s+", " ", t).strip()


def _date(day: str, month: str, year: str) -> str:
    import difflib
    month = month.lower()
    mo = MONTHS.get(month)
    if not mo:   # OCR typos: "Dezernber", "Feburar"
        close = difflib.get_close_matches(month, MONTHS, n=1, cutoff=0.75)
        mo = MONTHS[close[0]] if close else None
    if not mo or not 1 <= int(day) <= 31:
        return ""
    return f"{int(year):04d}-{mo:02d}-{int(day):02d}"


def sections(blocks: list) -> list[dict[str, str]]:
    """Document blocks (from the "Vom" line on) -> provisions: Preamble, Art./§ sections, Anlagen."""
    centred = {k for k, b in enumerate(blocks) if not isinstance(b, str) and b[1]}
    blocks = [b if isinstance(b, str) else b[0] for b in blocks]
    sign = next((k for k, t in enumerate(blocks) if SIGN_RE.match(t)), len(blocks))
    body, after = blocks[:sign], blocks[sign:]
    has_art = any(ART_RE.match(t) for t in body)
    head_re = ART_RE if has_art else PARA_RE
    provisions: list[dict[str, str]] = []
    label, heading, lines, want_heading = "Preamble", "", [], False

    def flush():
        if lines:
            provisions.append({"label": label, "heading": heading, "text": "\n".join(lines)})
        lines.clear()

    for k, t in enumerate(body):
        m = head_re.match(t)
        if m:
            flush()
            label = f"Art. {m.group(1)}" if has_art else f"§ {m.group(1)}"
            heading, want_heading = "", True
            continue
        if heading and k in centred and k - 1 in centred and len(heading) + len(t) < 200 and not lines \
                and not t.startswith(("(", *QUOTE_OPEN)):
            heading = f"{heading} {t}"   # heading set over two lines
            continue
        if want_heading and k in centred and len(t) < 160 and not t.startswith(("(", *QUOTE_OPEN)) \
                and not re.match(r"^\d+\.", t) and not t.endswith((".", ":", ";")):
            heading, want_heading = t, False
            continue
        want_heading = False
        lines.append(t)
    flush()
    if not any(p["label"] != "Preamble" for p in provisions):
        # short law without headings: everything after the enacting clause is its text
        pre = provisions[0]["text"].split("\n") if provisions else []
        k = next((n for n, t in enumerate(pre) if ENACT_RE.search(t)), 0)
        if pre[k + 1:]:
            provisions = [{"label": "Preamble", "heading": "", "text": "\n".join(pre[:k + 1])},
                          {"label": "Text", "heading": "", "text": "\n".join(pre[k + 1:])}]
    label, lines = None, []          # attachments after the signatures
    for t in after:
        m = ANLAGE_RE.match(t)
        if m:
            if label and lines:
                provisions.append({"label": label, "heading": "", "text": "\n".join(lines)})
            label, lines = m.group(1), []
            continue
        if label and OTHER_DOC_RE.match(t) and len(t) < 200:
            break
        if label:
            lines.append(t)
    if label and lines:
        provisions.append({"label": label, "heading": "", "text": "\n".join(lines)})
    return provisions


# %% [markdown]
# ## 2. From provisions to sections and units

# %%
def section_key(label: str) -> tuple[str, str]:
    return label, ("annex" if label.startswith("Anlage") else "section")


# "Gesetz zur Änderung des ..." -> "Änderung des ..."; "Zweites Gesetz über die ..." -> "..."
TITLE_DESIGNATION = re.compile(r"^(?:[A-ZÄÖÜ]\w+es\s+)?Gesetz\s+(?:zur|zum|über\s+(?:die|den|das)?|für\s+(?:die|den|das)?)?"
                               r"\s*", re.I)

# %%
if __name__ == "__main__":
    main(sys.modules[__name__])
