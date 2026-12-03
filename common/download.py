"""Shared download machinery for the country files: one record schema, a polite HTTP client, storage.

Every country file in 1_countries/ defines a scraper with three steps:

    discover()  list the laws to fetch (ids or urls), usually year by year
    fetch()     download one law (the Fetcher below does the HTTP)
    parse()     turn the download into a LegalDocument: title, date, url, and `provisions`,
                the smallest citable units the source marks up ([{label, heading, text}, ...])

run_download() wires these together and writes one JSON file per law:

    <data>/processed/<country>/<source>/<doc_id>.json   the full record (this is what the dataset deposits)
    <data>/processed/<country>/<source>/<doc_id>.txt    the same law as plain text
    <data>/manifest.jsonl                               one line per stored law (used to skip unchanged laws)

The original HTML/XML/PDF downloads were not kept when the dataset was built, so the deposited JSON is the
earliest stage a replication can start from. Downloading again reproduces it only as far as the sources
have not changed since (dates of retrieval are in each record's `retrieved_at`).
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import time
import unicodedata
import urllib.robotparser as robotparser
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv("FRANKENSTEIN_DATA", ROOT / "data"))
log = logging.getLogger(__name__)


# %% ------------------------------------------------------------------------------- the record
def _slugify(value: str, max_len: int = 80) -> str:
    value = re.sub(r"[^\w\-]+", "-", value.strip().lower())
    value = re.sub(r"-+", "-", value).strip("-")
    return value[:max_len] or "untitled"


@dataclass
class LegalDocument:
    """One law, whatever its country. `provisions` keeps the source's own structure."""

    jurisdiction: str            # "us", "uk", "germany", ...
    source: str                  # "govinfo", "legislation_gov_uk", ...
    doc_type: str                # the source's own type ("statute", "loi", "muutoslaki", ...)
    identifier: str              # the source's id (public law number, CELEX, BGBl. reference, ...)
    title: str = ""
    citation: str = ""
    date: str = ""               # YYYY-MM-DD: signature, promulgation or publication (see each country)
    language: str = "en"
    url: str = ""
    text: str = ""               # the whole law as plain text
    metadata: dict[str, Any] = field(default_factory=dict)
    # one entry per citable unit, e.g. {"label": "s. 3(2)", "heading": "Definitions", "text": "..."};
    # enumerated items go on their own line inside "text"
    provisions: list[dict[str, str]] = field(default_factory=list)
    retrieved_at: str = ""
    content_hash: str = ""
    raw_path: str = ""
    processed_path: str = ""

    @property
    def doc_id(self) -> str:
        """Stable id, unique within (country, source): <country>.<source>.<slugified identifier>."""
        return f"{self.jurisdiction}.{self.source}.{_slugify(self.identifier)}"

    def finalize(self) -> "LegalDocument":
        if not self.retrieved_at:
            self.retrieved_at = datetime.now(timezone.utc).isoformat()
        self.content_hash = hashlib.sha256(self.text.encode("utf-8")).hexdigest()
        return self

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["doc_id"] = self.doc_id
        return d

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


class SkipDocument(Exception):
    """Raised by parse() for a law that turns out to be out of scope (not an error)."""


# %% ------------------------------------------------------------------------- text cleaning
_WS = re.compile(r"[ \t\f\v]+")
_MULTILINE = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """Unicode NFKC, one space between words, at most one blank line between paragraphs."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(_WS.sub(" ", line).strip() for line in text.split("\n"))
    text = _MULTILINE.sub("\n\n", text)
    return text.strip()


def html_to_text(html: str, *, content_selector: str | None = None) -> str:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "noscript", "nav", "header", "footer", "form"]):
        tag.decompose()
    root = soup.select_one(content_selector) if content_selector else soup.body or soup
    return normalize_text((root if root is not None else soup).get_text(separator="\n"))


def xml_to_text(xml: str, *, text_tags: tuple[str, ...] | None = None) -> str:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(xml, "xml")
    text = "\n".join(el.get_text(separator=" ") for el in soup.find_all(text_tags)) if text_tags \
        else soup.get_text(separator="\n")
    return normalize_text(text)


def pdf_to_text(pdf_bytes: bytes) -> str:
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(pdf_bytes))
        return normalize_text("\n\n".join(page.extract_text() or "" for page in reader.pages))
    except Exception:  # noqa: BLE001
        return ""


# %% -------------------------------------------------------------------- polite HTTP client
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class RetryableStatus(Exception):
    pass


class Fetcher:
    """GET with a minimum interval per host (or the host's robots.txt Crawl-delay if longer), retries with
    exponential back-off, robots.txt checks, and an on-disk cache keyed by sha256(url + params)."""

    def __init__(self, min_interval_seconds: float = 1.0, max_retries: int = 4, respect_robots: bool = True,
                 cache_enabled: bool = True, cache_dir: str | Path = ROOT / ".cache", timeout: float = 30.0):
        import httpx
        self.user_agent = os.getenv("SCRAPER_USER_AGENT", "frankenstein-replication/1.0 (+set SCRAPER_CONTACT_EMAIL)")
        self.min_interval, self.max_retries = float(min_interval_seconds), int(max_retries)
        self.respect_robots, self.cache_enabled = respect_robots, cache_enabled
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        headers = {"User-Agent": self.user_agent, "Accept": "*/*"}
        if os.getenv("SCRAPER_CONTACT_EMAIL"):
            headers["From"] = os.environ["SCRAPER_CONTACT_EMAIL"]
        self.client = httpx.Client(headers=headers, timeout=httpx.Timeout(timeout, connect=15.0),
                                   follow_redirects=True, http2=False)
        self._last: dict[str, float] = {}
        self._robots: dict[str, Any] = {}
        self._crawl_delay: dict[str, float] = {}

    def get(self, url: str, *, params: dict | None = None, headers: dict | None = None, use_cache: bool | None = None):
        self._check_robots(url)
        cache_on = self.cache_enabled if use_cache is None else use_cache
        key = self._cache_key(url, params)
        if cache_on and (cached := self._read_cache(key)) is not None:
            return cached
        resp = self._retrying(url, params=params, headers=headers)
        if cache_on:
            try:
                self._cache_path(key).write_bytes(resp.content)
            except OSError:
                pass
        return resp

    def get_json(self, url: str, **kwargs):
        return self.get(url, **kwargs).json()

    def post(self, url: str, *, json: dict | None = None, headers: dict | None = None):
        """POST for search APIs that take a JSON body: throttled and retried, never cached."""
        self._check_robots(url)
        return self._retrying(url, headers=headers, method="POST", json=json)

    def close(self) -> None:
        self.client.close()

    def _retrying(self, url, **kwargs):
        import httpx
        from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential
        return retry(reraise=True, stop=stop_after_attempt(self.max_retries),
                     wait=wait_exponential(multiplier=1, min=2, max=60),
                     retry=retry_if_exception_type((RetryableStatus, httpx.TransportError)))(self._raw)(url, **kwargs)

    def _throttle(self, url: str) -> None:
        host = urlparse(url).netloc
        if (last := self._last.get(host)) is not None:
            wait = max(self.min_interval, self._crawl_delay.get(host, 0.0)) - (time.monotonic() - last)
            if wait > 0:
                time.sleep(wait)
        self._last[host] = time.monotonic()

    def _raw(self, url, *, params=None, headers=None, method="GET", json=None):
        self._throttle(url)
        resp = self.client.request(method, url, params=params, headers=headers, json=json)
        if resp.status_code in RETRYABLE_STATUS:
            ra = resp.headers.get("Retry-After")
            if ra and ra.isdigit():
                time.sleep(min(int(ra), 120))
            raise RetryableStatus(f"{resp.status_code} for {url}")
        resp.raise_for_status()
        return resp

    def _check_robots(self, url: str) -> None:
        if not self.respect_robots:
            return
        p = urlparse(url)
        host = f"{p.scheme}://{p.netloc}"
        if host not in self._robots:
            rp = robotparser.RobotFileParser()
            try:
                r = self.client.get(f"{host}/robots.txt", timeout=15.0)
                rp.parse(r.text.splitlines() if r.status_code == 200 else [])
            except Exception:  # noqa: BLE001 - unreadable robots.txt: proceed, as most crawlers do
                rp = None
            self._robots[host] = rp
            if rp is not None and (delay := rp.crawl_delay(self.user_agent)):
                self._crawl_delay[p.netloc] = float(delay)
        rp = self._robots[host]
        if rp is not None and not rp.can_fetch(self.user_agent, url):
            raise PermissionError(f"robots.txt disallows fetching: {url}")

    def _cache_key(self, url: str, params: dict | None) -> str:
        raw = url + "?" + "&".join(f"{k}={v}" for k, v in sorted((params or {}).items()))
        return hashlib.sha256(raw.encode()).hexdigest()

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.cache"

    def _read_cache(self, key: str):
        import httpx
        path = self._cache_path(key)
        return httpx.Response(200, content=path.read_bytes()) if path.exists() else None


# %% ------------------------------------------------------------------------------ storage
class Storage:
    def __init__(self, data_dir: str | Path = DATA):
        self.data_dir = Path(data_dir)
        self.processed_dir = self.data_dir / "processed"
        self.manifest_path = self.data_dir / "manifest.jsonl"
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self._seen = set()
        if self.manifest_path.exists():
            for line in self.manifest_path.read_text(encoding="utf-8").splitlines():
                try:
                    self._seen.add(json.loads(line)["content_hash"])
                except (json.JSONDecodeError, KeyError):
                    continue

    def already_have(self, content_hash: str) -> bool:
        return content_hash in self._seen

    def save_document(self, doc: LegalDocument) -> Path:
        doc.finalize()
        out = self.processed_dir / doc.jurisdiction / doc.source
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{doc.doc_id}.txt").write_text(doc.text, encoding="utf-8")
        path = out / f"{doc.doc_id}.json"
        doc.processed_path = str(path)
        path.write_text(doc.to_json(), encoding="utf-8")
        record = {k: getattr(doc, k) for k in ("jurisdiction", "source", "doc_type", "title", "citation", "date",
                                               "url", "content_hash", "retrieved_at", "processed_path")}
        with self.manifest_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"doc_id": doc.doc_id, **record}, ensure_ascii=False) + "\n")
        self._seen.add(doc.content_hash)
        return path


# %% ------------------------------------------------------------------------- the scraper
class BaseScraper(ABC):
    jurisdiction: str = ""
    source: str = ""
    doc_type: str = ""

    def __init__(self, fetcher: Fetcher, storage: Storage, config: dict[str, Any] | None = None):
        self.fetcher, self.storage, self.config = fetcher, storage, config or {}
        self.failed: list[dict] = []

    @abstractmethod
    def discover(self, **kwargs) -> Iterable[dict]:
        """Yield refs (dicts with at least an id, plus a url or params) for the laws to fetch."""

    @abstractmethod
    def parse(self, ref: dict, raw: Any) -> LegalDocument:
        """Turn a ref and its download into a LegalDocument."""

    def fetch(self, ref: dict) -> tuple[Any, str]:
        resp = self.fetcher.get(ref["url"], params=ref.get("params"))
        return resp.content, "html"

    def run(self, limit: int | None = None, refresh: bool = False, **kwargs) -> Iterator[LegalDocument]:
        count = 0
        for ref in self.discover(**kwargs):
            if limit is not None and count >= limit:
                break
            try:
                payload, _ = self.fetch(ref)
                doc = self.parse(ref, payload)
            except SkipDocument:
                continue
            except Exception as exc:  # noqa: BLE001 - one bad law should not stop a backfill
                log.warning("skipping %s: %s: %s", ref.get("id"), type(exc).__name__, exc)
                self.failed.append({"id": ref.get("id"), "error": f"{type(exc).__name__}: {exc}"})
                continue
            doc.jurisdiction = doc.jurisdiction or self.jurisdiction
            doc.source = doc.source or self.source
            doc.doc_type = doc.doc_type or self.doc_type
            doc.finalize()
            if self.storage.already_have(doc.content_hash) and not refresh:
                continue
            self.storage.save_document(doc)
            count += 1
            yield doc


def run_download(scraper_cls, settings: dict, years: list[int] | None = None, data_dir: str | Path = DATA,
                 limit: int | None = None, **kwargs) -> None:
    """Download one country, year by year (newest first), into <data_dir>/processed.

    settings: base_url, min_interval_seconds and auth_env (name of the environment variable that holds an API key),
    as given at the top of each country file. kwargs go to discover(): ids=[...], or source-specific options.
    """
    fetcher = Fetcher(min_interval_seconds=settings.get("min_interval_seconds", 1.0))
    config = dict(settings)
    if settings.get("auth_env"):
        config["auth_token"] = os.getenv(settings["auth_env"], "")
    scraper = scraper_cls(fetcher=fetcher, storage=Storage(data_dir), config=config)
    try:
        for year in years or [None]:
            args = {**kwargs, **({"year": year} if year is not None else {})}
            saved = sum(1 for _ in scraper.run(limit=limit, **args))
            print(f"{scraper.jurisdiction} {year or ''}: {saved} new laws, {len(scraper.failed)} failures so far",
                  flush=True)
    finally:
        fetcher.close()


def parse_years(spec: str) -> list[int]:
    """"2008-2024" -> [2024, ..., 2008]; "2020,2022" -> [2020, 2022]."""
    years: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = (int(x) for x in part.split("-"))
            years.extend(range(max(a, b), min(a, b) - 1, -1))
        else:
            years.append(int(part))
    return years
