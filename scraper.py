"""
scraper.py — Ultimate_Advisor
==============================
Two-phase web scraper for the AUC course catalog (Acalog system).

Phase 1 — List pages
    Iterates all paginated course-listing pages to collect every course's
    Acalog ID (coid), code, title, and raw credit string.
    URL pattern:
        https://catalog.aucegypt.edu/content.php
            ?catoid=44&navoid=2294
            &filter[item_type]=3&filter[only_active]=1&filter[3]=1
            &filter[cpage]={page}

Phase 2 — Detail pages
    Fetches each course's nopop detail page to extract the description,
    prerequisite text, and corequisite text.
    URL pattern:
        https://catalog.aucegypt.edu/preview_course_nopop.php
            ?catoid=44&coid={coid}

Output
    auc_courses_raw.json  — one JSON object per course, all fields present.

Usage
    python scraper.py

Polite scraping
    DELAY_LIST_PAGE and DELAY_DETAIL_PAGE control inter-request sleeps.
    The scraper also writes a checkpoint after Phase 1 so that if Phase 2
    is interrupted, you can resume without re-scraping the list pages.
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup, NavigableString, Tag

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_URL = "https://catalog.aucegypt.edu"
CATOID = 44
NAVOID = 2294

# List-page query parameters (requests will URL-encode the brackets)
LIST_BASE_PARAMS: dict = {
    "catoid": CATOID,
    "navoid": NAVOID,
    "filter[item_type]": 3,
    "filter[only_active]": 1,
    "filter[3]": 1,
}

DETAIL_URL_TEMPLATE = f"{BASE_URL}/preview_course_nopop.php?catoid={CATOID}&coid={{coid}}"

OUTPUT_FILE = Path("auc_courses_raw.json")
CHECKPOINT_FILE = Path("auc_courses_checkpoint.json")

# Polite delay values (seconds)
DELAY_LIST_PAGE: float = 2.0     # between list-page requests
DELAY_DETAIL_PAGE: float = 1.0   # between detail-page requests

# How often to flush an incremental save during Phase 2
INCREMENTAL_SAVE_EVERY: int = 50

# Retry settings
MAX_RETRIES: int = 3
RETRY_BACKOFF_BASE: float = 2.0  # exponential back-off: 2s, 4s, 8s …

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; AUC-AcademicPlanner-Scraper/1.0; "
        "Educational research - contact: academic-planner@example.com)"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)-8s]  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("scraper")

# ---------------------------------------------------------------------------
# Network helpers
# ---------------------------------------------------------------------------

def fetch(
    session: requests.Session,
    url: str,
    params: dict | None = None,
    retries: int = MAX_RETRIES,
) -> BeautifulSoup | None:
    """Fetch a URL and return a parsed BeautifulSoup tree.

    Retries on transient HTTP or network errors using exponential back-off.
    Returns None if all attempts fail so the caller can decide how to handle
    the gap gracefully.

    Args:
        session: Shared requests.Session (carries headers and cookies).
        url:     Absolute URL to fetch.
        params:  Optional query-string parameters (dict); requests will
                 URL-encode them.
        retries: Maximum number of attempts before giving up.

    Returns:
        A BeautifulSoup object parsed with "html.parser", or None on failure.
    """
    for attempt in range(1, retries + 1):
        try:
            response = session.get(url, params=params, timeout=20)
            response.raise_for_status()
            return BeautifulSoup(response.text, "html.parser")
        except requests.exceptions.HTTPError as exc:
            # 4xx errors won't improve on retry — bail immediately
            if exc.response is not None and exc.response.status_code < 500:
                log.error("HTTP %s for %s — skipping.", exc.response.status_code, url)
                return None
            log.warning("HTTP error attempt %d/%d for %s: %s", attempt, retries, url, exc)
        except requests.exceptions.RequestException as exc:
            log.warning("Network error attempt %d/%d for %s: %s", attempt, retries, url, exc)

        if attempt < retries:
            sleep_for = RETRY_BACKOFF_BASE ** attempt
            log.info("  Retrying in %.1f s …", sleep_for)
            time.sleep(sleep_for)

    log.error("All %d retries exhausted for %s", retries, url)
    return None

# ---------------------------------------------------------------------------
# Utility parsers
# ---------------------------------------------------------------------------

# Matches: "ACCT 2001  -  Financial Accounting (3 cr.)"
#          "CSCE 1101 – Intro to Computing (3 cr.)"
#          "MACT 4910L – Senior Lab (1-3 cr.)"
_COURSE_LINE_RE = re.compile(
    r"^([A-Z]{2,6}\s+\d{3,4}[A-Z]?)"   # group 1: course code  e.g. "CSCE 1101"
    r"\s*[-–]\s*"                         # separator dash
    r"(.+?)"                              # group 2: title (non-greedy)
    r"\s*\((.+?cr\.)\)\s*$",             # group 3: credits  e.g. "3 cr." or "1-3 cr."
    re.IGNORECASE,
)

_CREDITS_INT_RE   = re.compile(r"^(\d+)\s*cr\.", re.IGNORECASE)
_CREDITS_FLOAT_RE = re.compile(r"^(\d+\.\d+)\s*cr\.", re.IGNORECASE)
_CREDITS_RANGE_RE = re.compile(r"^(\d+)-(\d+)\s*cr\.", re.IGNORECASE)


def parse_credits(credits_raw: str) -> int | float | str | None:
    """Convert a raw credit string to a numeric value.

    Args:
        credits_raw: String like "3 cr.", "1.5 cr.", or "1-3 cr.".

    Returns:
        int for whole credits, float for fractional, str for ranges
        (e.g. "1-3"), or None if the input cannot be parsed.
    """
    if not credits_raw:
        return None
    s = credits_raw.strip()
    if m := _CREDITS_INT_RE.match(s):
        return int(m.group(1))
    if m := _CREDITS_FLOAT_RE.match(s):
        return float(m.group(1))
    if m := _CREDITS_RANGE_RE.match(s):
        return f"{m.group(1)}-{m.group(2)}"
    return s  # keep raw if nothing matched


def extract_coid(href: str) -> str | None:
    """Pull the numeric course ID out of an Acalog preview URL.

    Args:
        href: A relative or absolute Acalog URL string.

    Returns:
        The coid as a string, or None if not found.

    Example:
        >>> extract_coid("preview_course_nopop.php?catoid=44&coid=115100")
        '115100'
    """
    m = re.search(r"[?&]coid=(\d+)", href)
    return m.group(1) if m else None

# ---------------------------------------------------------------------------
# Phase 1 — Collect course stubs from list pages
# ---------------------------------------------------------------------------



def scrape_list_page(soup: BeautifulSoup) -> list[dict]:
    """Extract course stubs from a single list page.

    Each course entry on a list page looks like:
        <li>
          <a href="preview_course_nopop.php?catoid=44&coid=115100">
            ACCT 2001  -  Financial Accounting (3 cr.)
          </a>
        </li>

    Args:
        soup: Parsed HTML of a list page.

    Returns:
        A list of dicts, each with keys:
            coid, course_code, course_title, credits_raw, credits
    """
    stubs: list[dict] = []

    for a_tag in soup.find_all("a", href=re.compile(r"preview_course_nopop\.php")):
        href = a_tag.get("href", "")
        coid = extract_coid(href)
        if not coid:
            continue

        raw_text = " ".join(a_tag.get_text(separator=" ").split())  # normalise whitespace

        m = _COURSE_LINE_RE.match(raw_text)
        if m:
            credits_raw = m.group(3).strip()
            stubs.append({
                "coid":         coid,
                "course_code":  m.group(1).strip().upper(),
                "course_title": m.group(2).strip(),
                "credits_raw":  credits_raw,
                "credits":      parse_credits(credits_raw),
            })
        else:
            # Fallback: store the raw text so no course is silently dropped
            log.debug("Could not parse list entry: %r", raw_text)
            stubs.append({
                "coid":         coid,
                "course_code":  "",
                "course_title": raw_text,
                "credits_raw":  "",
                "credits":      None,
            })

    return stubs


def collect_course_stubs(session: requests.Session) -> list[dict]:
    """Phase 1: Iterate every list page and gather all course stubs.

    Loops through cpage=1, 2, 3, ... and stops as soon as a page yields
    zero course links, which reliably signals the end of the catalog
    regardless of how many pages exist.  Deduplicates by coid.

    Args:
        session: Active requests.Session with headers already set.

    Returns:
        A deduplicated list of course stub dicts ready for Phase 2.
    """
    all_stubs: list[dict] = []
    seen_coids: set[str] = set()
    page = 1

    while True:
        log.info("Fetching list page %d ...", page)
        soup = fetch(
            session,
            f"{BASE_URL}/content.php",
            params={**LIST_BASE_PARAMS, "filter[cpage]": page},
        )
        if soup is None:
            log.warning("Page %d fetch failed — stopping Phase 1 early.", page)
            break

        page_stubs = scrape_list_page(soup)

        if not page_stubs:
            log.info("Page %d returned 0 courses — end of catalog reached.", page)
            break

        new = 0
        for stub in page_stubs:
            if stub["coid"] not in seen_coids:
                seen_coids.add(stub["coid"])
                all_stubs.append(stub)
                new += 1

        log.info("Page %2d — %d new courses (running total: %d)", page, new, len(all_stubs))
        page += 1
        time.sleep(DELAY_LIST_PAGE)

    return all_stubs

# ---------------------------------------------------------------------------
# Phase 2 — Enrich each course with detail-page data
# ---------------------------------------------------------------------------

def _extract_section(soup: BeautifulSoup, label_pattern: str) -> str | None:
    """Extract the text content that follows a labelled <strong> section.

    Acalog detail pages mark each section with a <strong> tag (e.g.
    <strong>Prerequisites</strong>) followed by the content as inline
    sibling nodes — plain text, <a> links, or <br> separators.

    This function handles two common layouts:

    Layout A — inline siblings (most common):
        <strong>Prerequisites</strong><br>
        <a href="...">CSCE 2101</a> and <a href="...">CSCE 2102</a>

    Layout B — content in the next block element:
        <p><strong>Prerequisites</strong></p>
        <p>CSCE 2101 and CSCE 2102</p>

    Args:
        soup:          Parsed BeautifulSoup of the detail page.
        label_pattern: Regex pattern matched against the <strong> text,
                       e.g. r"prerequisite" (case-insensitive).

    Returns:
        Cleaned text string, or None if the section is absent or empty.
    """
    for strong in soup.find_all("strong"):
        label_text = strong.get_text(strip=True).lower().rstrip(":")
        if not re.search(label_pattern, label_text, re.IGNORECASE):
            continue

        # ── Layout A: collect inline siblings ────────────────────────────
        parts: list[str] = []
        for node in strong.next_siblings:
            if isinstance(node, Tag):
                if node.name == "strong":
                    break   # next section starts
                if node.name in ("br",):
                    continue
                if node.name in ("p", "div", "hr", "table", "ul", "ol"):
                    break   # block boundary — switch to Layout B
                # Inline element (a, span, em, b, etc.)
                t = node.get_text(separator=" ", strip=True)
                if t:
                    parts.append(t)
            elif isinstance(node, NavigableString):
                t = str(node).strip()
                if t and t not in (":", ";", ","):
                    parts.append(t)

        result = re.sub(r"\s{2,}", " ", " ".join(parts)).strip(" \n\t\r:;,")

        # ── Layout B: look at parent's next sibling block ────────────────
        if not result:
            parent = strong.parent
            if isinstance(parent, Tag) and parent.name in ("p", "div", "td", "li"):
                next_block = parent.find_next_sibling(["p", "div", "td"])
                if next_block and not next_block.find("strong"):
                    result = next_block.get_text(separator=" ", strip=True)
                    result = re.sub(r"\s{2,}", " ", result).strip()

        return result if result else None

    return None


def parse_detail_page(soup: BeautifulSoup) -> dict:
    """Parse a single course detail (nopop) page.

    Extracts description, prerequisites, and corequisites using the
    <strong>-label pattern common to all Acalog nopop pages.

    Args:
        soup: Parsed BeautifulSoup of the detail page.

    Returns:
        Dict with keys: description, prerequisites, corequisites.
        Values are cleaned strings or None when the field is absent.
    """
    return {
        "description":  _extract_section(soup, r"description"),
        "prerequisites": _extract_section(soup, r"prerequisite"),
        "corequisites":  _extract_section(soup, r"co[\s-]?requisite"),
    }


def enrich_courses(
    session: requests.Session,
    stubs: list[dict],
) -> list[dict]:
    """Phase 2: Fetch each course's detail page and merge the data.

    Saves an incremental JSON file every INCREMENTAL_SAVE_EVERY courses so
    that partial progress is not lost if the run is interrupted.

    Args:
        session: Active requests.Session.
        stubs:   List of course stubs from Phase 1.

    Returns:
        A list of fully enriched course dicts.
    """
    enriched: list[dict] = []
    total = len(stubs)

    for idx, stub in enumerate(stubs, start=1):
        coid = stub["coid"]
        detail_url = DETAIL_URL_TEMPLATE.format(coid=coid)
        label = stub.get("course_code") or f"coid={coid}"

        log.info("[%d/%d] %s", idx, total, label)

        soup = fetch(session, detail_url)
        if soup is None:
            log.warning("  Detail page unavailable — storing partial record.")
            enriched.append({
                **stub,
                "description":   None,
                "prerequisites":  None,
                "corequisites":   None,
                "detail_url":     detail_url,
                "scrape_error":   True,
            })
        else:
            details = parse_detail_page(soup)
            enriched.append({
                **stub,
                **details,
                "detail_url":   detail_url,
                "scrape_error": False,
            })
            # Debug preview of found prerequisites
            if details["prerequisites"]:
                log.debug("  Prerequisites: %s", details["prerequisites"][:80])

        # Polite delay between detail requests
        time.sleep(DELAY_DETAIL_PAGE)

        # Incremental save to avoid losing progress on long runs
        if idx % INCREMENTAL_SAVE_EVERY == 0:
            _save_json(enriched, OUTPUT_FILE)
            log.info("  [Checkpoint] Saved %d courses to %s", len(enriched), OUTPUT_FILE)

    return enriched

# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def _save_json(data: list[dict], path: Path) -> None:
    """Serialise data to a UTF-8 JSON file with 2-space indentation.

    Args:
        data: List of course dicts to serialise.
        path: Destination file path (will be created or overwritten).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)


def _load_json(path: Path) -> list[dict] | None:
    """Load a JSON list from disk, returning None if the file is absent.

    Args:
        path: Path to a JSON file.

    Returns:
        Parsed list, or None if the file does not exist or is malformed.
    """
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except (json.JSONDecodeError, OSError) as exc:
        log.warning("Could not read %s: %s", path, exc)
        return None

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Orchestrate the two-phase scraping run.

    Phase 1 is skipped automatically if a valid checkpoint file already
    exists, allowing the script to resume Phase 2 after an interruption.
    """
    log.info("=" * 60)
    log.info("  AUC Course Catalog Scraper — Ultimate_Advisor")
    log.info("=" * 60)

    session = requests.Session()
    session.headers.update(HEADERS)

    # ── Phase 1 ──────────────────────────────────────────────────────────
    stubs = _load_json(CHECKPOINT_FILE)
    if stubs:
        log.info(
            "Checkpoint found (%d courses). Skipping Phase 1. "
            "Delete '%s' to re-scrape the list pages.",
            len(stubs),
            CHECKPOINT_FILE,
        )
    else:
        log.info("Phase 1 — Collecting course stubs from list pages …")
        stubs = collect_course_stubs(session)
        log.info("Phase 1 complete. Discovered %d unique courses.", len(stubs))
        _save_json(stubs, CHECKPOINT_FILE)
        log.info("Checkpoint saved → %s", CHECKPOINT_FILE)

    # ── Phase 2 ──────────────────────────────────────────────────────────
    log.info("Phase 2 — Fetching detail pages (%d courses) …", len(stubs))
    enriched = enrich_courses(session, stubs)

    errors = sum(1 for c in enriched if c.get("scrape_error"))
    log.info(
        "Phase 2 complete. %d courses enriched, %d fetch errors.",
        len(enriched), errors,
    )

    # ── Final save ───────────────────────────────────────────────────────
    _save_json(enriched, OUTPUT_FILE)
    log.info("=" * 60)
    log.info("  Output saved → %s  (%d courses)", OUTPUT_FILE, len(enriched))
    log.info("=" * 60)


if __name__ == "__main__":
    main()
