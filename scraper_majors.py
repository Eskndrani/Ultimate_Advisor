"""
scraper_majors.py -- Ultimate_Advisor
=======================================
Two-phase web scraper for AUC degree programs (Acalog catalog system).

Phase 1 -- List Collection
    Fetches the undergraduate and graduate program list pages and extracts
    every link that points to an individual program detail page.
    List pages are single-page (no pagination needed).

    Source URLs:
        Undergraduate: https://catalog.aucegypt.edu/content.php?catoid=44&navoid=2285
        Graduate:      https://catalog.aucegypt.edu/content.php?catoid=44&navoid=2286

Phase 2 -- Detail Extraction
    Visits each program's detail page and extracts:
        - program_id       the poid from the URL
        - program_name     text from the page <h1> tag
        - program_level    "undergraduate" or "graduate"
        - description      introductory paragraph(s) before any course listings
        - required_courses flat deduplicated list of all course codes on the page
        - requirement_sections  courses grouped by their nearest preceding section
                                header (h2 / h3 / h4)

Output
    auc_majors_raw.json  -- one JSON object per program, saved incrementally.

Usage
    python scraper_majors.py

    Delete auc_majors_raw.json before re-running to scrape from scratch.

Politeness
    DELAY_BETWEEN_REQUESTS (default 1.0 s) is inserted between every HTTP
    request to avoid overwhelming the catalog server.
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

# Program list pages -- add or remove entries here to change scope.
PROGRAM_LIST_SOURCES: list[dict] = [
    {
        "url": f"{BASE_URL}/content.php?catoid=44&navoid=2285",
        "level": "undergraduate",
    },
    {
        "url": f"{BASE_URL}/content.php?catoid=44&navoid=2286",
        "level": "graduate",
    },
]

OUTPUT_FILE = Path("auc_majors_raw.json")

# Polite delay between every HTTP request (seconds)
DELAY_BETWEEN_REQUESTS: float = 1.0

# Retry settings
MAX_RETRIES: int = 3
RETRY_BACKOFF_BASE: float = 2.0  # waits 2 s, 4 s, 8 s on successive failures

# Regex that matches a valid AUC course code, e.g. "CSCE 2101" or "MACT 4910L"
COURSE_CODE_RE = re.compile(r"\b([A-Z]{2,6}\s+\d{3,4}[A-Z]?)\b")

# HTTP headers -- ASCII only (no em-dashes or special characters)
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; AUC-AcademicPlanner-MajorScraper/1.0; "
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
log = logging.getLogger("scraper_majors")

# ---------------------------------------------------------------------------
# Network helper
# ---------------------------------------------------------------------------

def fetch(
    session: requests.Session,
    url: str,
    retries: int = MAX_RETRIES,
) -> BeautifulSoup | None:
    """Fetch a URL and return a parsed BeautifulSoup tree.

    Uses exponential back-off on transient (5xx / network) errors and
    short-circuits immediately on permanent client errors (4xx) since
    retrying will not help.

    Args:
        session: Shared requests.Session carrying common headers.
        url:     Absolute URL to retrieve.
        retries: Maximum number of attempts before giving up.

    Returns:
        Parsed BeautifulSoup, or None if all attempts fail.
    """
    for attempt in range(1, retries + 1):
        try:
            response = session.get(url, timeout=20)
            response.raise_for_status()
            return BeautifulSoup(response.text, "html.parser")
        except requests.exceptions.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else 0
            if status < 500:
                log.error("HTTP %s for %s -- skipping.", status, url)
                return None
            log.warning("HTTP %s on attempt %d/%d for %s", status, attempt, retries, url)
        except requests.exceptions.RequestException as exc:
            log.warning("Network error attempt %d/%d for %s: %s", attempt, retries, url, exc)

        if attempt < retries:
            wait = RETRY_BACKOFF_BASE ** attempt
            log.info("  Retrying in %.0f s ...", wait)
            time.sleep(wait)

    log.error("All %d retries exhausted for %s", retries, url)
    return None


# ---------------------------------------------------------------------------
# Phase 1 -- Collect program links from list pages
# ---------------------------------------------------------------------------

def extract_poid(href: str) -> str | None:
    """Pull the numeric program ID (poid) from an Acalog preview URL.

    Args:
        href: Any URL string, relative or absolute.

    Returns:
        The poid as a string, or None if the parameter is absent.

    Example:
        >>> extract_poid("preview_program.php?catoid=44&poid=8141&returnto=2285")
        '8141'
    """
    m = re.search(r"[?&]poid=(\d+)", href)
    return m.group(1) if m else None


def collect_program_links(
    session: requests.Session,
    source: dict,
) -> list[dict]:
    """Fetch a program list page and return one stub dict per program.

    Acalog renders program lists as plain anchor tags:
        <a href="preview_program.php?catoid=44&poid=XXXX&returnto=YYYY">
            Program Name (Degree)
        </a>

    Args:
        session: Active requests.Session.
        source:  Dict with keys 'url' (list page URL) and 'level'
                 ("undergraduate" or "graduate").

    Returns:
        A list of dicts, each containing:
            poid, program_name, program_level, program_url
        Returns an empty list if the page cannot be fetched.
    """
    list_url = source["url"]
    level = source["level"]
    log.info("Fetching %s program list: %s", level, list_url)

    soup = fetch(session, list_url)
    if soup is None:
        log.error("Could not fetch program list for %s -- skipping.", level)
        return []

    stubs: list[dict] = []
    seen_poids: set[str] = set()

    for a_tag in soup.find_all("a", href=re.compile(r"preview_program\.php")):
        href = a_tag.get("href", "")
        poid = extract_poid(href)
        if not poid or poid in seen_poids:
            continue
        seen_poids.add(poid)

        program_name = " ".join(a_tag.get_text(separator=" ").split())
        full_url = href if href.startswith("http") else f"{BASE_URL}/{href.lstrip('/')}"

        stubs.append({
            "poid":          poid,
            "program_name":  program_name,
            "program_level": level,
            "program_url":   full_url,
        })

    log.info("  Found %d programs in %s list.", len(stubs), level)
    return stubs


# ---------------------------------------------------------------------------
# Phase 2 -- Parse program detail pages
# ---------------------------------------------------------------------------

def _extract_description(soup: BeautifulSoup) -> str:
    """Extract the program's introductory description text.

    Collects the text of every <p> tag that appears before the first
    paragraph that contains a course link.  This reliably captures the
    narrative description while excluding any prose that is embedded
    inside the course requirements tables or lists.

    Args:
        soup: Parsed BeautifulSoup of a program detail page.

    Returns:
        A single cleaned string (paragraphs joined by a space),
        or an empty string if no descriptive paragraphs are found.
    """
    parts: list[str] = []

    for p_tag in soup.find_all("p"):
        # If this paragraph contains a course link, we've entered the
        # requirements section -- stop collecting description text.
        if p_tag.find("a", href=re.compile(r"preview_course_nopop\.php")):
            break

        text = re.sub(r"\s+", " ", p_tag.get_text(separator=" ")).strip()
        # Skip very short fragments (navigation labels, lone punctuation, etc.)
        if len(text) > 40:
            parts.append(text)

    return " ".join(parts)


def _extract_requirements(soup: BeautifulSoup) -> dict[str, list[str]]:
    """Extract course codes grouped by their nearest requirement section header.

    Performs a single document-order pass over all h2, h3, h4, and anchor
    tags.  Each time a heading is encountered the current section name is
    updated; each time a course link anchor is encountered the parsed code
    is filed under the current section.

    Acalog programs use h2/h3/h4 inconsistently across departments, so all
    three heading levels are tracked.

    Args:
        soup: Parsed BeautifulSoup of a program detail page.

    Returns:
        An ordered dict mapping section header text to a deduplicated list
        of course codes in the order they first appear.  The fallback
        section "General" is used for any courses that appear before the
        first heading.
    """
    sections: dict[str, list[str]] = {}
    current_section: str = "General"

    for tag in soup.find_all(["h2", "h3", "h4", "a"]):
        if tag.name in ("h2", "h3", "h4"):
            header_text = re.sub(r"\s+", " ", tag.get_text(separator=" ")).strip()
            if header_text:
                current_section = header_text

        elif tag.name == "a":
            href = tag.get("href", "")
            if "preview_course_nopop.php" not in href:
                continue

            link_text = tag.get_text(separator=" ", strip=True)
            m = COURSE_CODE_RE.search(link_text)
            if not m:
                continue

            code = m.group(1)
            if current_section not in sections:
                sections[current_section] = []
            if code not in sections[current_section]:
                sections[current_section].append(code)

    return sections


def parse_program_page(
    soup: BeautifulSoup,
    stub: dict,
) -> dict:
    """Parse a single program detail page into a structured record.

    Combines data from the stub (poid, program_name, level, url already
    collected in Phase 1) with content extracted from the detail page.

    Args:
        soup: Parsed BeautifulSoup of the program detail page.
        stub: Phase 1 stub dict for this program.

    Returns:
        A fully populated program dict ready to be written to JSON.
        On parse errors the record is still returned with whatever fields
        could be extracted, and scrape_error is set to True.
    """
    try:
        # Program name: prefer the <h1> on the detail page (authoritative),
        # fall back to the name captured from the list page link text.
        h1 = soup.find("h1")
        program_name = (
            re.sub(r"\s+", " ", h1.get_text(separator=" ")).strip()
            if h1
            else stub["program_name"]
        )

        description = _extract_description(soup)
        requirement_sections = _extract_requirements(soup)

        # Flat deduplicated list preserving document order across all sections
        seen: set[str] = set()
        all_courses: list[str] = []
        for codes in requirement_sections.values():
            for code in codes:
                if code not in seen:
                    seen.add(code)
                    all_courses.append(code)

        return {
            "program_id":           stub["poid"],
            "program_name":         program_name,
            "program_level":        stub["program_level"],
            "program_url":          stub["program_url"],
            "description":          description,
            "required_courses":     all_courses,
            "requirement_sections": requirement_sections,
            "scrape_error":         False,
        }

    except Exception as exc:  # noqa: BLE001
        log.error("Parse error for poid=%s: %s", stub["poid"], exc)
        return {
            "program_id":           stub["poid"],
            "program_name":         stub["program_name"],
            "program_level":        stub["program_level"],
            "program_url":          stub["program_url"],
            "description":          "",
            "required_courses":     [],
            "requirement_sections": {},
            "scrape_error":         True,
        }


def scrape_all_programs(
    session: requests.Session,
    stubs: list[dict],
) -> list[dict]:
    """Phase 2: Fetch every program detail page and parse its content.

    Saves results incrementally to OUTPUT_FILE every 10 programs so that
    a partial run is not lost if the script is interrupted.

    Args:
        session: Active requests.Session.
        stubs:   All program stubs collected in Phase 1.

    Returns:
        List of fully enriched program dicts.
    """
    results: list[dict] = []
    total = len(stubs)

    for idx, stub in enumerate(stubs, start=1):
        poid = stub["poid"]
        name = stub["program_name"]
        log.info("[%d/%d] %s (poid=%s)", idx, total, name, poid)

        soup = fetch(session, stub["program_url"])
        if soup is None:
            log.warning("  Could not fetch detail page -- storing partial record.")
            results.append({
                "program_id":           poid,
                "program_name":         name,
                "program_level":        stub["program_level"],
                "program_url":          stub["program_url"],
                "description":          "",
                "required_courses":     [],
                "requirement_sections": {},
                "scrape_error":         True,
            })
        else:
            record = parse_program_page(soup, stub)
            results.append(record)
            n_courses = len(record["required_courses"])
            log.info("  -> %d course(s) found across %d section(s).",
                     n_courses, len(record["requirement_sections"]))

        time.sleep(DELAY_BETWEEN_REQUESTS)

        # Incremental save every 10 programs
        if idx % 10 == 0:
            _save_json(results, OUTPUT_FILE)
            log.info("  [Checkpoint] %d programs saved to %s", len(results), OUTPUT_FILE)

    return results


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def _save_json(data: list[dict], path: Path) -> None:
    """Write data to a UTF-8 JSON file with 2-space indentation.

    Args:
        data: List of program dicts to serialise.
        path: Destination file (created or overwritten).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the full two-phase scrape and write auc_majors_raw.json."""
    log.info("=" * 60)
    log.info("  AUC Degree Programs Scraper -- Ultimate_Advisor")
    log.info("=" * 60)

    session = requests.Session()
    session.headers.update(HEADERS)

    # ── Phase 1: collect all program stubs ──────────────────────────────
    log.info("Phase 1 -- Collecting program links from list pages ...")
    all_stubs: list[dict] = []
    for source in PROGRAM_LIST_SOURCES:
        stubs = collect_program_links(session, source)
        all_stubs.extend(stubs)
        time.sleep(DELAY_BETWEEN_REQUESTS)

    log.info("Phase 1 complete. %d programs discovered total.", len(all_stubs))

    if not all_stubs:
        log.error("No programs found. Check that the list URLs are reachable.")
        return

    # ── Phase 2: scrape detail pages ────────────────────────────────────
    log.info("Phase 2 -- Scraping program detail pages ...")
    results = scrape_all_programs(session, all_stubs)

    errors = sum(1 for r in results if r.get("scrape_error"))
    log.info(
        "Phase 2 complete. %d programs scraped, %d error(s).",
        len(results), errors,
    )

    # ── Final save ──────────────────────────────────────────────────────
    _save_json(results, OUTPUT_FILE)
    log.info("=" * 60)
    log.info("  Output saved -> %s  (%d programs)", OUTPUT_FILE, len(results))
    log.info("=" * 60)


if __name__ == "__main__":
    main()
