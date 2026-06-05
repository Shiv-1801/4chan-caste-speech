"""
API-based scraper for 4plebs archive using the FoolFuuka JSON API.

Endpoint:
  https://archive.4plebs.org/_/api/chan/search/
    ?boards=pol&text=<term>&start=YYYY-MM-DD&end=YYYY-MM-DD&page=N

Unlike the HTML scraper, the API:
  - Returns ALL posts (OPs + replies) that contain the search term, not just OPs.
  - Returns raw HTML in the `comment` field (needs cleaning before NLP).
  - Includes richer metadata: poster_country, media_hash, poster_hash,
    deleted/spoiler/capcode flags, unix timestamps.
  - Does NOT return a backlinks list (reply relationships must be inferred
    from quote markers in comment HTML).

Output columns:
  num, subnum, thread_num, op, timestamp, name, title, comment, comment_text,
  poster_country, poster_hash, media_filename, media_hash, media_w, media_h,
  deleted, spoiler, capcode, scrape_time

IMPORTANT: 4plebs API blocks datacenter/cloud IPs (returns 403 "Host not in
allowlist"). Run from a residential IP or register your server IP with 4plebs.
API registration: https://archive.4plebs.org/contact
"""

import re
import csv
import time
import logging
from datetime import datetime
from random import uniform
from typing import Dict, List, Optional

import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler("scraper_api.log"), logging.StreamHandler()],
)

API_BASE = "https://archive.4plebs.org/_/api/chan/search/"
HEADERS = {
    "User-Agent": "4chan-caste-speech-research/1.0 (academic; contact: see repo)",
    "Accept": "application/json",
}
MAX_RETRIES = 4
BASE_DELAY = 2.0
HTML_TAG_RE = re.compile(r"<[^>]+>")
QUOTE_RE = re.compile(r">>(\d+)")


def _get_json(params: dict, session: requests.Session) -> Optional[dict]:
    """GET the API with retry logic."""
    for attempt in range(MAX_RETRIES):
        try:
            resp = session.get(API_BASE, params=params, headers=HEADERS, timeout=20)
            if resp.status_code == 200:
                return resp.json()
            logging.warning("HTTP %s (attempt %d): %s", resp.status_code, attempt + 1, resp.text[:200])
        except (requests.RequestException, ValueError) as exc:
            logging.warning("Error (attempt %d): %s", attempt + 1, exc)
        time.sleep(BASE_DELAY * (2 ** attempt))
    return None


def _clean_comment(html: str) -> str:
    """Strip HTML tags and decode basic entities from a comment."""
    text = HTML_TAG_RE.sub(" ", html or "")
    text = text.replace("&gt;", ">").replace("&lt;", "<")
    text = text.replace("&amp;", "&").replace("&#039;", "'").replace("&quot;", '"')
    return re.sub(r"\s+", " ", text).strip()


def _parse_posts(api_response: dict) -> List[Dict]:
    """Flatten posts from one API response page into a list of row dicts."""
    rows = []
    block = api_response.get("0", {})
    posts = block.get("posts", {})

    for _key, post in posts.items():
        media = post.get("media") or {}
        comment_html = post.get("comment") or ""
        rows.append({
            "num": post.get("num"),
            "subnum": post.get("subnum"),
            "thread_num": post.get("thread_num"),
            "op": post.get("op"),
            "timestamp": post.get("timestamp"),
            "name": post.get("name"),
            "title": post.get("title"),
            "comment": comment_html,
            "comment_text": _clean_comment(comment_html),
            "poster_country": post.get("poster_country"),
            "poster_hash": post.get("poster_hash"),
            "media_filename": post.get("media_filename"),
            "media_hash": media.get("media_hash"),
            "media_w": post.get("media_w"),
            "media_h": post.get("media_h"),
            "deleted": post.get("deleted"),
            "spoiler": post.get("spoiler"),
            "capcode": post.get("capcode"),
            "scrape_time": datetime.now().isoformat(),
        })
    return rows


def scrape_month(
    term: str, year: int, month: int, session: requests.Session
) -> List[Dict]:
    """Retrieve all matching posts for one month via the API."""
    from datetime import date
    from dateutil.relativedelta import relativedelta

    start = date(year, month, 1)
    end = (datetime(year, month, 1) + relativedelta(months=1) - relativedelta(days=1)).date()

    all_rows: List[Dict] = []
    page = 1

    while True:
        params = {
            "boards": "pol",
            "text": term,
            "start": str(start),
            "end": str(end),
            "page": page,
        }
        logging.info("API page %d (%d-%02d)", page, year, month)
        data = _get_json(params, session)
        if data is None:
            break

        # 4plebs returns {"error": "..."} when no results or end of pages
        if "error" in data or "0" not in data:
            logging.info("No more results at page %d", page)
            break

        rows = _parse_posts(data)
        if not rows:
            break

        all_rows.extend(rows)
        logging.info("  page %d → %d posts (running total %d)", page, len(rows), len(all_rows))
        page += 1
        time.sleep(uniform(1.0, 3.0))

    return all_rows


def run(term: str = "caste", start_year: int = 2013, end_year: int = 2024):
    session = requests.Session()
    all_rows = []

    for year in range(start_year, end_year + 1):
        for month in range(1, 13):
            if year == end_year and month > datetime.now().month:
                break
            logging.info("=== %d-%02d ===", year, month)
            rows = scrape_month(term, year, month, session)
            all_rows.extend(rows)

    if all_rows:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"{term}_api_{ts}.csv"
        fieldnames = [
            "num", "subnum", "thread_num", "op", "timestamp",
            "name", "title", "comment", "comment_text",
            "poster_country", "poster_hash",
            "media_filename", "media_hash", "media_w", "media_h",
            "deleted", "spoiler", "capcode", "scrape_time",
        ]
        with open(fname, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(all_rows)
        logging.info("Saved %d rows → %s", len(all_rows), fname)
    else:
        logging.warning("No data collected.")

    return all_rows


if __name__ == "__main__":
    run(term="caste", start_year=2013, end_year=2024)
