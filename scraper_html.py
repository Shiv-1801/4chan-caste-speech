"""
HTML scraper for 4plebs archive — requests + BeautifulSoup version.

Functionally equivalent to the Selenium scraper in 4chan_caste_speech.py but
does not require Chrome. The Selenium version is preferred when Cloudflare
JS challenges are active; this version is faster and lighter otherwise.

Pipeline:
  1. Search 4plebs month-by-month for threads containing the query term.
  2. Collect all matching thread URLs across every results page.
  3. Visit each thread URL and extract the OP (first article).
  4. Write one row per thread to a CSV file.

Output columns:
  id, text, backlinks, title, author, time, img_title, img_src, url, scrape_time

IMPORTANT: 4plebs blocks datacenter/cloud IPs.
Run this script from a residential IP or route through a residential proxy.
"""

import re
import csv
import time
import logging
from datetime import datetime
from random import uniform
from typing import Dict, List, Optional

import requests
from bs4 import BeautifulSoup
from dateutil.relativedelta import relativedelta

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler("scraper_html.log"), logging.StreamHandler()],
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://archive.4plebs.org/",
}
THREAD_URL_RE = re.compile(r"^https://archive\.4plebs\.org/pol/thread/\d+/?$")
MAX_RETRIES = 4
BASE_DELAY = 2.0


def _get(url: str, session: requests.Session) -> Optional[requests.Response]:
    """GET with exponential-backoff retry."""
    for attempt in range(MAX_RETRIES):
        try:
            resp = session.get(url, headers=HEADERS, timeout=20)
            if resp.status_code == 200:
                return resp
            logging.warning("HTTP %s for %s", resp.status_code, url)
        except requests.RequestException as exc:
            logging.warning("Request error (attempt %d): %s", attempt + 1, exc)
        wait = BASE_DELAY * (2 ** attempt)
        time.sleep(wait)
    logging.error("Gave up on %s after %d attempts", url, MAX_RETRIES)
    return None


def _thread_links(soup: BeautifulSoup) -> List[str]:
    """Return deduplicated thread URLs from one search-results page."""
    links = []
    aside = soup.find("aside", {"class": "posts"})
    if not aside:
        return links
    for article in aside.find_all("article"):
        post_data = article.find("div", {"class": "post_data"})
        if not post_data:
            continue
        for a in post_data.find_all("a", href=True):
            href = a["href"].split("#")[0].rstrip("/") + "/"
            if THREAD_URL_RE.match(href) and href not in links:
                links.append(href)
    return list(set(links))


def _has_next_page(soup: BeautifulSoup) -> bool:
    paginate = soup.find("div", {"class": "paginate"})
    if not paginate:
        return False
    lis = paginate.find("ul").find_all("li")
    last = lis[-1].find("a") if lis else None
    return bool(last and last.get("href") != "#")


def _extract_op(soup: BeautifulSoup, thread_url: str) -> Optional[Dict]:
    """Parse the OP (first article) from a thread page."""
    aside = soup.find("aside", {"class": "posts"})
    if not aside:
        return None
    article = aside.find("article")
    if not article:
        return None

    post_id = article.get("id", "").strip()
    post_meta = article.find("div", {"class": "post_data"})
    if not post_meta:
        return None

    text_div = article.find("div", {"class": "text"})
    text = text_div.get_text(separator=" ").strip() if text_div else None

    backlinks = []
    bl_div = article.find("div", {"class": "backlink_list"})
    if bl_div:
        backlinks = [
            a["href"].split("#")[0]
            for a in bl_div.find_all("a", href=True)
            if a["href"] != "#"
        ]

    title_el = post_meta.find("h2", {"class": "post_title"})
    title = title_el.get_text(strip=True) if title_el else None

    author_el = post_meta.find("span", {"class": "post_author"})
    author = author_el.get_text(strip=True) if author_el else None

    time_el = post_meta.find("time")
    post_time = time_el.get("datetime") if time_el else None

    img = article.find("img")
    img_src = img.get("src") if img else None
    img_title = img.get("title") if img else None

    return {
        "id": post_id,
        "text": text,
        "backlinks": "|".join(backlinks),
        "title": title,
        "author": author,
        "time": post_time,
        "img_title": img_title,
        "img_src": img_src,
        "url": thread_url,
        "scrape_time": datetime.now().isoformat(),
    }


def scrape_month(
    term: str, year: int, month: int, session: requests.Session
) -> List[str]:
    """Collect all thread URLs for one month's search results."""
    end = (datetime(year, month, 1) + relativedelta(months=1) - relativedelta(days=1)).date()
    base = (
        f"https://archive.4plebs.org/pol/search/text/{term}/"
        f"start/{year}-{month:02d}-01/end/{end}/"
    )
    all_links: List[str] = []
    page = 1
    while True:
        url = base if page == 1 else f"{base}page/{page}/"
        logging.info("Search page %d: %s", page, url)
        resp = _get(url, session)
        if resp is None:
            break
        soup = BeautifulSoup(resp.text, "html.parser")
        alert = soup.find("div", {"class": "alert"})
        if alert and "No results" in alert.text:
            logging.info("No results on page %d", page)
            break
        links = _thread_links(soup)
        all_links.extend(links)
        all_links = list(set(all_links))
        logging.info("  page %d → %d new links (total %d)", page, len(links), len(all_links))
        if not _has_next_page(soup):
            break
        page += 1
        time.sleep(uniform(1.5, 4.0))
    return all_links


def run(term: str = "caste", start_year: int = 2013, end_year: int = 2024):
    session = requests.Session()
    rows = []

    for year in range(start_year, end_year + 1):
        for month in range(1, 13):
            if year == end_year and month > datetime.now().month:
                break
            logging.info("=== %d-%02d ===", year, month)
            links = scrape_month(term, year, month, session)

            for i, link in enumerate(links, 1):
                logging.info("Thread %d/%d: %s", i, len(links), link)
                resp = _get(link, session)
                if resp is None:
                    continue
                soup = BeautifulSoup(resp.text, "html.parser")
                row = _extract_op(soup, link)
                if row:
                    rows.append(row)
                time.sleep(uniform(1.5, 4.5))

    if rows:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"{term}_html_{ts}.csv"
        fieldnames = ["id", "text", "backlinks", "title", "author", "time",
                      "img_title", "img_src", "url", "scrape_time"]
        with open(fname, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
        logging.info("Saved %d rows → %s", len(rows), fname)
    else:
        logging.warning("No data collected.")

    return rows


if __name__ == "__main__":
    run(term="caste", start_year=2013, end_year=2024)
