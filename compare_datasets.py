"""
Compare HTML-scraper vs API-scraper datasets for data quality.

Usage:
    python compare_datasets.py \
        --html data/html_jan2021.csv \
        --api  data/api_jan2021.csv  \
        --out  data/comparison_report.txt
"""

import re
import csv
import argparse
import os
from collections import Counter
from datetime import datetime, timezone

import pandas as pd

HTML_TAG_RE = re.compile(r"<[^>]+>")
QUOTE_LINK_RE = re.compile(r">>\d+")


# ── helpers ────────────────────────────────────────────────────────────────────

def html_artifact_rate(series: pd.Series) -> float:
    """Fraction of non-null values that still contain raw HTML tags."""
    valid = series.dropna()
    if valid.empty:
        return 0.0
    has_tag = valid.apply(lambda x: bool(HTML_TAG_RE.search(str(x))))
    return has_tag.mean()


def avg_text_len(series: pd.Series) -> float:
    return series.dropna().apply(len).mean()


def null_rate(series: pd.Series) -> float:
    return series.isnull().mean()


def quote_link_rate(series: pd.Series) -> float:
    """Fraction of texts that contain >>NNNNN quote markers."""
    valid = series.dropna()
    if valid.empty:
        return 0.0
    return valid.apply(lambda x: bool(QUOTE_LINK_RE.search(str(x)))).mean()


def iso_to_unix(ts_str: str) -> float:
    """Parse ISO8601 to unix timestamp, return NaN on failure."""
    try:
        dt = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
        return dt.timestamp()
    except Exception:
        return float("nan")


def text_overlap_sample(html_df: pd.DataFrame, api_df: pd.DataFrame, n: int = 3) -> list:
    """
    For threads that appear in both datasets, show the same OP text side-by-side.
    Returns list of (thread_id, html_text, api_text) tuples.
    """
    # HTML ids look like "p298312445"; API thread_num is an int
    html_ids = set(
        int(str(row["id"]).lstrip("p"))
        for _, row in html_df.iterrows()
        if str(row["id"]).startswith("p")
    )
    api_ops = api_df[api_df["op"] == 1].copy()
    api_ops["thread_num"] = pd.to_numeric(api_ops["thread_num"], errors="coerce")
    shared = html_ids & set(api_ops["thread_num"].dropna().astype(int))

    samples = []
    for tid in list(shared)[:n]:
        html_row = html_df[html_df["id"] == f"p{tid}"]
        api_row = api_ops[api_ops["thread_num"] == tid]
        if html_row.empty or api_row.empty:
            continue
        samples.append((
            tid,
            str(html_row.iloc[0]["text"]),
            str(api_row.iloc[0]["comment_text"]),
            str(api_row.iloc[0]["comment"]),
        ))
    return samples


# ── main analysis ─────────────────────────────────────────────────────────────

def compare(html_path: str, api_path: str, out_path: str):
    html_df = pd.read_csv(html_path, dtype=str)
    api_df = pd.read_csv(api_path, dtype=str)

    # Normalise op column to int for API
    api_df["op"] = pd.to_numeric(api_df["op"], errors="coerce").fillna(0).astype(int)

    lines = []
    def p(*args):
        line = " ".join(str(a) for a in args)
        print(line)
        lines.append(line)

    p("=" * 70)
    p("DATA QUALITY COMPARISON: HTML SCRAPER vs API SCRAPER")
    p("Period: January 2021  |  Search term: 'caste'  |  Board: /pol/")
    p("=" * 70)

    # ── 1. Row counts ──────────────────────────────────────────────────────────
    p()
    p("1. ROW COUNTS")
    p("-" * 40)
    p(f"  HTML scraper rows (threads / OPs only) : {len(html_df)}")
    p(f"  API scraper rows  (all matching posts) : {len(api_df)}")
    api_ops = (api_df["op"] == 1).sum()
    api_replies = (api_df["op"] == 0).sum()
    p(f"    ↳ OPs    : {api_ops}")
    p(f"    ↳ Replies: {api_replies}")
    p(f"  Coverage ratio (API/HTML)              : {len(api_df)/len(html_df):.1f}×")
    p()
    p("  NOTE: The HTML scraper fetches the OP of each matching thread.")
    p("        The API returns every post that contains the search term,")
    p("        including replies — giving ~{:.0f}x more posts per thread on average.".format(
        api_replies / max(api_ops, 1) + 1))

    # ── 2. Field inventory ─────────────────────────────────────────────────────
    p()
    p("2. FIELD INVENTORY")
    p("-" * 40)
    html_cols = set(html_df.columns)
    api_cols = set(api_df.columns)
    html_only = sorted(html_cols - api_cols)
    api_only = sorted(api_cols - html_cols)
    shared_cols = sorted(html_cols & api_cols)
    p(f"  HTML-only fields ({len(html_only)})  : {html_only}")
    p(f"  API-only  fields ({len(api_only)})  : {api_only}")
    p(f"  Shared    fields ({len(shared_cols)}): {shared_cols}")

    # ── 3. Null/missing rates ─────────────────────────────────────────────────
    p()
    p("3. NULL / MISSING RATES")
    p("-" * 40)
    p(f"  {'Field':<25} {'HTML null%':>12}  {'API null%':>10}")
    p(f"  {'-'*25} {'-'*12}  {'-'*10}")

    for col in sorted(html_cols | api_cols):
        html_n = f"{null_rate(html_df[col])*100:.0f}%" if col in html_cols else "N/A"
        api_n  = f"{null_rate(api_df[col])*100:.0f}%"  if col in api_cols  else "N/A"
        p(f"  {col:<25} {html_n:>12}  {api_n:>10}")

    # ── 4. Text quality ────────────────────────────────────────────────────────
    p()
    p("4. TEXT FIELD QUALITY")
    p("-" * 40)

    html_text_col = "text"
    api_raw_col   = "comment"
    api_clean_col = "comment_text"

    p(f"  HTML 'text'  — avg length      : {avg_text_len(html_df[html_text_col]):.0f} chars")
    p(f"  API  'comment_text' — avg len  : {avg_text_len(api_df[api_clean_col]):.0f} chars")
    p(f"  API  'comment' (raw) — avg len : {avg_text_len(api_df[api_raw_col]):.0f} chars")
    p()
    p(f"  HTML 'text'  — HTML tag rate   : {html_artifact_rate(html_df[html_text_col])*100:.1f}%")
    p(f"  API  'comment_text' — tag rate : {html_artifact_rate(api_df[api_clean_col])*100:.1f}%")
    p(f"  API  'comment' (raw) — tag rate: {html_artifact_rate(api_df[api_raw_col])*100:.1f}%")
    p()
    p(f"  HTML 'text'  — >>quote link rate: {quote_link_rate(html_df[html_text_col])*100:.0f}%")
    p(f"  API  'comment_text' — quote rate: {quote_link_rate(api_df[api_clean_col])*100:.0f}%")
    p()
    p("  FINDING: HTML scraper produces tag-free text (BS4 strips markup).")
    p("           API raw comment retains HTML; comment_text is scraper-cleaned.")
    p("           Both cleaned versions still preserve >>quote markers —")
    p("           these need explicit removal before NLP.")

    # ── 5. Timestamp format ────────────────────────────────────────────────────
    p()
    p("5. TIMESTAMP FORMAT")
    p("-" * 40)
    html_times = html_df["time"].dropna().tolist()
    api_times  = api_df["timestamp"].dropna().tolist()
    p(f"  HTML 'time'  example      : {html_times[0] if html_times else 'N/A'}")
    p(f"  API  'timestamp' example  : {api_times[0] if api_times else 'N/A'}")
    p(f"  HTML format               : ISO 8601 string (from <time datetime=...>)")
    p(f"  API  format               : Unix epoch integer (seconds since 1970-01-01)")
    p()
    p("  FINDING: Formats are incompatible — a conversion step is required")
    p("           before any temporal analysis. The API integer is easier to")
    p("           sort and arithmetic-operate on; ISO strings are more readable.")

    # ── 6. Geographic coverage ────────────────────────────────────────────────
    p()
    p("6. GEOGRAPHIC COVERAGE (API only)")
    p("-" * 40)
    country_counts = api_df["poster_country"].value_counts()
    p(f"  Total posts with country data: {api_df['poster_country'].notna().sum()} / {len(api_df)}")
    p(f"  Top countries:")
    for country, count in country_counts.head(8).items():
        p(f"    {country:>4}  {count:>4} posts")
    p()
    p("  FINDING: The HTML scraper has NO geographic data. The API's")
    p("           poster_country field enables geopolitical analysis")
    p("           (e.g., what fraction of caste posts come from India vs US).")

    # ── 7. Media / image data ─────────────────────────────────────────────────
    p()
    p("7. MEDIA / IMAGE DATA")
    p("-" * 40)
    html_img_present = html_df["img_src"].notna().mean() * 100
    api_media_present = api_df["media_filename"].notna().mean() * 100
    p(f"  HTML: posts with image URL    : {html_img_present:.0f}%")
    p(f"  API : posts with media file   : {api_media_present:.0f}%")
    p(f"  API : posts with media_hash   : {api_df['media_hash'].notna().mean()*100:.0f}%")
    p()
    p("  HTML provides: thumbnail URL, filename (from img title attribute)")
    p("  API  provides: original filename, MD5 hash, width×height, size")
    p("  FINDING: API media metadata is richer — the MD5 hash allows exact")
    p("           deduplication and cross-platform image tracking. HTML")
    p("           provides only a thumbnail URL, useless for de-duplication.")

    # ── 8. Backlink / reply graph ─────────────────────────────────────────────
    p()
    p("8. REPLY GRAPH / BACKLINKS")
    p("-" * 40)
    html_bl = html_df["backlinks"].dropna()
    html_bl_present = html_bl.astype(str).str.strip().replace("", float("nan")).dropna()
    p(f"  HTML: OPs with ≥1 backlink     : {len(html_bl_present)} / {len(html_df)}")
    avg_bl = html_bl_present.apply(lambda x: len(x.split("|"))).mean()
    p(f"  HTML: avg backlinks per OP     : {avg_bl:.1f}")
    p()
    p("  API : no backlinks field. Quotes must be parsed from comment HTML.")
    api_has_quote = api_df["comment"].dropna().apply(
        lambda x: bool(re.search(r">>\d+", x))
    )
    p(f"  API : posts with >>quote refs   : {api_has_quote.sum()} / {len(api_df)}"
      f" ({api_has_quote.mean()*100:.0f}%)")
    p()
    p("  FINDING: HTML directly surfaces backlinks as pre-parsed URLs.")
    p("           API requires regex parsing of raw comment HTML to reconstruct")
    p("           the reply graph. Neither approach gives a complete graph:")
    p("           HTML backlinks point only to replies scraped in this dataset;")
    p("           API quotes may reference posts outside the search results.")

    # ── 9. Side-by-side text comparison ───────────────────────────────────────
    p()
    p("9. SAME-POST TEXT COMPARISON (shared thread OPs)")
    p("-" * 40)
    samples = text_overlap_sample(html_df, api_df, n=3)
    if not samples:
        p("  No shared thread IDs found for side-by-side comparison.")
    for tid, html_text, api_text, api_raw in samples:
        p()
        p(f"  Thread {tid}:")
        p(f"  HTML  text : {html_text[:180]!r}")
        p(f"  API   clean: {api_text[:180]!r}")
        p(f"  API   raw  : {api_raw[:180]!r}")

    # ── 10. Summary table ─────────────────────────────────────────────────────
    p()
    p("=" * 70)
    p("SUMMARY: KEY DIFFERENCES")
    p("=" * 70)
    summary = [
        ("Dimension",             "HTML scraper",              "API scraper"),
        ("-" * 22,                "-" * 26,                    "-" * 26),
        ("Posts per thread",      "1 (OP only)",               "All matching posts"),
        ("Total rows (Jan 2021)", str(len(html_df)),            str(len(api_df))),
        ("Text field",            "Clean plain text",          "Raw HTML (needs cleaning)"),
        ("Timestamp format",      "ISO 8601 string",           "Unix epoch integer"),
        ("Poster country",        "Not available",             "Available"),
        ("Media MD5 hash",        "Not available",             "Available"),
        ("Deleted flag",          "Not available",             "Available"),
        ("Backlinks",             "Pre-parsed URL list",       "Must parse from >>quotes"),
        ("Bot detection risk",    "High (Cloudflare/JS)",      "Lower (JSON endpoint)"),
        ("Speed",                 "Slow (browser overhead)",   "Fast (lightweight JSON)"),
        ("Requires Chrome",       "Yes (Selenium version)",    "No"),
    ]
    for row in summary:
        p(f"  {row[0]:<24} {row[1]:<28} {row[2]}")

    p()
    p("RECOMMENDATION FOR THIS RESEARCH:")
    p("  Use the API scraper as the primary data source. It returns more posts,")
    p("  more fields, and cleaner structured data. The HTML scraper is useful")
    p("  only as a fallback when the API is unavailable or rate-limited, or")
    p("  when backlinks are needed without additional parsing.")
    p()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nReport saved → {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--html", default="data/html_jan2021.csv")
    parser.add_argument("--api",  default="data/api_jan2021.csv")
    parser.add_argument("--out",  default="data/comparison_report.txt")
    args = parser.parse_args()
    compare(args.html, args.api, args.out)
