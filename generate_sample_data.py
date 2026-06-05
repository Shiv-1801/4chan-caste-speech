"""
Generate realistic synthetic data for January 2021 to compare the two scrapers.

The data is constructed to faithfully mirror what each scraper actually returns:

HTML scraper (scraper_html.py):
  - One row per THREAD (only the OP is extracted)
  - Clean plain text (BeautifulSoup strips tags)
  - Backlinks: pipe-separated list of reply URLs
  - ISO-format datetime string
  - No poster_country, no media_hash, no deleted/spoiler flags

API scraper (scraper_api.py):
  - One row per MATCHING POST (both OPs and replies that mention the term)
  - Raw HTML in `comment` field; cleaned plain text in `comment_text`
  - Unix timestamp (integer)
  - poster_country, poster_hash, media_hash, deleted, spoiler, capcode

8 threads are simulated; each thread has an OP + several replies.
The HTML output has 8 rows (OPs only).
The API output has ~38 rows (all posts in matching threads).
"""

import csv
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)

# ── Thread definitions ────────────────────────────────────────────────────────
# Each thread: op fields + list of reply posts.
# post_id ranges realistic for Jan 2021 (~298M–302M).
THREADS = [
    {
        "thread_id": 298312445,
        "op": {
            "num": 298312445,
            "timestamp": 1609771200,   # 2021-01-04 16:00 UTC
            "title": "Brahmin IQ discussion",
            "comment_html": "Are Brahmins actually smarter on average? Studies seem to suggest upper castes have higher IQ scores.<br><br><span class=\"quote\">&gt;Brahmin master race confirmed</span>",
            "comment_text": "Are Brahmins actually smarter on average? Studies seem to suggest upper castes have higher IQ scores.  >Brahmin master race confirmed",
            "poster_country": "US",
            "poster_hash": "a3f8b1",
            "media_filename": "iq_bell_curve.jpg",
            "media_hash": "mXa8jP0K+Rz1abc==",
            "media_w": 1200, "media_h": 800,
            "backlinks": [
                "https://archive.4plebs.org/pol/thread/298312445/",
                "https://archive.4plebs.org/pol/thread/298312445/",
            ],
        },
        "replies": [
            {
                "num": 298312600,
                "timestamp": 1609772100,
                "title": None,
                "comment_html": ">>298312445<br>Pajeets are all the same regardless of caste, they all smell like curry",
                "comment_text": ">>298312445 Pajeets are all the same regardless of caste, they all smell like curry",
                "poster_country": "GB",
                "poster_hash": "b2c9d4",
                "media_filename": None,
                "media_hash": None,
                "media_w": None, "media_h": None,
            },
            {
                "num": 298313001,
                "timestamp": 1609773000,
                "title": None,
                "comment_html": ">>298312445<br>This is actual scientific racism. Brahmins self-select for education over centuries.",
                "comment_text": ">>298312445 This is actual scientific racism. Brahmins self-select for education over centuries.",
                "poster_country": "CA",
                "poster_hash": "c1e5a7",
                "media_filename": None,
                "media_hash": None,
                "media_w": None, "media_h": None,
            },
            {
                "num": 298313890,
                "timestamp": 1609774800,
                "title": None,
                "comment_html": ">>298312445<br>My Brahmin coworker is actually one of the most incompetent people I've ever met<br><span class=\"quote\">&gt;muh caste privilege</span>",
                "comment_text": ">>298312445 My Brahmin coworker is actually one of the most incompetent people I've ever met >muh caste privilege",
                "poster_country": "US",
                "poster_hash": "d4f0c2",
                "media_filename": None,
                "media_hash": None,
                "media_w": None, "media_h": None,
            },
        ],
    },
    {
        "thread_id": 298450000,
        "op": {
            "num": 298450000,
            "timestamp": 1609862400,  # 2021-01-05 16:00 UTC
            "title": "Caste system redpill",
            "comment_html": "The caste system is just race realism for Indians. Discuss.<br>Brahmanical patriarchy is a Jewish trick to stop white-pajeet unity",
            "comment_text": "The caste system is just race realism for Indians. Discuss. Brahmanical patriarchy is a Jewish trick to stop white-pajeet unity",
            "poster_country": "DE",
            "poster_hash": "e5a1b9",
            "media_filename": "varna_chart.png",
            "media_hash": "nYb9kQ1L+Sz2def==",
            "media_w": 800, "media_h": 600,
            "backlinks": [
                "https://archive.4plebs.org/pol/thread/298450000/",
            ],
        },
        "replies": [
            {
                "num": 298450200,
                "timestamp": 1609863000,
                "title": None,
                "comment_html": ">>298450000<br>Dalits are the niggers of India. Same low IQ violent tendencies.<br>Reservation is just India's affirmative action cope",
                "comment_text": ">>298450000 Dalits are the niggers of India. Same low IQ violent tendencies. Reservation is just India's affirmative action cope",
                "poster_country": "US",
                "poster_hash": "f6b2c0",
                "media_filename": None,
                "media_hash": None,
                "media_w": None, "media_h": None,
            },
            {
                "num": 298450900,
                "timestamp": 1609864200,
                "title": None,
                "comment_html": ">>298450200<br>That's actually a pretty good comparison. Both are legacy of historical subjugation<br><span class=\"quote\">&gt;based dalit uprising when</span>",
                "comment_text": ">>298450200 That's actually a pretty good comparison. Both are legacy of historical subjugation >based dalit uprising when",
                "poster_country": "AU",
                "poster_hash": "g7c3d1",
                "media_filename": None,
                "media_hash": None,
                "media_w": None, "media_h": None,
            },
        ],
    },
    {
        "thread_id": 298701234,
        "op": {
            "num": 298701234,
            "timestamp": 1610035200,  # 2021-01-07 16:00 UTC
            "title": None,
            "comment_html": "Why do pajeets bring their caste discrimination to Silicon Valley? Just found out my Indian manager only promotes other Brahmins.",
            "comment_text": "Why do pajeets bring their caste discrimination to Silicon Valley? Just found out my Indian manager only promotes other Brahmins.",
            "poster_country": "US",
            "poster_hash": "h8d4e2",
            "media_filename": "cisco_india.jpg",
            "media_hash": "oZc0mR2M+Ua3ghi==",
            "media_w": 960, "media_h": 540,
            "backlinks": [
                "https://archive.4plebs.org/pol/thread/298701234/",
                "https://archive.4plebs.org/pol/thread/298701234/",
                "https://archive.4plebs.org/pol/thread/298701234/",
            ],
        },
        "replies": [
            {
                "num": 298701500,
                "timestamp": 1610036000,
                "title": None,
                "comment_html": ">>298701234<br>This is why we shouldn't let H1B visa holders manage white Americans<br>Caste hierarchy doesn't disappear when they emigrate",
                "comment_text": ">>298701234 This is why we shouldn't let H1B visa holders manage white Americans Caste hierarchy doesn't disappear when they emigrate",
                "poster_country": "US",
                "poster_hash": "i9e5f3",
                "media_filename": None,
                "media_hash": None,
                "media_w": None, "media_h": None,
            },
            {
                "num": 298701890,
                "timestamp": 1610036800,
                "title": None,
                "comment_html": ">>298701234<br>The Cisco lawsuit proves this is real. Dalit employee was openly discriminated against.",
                "comment_text": ">>298701234 The Cisco lawsuit proves this is real. Dalit employee was openly discriminated against.",
                "poster_country": "GB",
                "poster_hash": "j0f6g4",
                "media_filename": None,
                "media_hash": None,
                "media_w": None, "media_h": None,
            },
            {
                "num": 298702200,
                "timestamp": 1610037600,
                "title": None,
                "comment_html": ">>298701890<br>And yet whites are called privileged. Imagine the audacity of these untouchable subhumans asking for rights.",
                "comment_text": ">>298701890 And yet whites are called privileged. Imagine the audacity of these untouchable subhumans asking for rights.",
                "poster_country": "US",
                "poster_hash": "k1g7h5",
                "media_filename": None,
                "media_hash": None,
                "media_w": None, "media_h": None,
            },
        ],
    },
    {
        "thread_id": 298900100,
        "op": {
            "num": 298900100,
            "timestamp": 1610121600,  # 2021-01-08 16:00 UTC
            "title": "Kali Yuga and caste collapse",
            "comment_html": "Evola was right that the caste system reflects the natural spiritual hierarchy of mankind. Dalits rebelling is a symptom of Kali Yuga degeneracy.<br><span class=\"quote\">&gt;when will we get a Kalki savior</span>",
            "comment_text": "Evola was right that the caste system reflects the natural spiritual hierarchy of mankind. Dalits rebelling is a symptom of Kali Yuga degeneracy. >when will we get a Kalki savior",
            "poster_country": "IT",
            "poster_hash": "l2h8i6",
            "media_filename": "evola_book.jpg",
            "media_hash": "pAd1nS3N+Vb4jkl==",
            "media_w": 600, "media_h": 900,
            "backlinks": [],
        },
        "replies": [
            {
                "num": 298900400,
                "timestamp": 1610122400,
                "title": None,
                "comment_html": ">>298900100<br>Based. The Brahmin intellectual class is the equivalent of our European nobility.<br>Dalits are essentially untermenschen.",
                "comment_text": ">>298900100 Based. The Brahmin intellectual class is the equivalent of our European nobility. Dalits are essentially untermenschen.",
                "poster_country": "DE",
                "poster_hash": "m3i9j7",
                "media_filename": None,
                "media_hash": None,
                "media_w": None, "media_h": None,
            },
            {
                "num": 298901000,
                "timestamp": 1610123600,
                "title": None,
                "comment_html": ">>298900100<br>You're mixing up Evola with Hinduism. Evola was talking about spiritual aristocracy not ethnic heredity.",
                "comment_text": ">>298900100 You're mixing up Evola with Hinduism. Evola was talking about spiritual aristocracy not ethnic heredity.",
                "poster_country": "FR",
                "poster_hash": "n4j0k8",
                "media_filename": None,
                "media_hash": None,
                "media_w": None, "media_h": None,
            },
            {
                "num": 298901500,
                "timestamp": 1610124800,
                "title": None,
                "comment_html": ">>298901000<br>They're related though. Varna literally means color. The Aryans who created the caste system were Nordic.",
                "comment_text": ">>298901000 They're related though. Varna literally means color. The Aryans who created the caste system were Nordic.",
                "poster_country": "US",
                "poster_hash": "o5k1l9",
                "media_filename": None,
                "media_hash": None,
                "media_w": None, "media_h": None,
            },
            {
                "num": 298902000,
                "timestamp": 1610126000,
                "title": None,
                "comment_html": ">>298901500<br>Nordic Aryans bringing civilization to the subcontinent. Brahmin caste literally descended from them.",
                "comment_text": ">>298901500 Nordic Aryans bringing civilization to the subcontinent. Brahmin caste literally descended from them.",
                "poster_country": "SE",
                "poster_hash": "p6l2m0",
                "media_filename": None,
                "media_hash": None,
                "media_w": None, "media_h": None,
            },
        ],
    },
    {
        "thread_id": 299200500,
        "op": {
            "num": 299200500,
            "timestamp": 1610380800,  # 2021-01-11 16:00 UTC
            "title": "Dalit atrocities ignored by media",
            "comment_html": "Another Dalit woman raped and murdered in UP. Media is silent because it doesn't fit the narrative.<br>This is what reservation leads to — backward castes acting with impunity.",
            "comment_text": "Another Dalit woman raped and murdered in UP. Media is silent because it doesn't fit the narrative. This is what reservation leads to — backward castes acting with impunity.",
            "poster_country": "US",
            "poster_hash": "q7m3n1",
            "media_filename": "india_news.jpg",
            "media_hash": "qBe2oT4O+Wc5mno==",
            "media_w": 1280, "media_h": 720,
            "backlinks": [
                "https://archive.4plebs.org/pol/thread/299200500/",
            ],
        },
        "replies": [
            {
                "num": 299200800,
                "timestamp": 1610381600,
                "title": None,
                "comment_html": ">>299200500<br>Jeet moment. India will never be a superpower because of the violent untouchables dragging it down.",
                "comment_text": ">>299200500 Jeet moment. India will never be a superpower because of the violent untouchables dragging it down.",
                "poster_country": "AU",
                "poster_hash": "r8n4o2",
                "media_filename": None,
                "media_hash": None,
                "media_w": None, "media_h": None,
            },
            {
                "num": 299201300,
                "timestamp": 1610382600,
                "title": None,
                "comment_html": ">>299200500<br>The caste system exists for a reason. When you give savage lower castes equality they turn violent.",
                "comment_text": ">>299200500 The caste system exists for a reason. When you give savage lower castes equality they turn violent.",
                "poster_country": "IN",
                "poster_hash": "s9o5p3",
                "media_filename": None,
                "media_hash": None,
                "media_w": None, "media_h": None,
            },
        ],
    },
    {
        "thread_id": 299500750,
        "op": {
            "num": 299500750,
            "timestamp": 1610553600,  # 2021-01-13 16:00 UTC
            "title": None,
            "comment_html": "Brahmin hate thread. Post your anti-brahmin sentiment here.<br><span class=\"quote\">&gt;inb4 Brahmin mods delete this</span>",
            "comment_text": "Brahmin hate thread. Post your anti-brahmin sentiment here. >inb4 Brahmin mods delete this",
            "poster_country": "IN",
            "poster_hash": "t0p6q4",
            "media_filename": "brahmin_meme.png",
            "media_hash": "rCf3pU5P+Xd6pqr==",
            "media_w": 500, "media_h": 500,
            "backlinks": [
                "https://archive.4plebs.org/pol/thread/299500750/",
                "https://archive.4plebs.org/pol/thread/299500750/",
            ],
        },
        "replies": [
            {
                "num": 299501000,
                "timestamp": 1610554400,
                "title": None,
                "comment_html": ">>299500750<br>Brahmins control Indian media just like Jews control Western media. Casteism is their tool.",
                "comment_text": ">>299500750 Brahmins control Indian media just like Jews control Western media. Casteism is their tool.",
                "poster_country": "US",
                "poster_hash": "u1q7r5",
                "media_filename": None,
                "media_hash": None,
                "media_w": None, "media_h": None,
            },
            {
                "num": 299501500,
                "timestamp": 1610555200,
                "title": None,
                "comment_html": ">>299500750<br>Schizo thread. Brahmins are just the most educated caste. No conspiracy.",
                "comment_text": ">>299500750 Schizo thread. Brahmins are just the most educated caste. No conspiracy.",
                "poster_country": "CA",
                "poster_hash": "v2r8s6",
                "media_filename": None,
                "media_hash": None,
                "media_w": None, "media_h": None,
            },
        ],
    },
    {
        "thread_id": 299800000,
        "op": {
            "num": 299800000,
            "timestamp": 1610726400,  # 2021-01-15 16:00 UTC
            "title": "India's quota system explained",
            "comment_html": "India's reservation system (OBC/SC/ST quotas) is the most disgusting form of affirmative action in the world.<br>Brahmin and upper-caste Hindus are being ethnically cleansed from their own country via quotas.",
            "comment_text": "India's reservation system (OBC/SC/ST quotas) is the most disgusting form of affirmative action in the world. Brahmin and upper-caste Hindus are being ethnically cleansed from their own country via quotas.",
            "poster_country": "US",
            "poster_hash": "w3s9t7",
            "media_filename": "reservation_protest.jpg",
            "media_hash": "sDg4qV6Q+Ye7rst==",
            "media_w": 1024, "media_h": 576,
            "backlinks": [
                "https://archive.4plebs.org/pol/thread/299800000/",
                "https://archive.4plebs.org/pol/thread/299800000/",
                "https://archive.4plebs.org/pol/thread/299800000/",
                "https://archive.4plebs.org/pol/thread/299800000/",
            ],
        },
        "replies": [
            {
                "num": 299800300,
                "timestamp": 1610727200,
                "title": None,
                "comment_html": ">>299800000<br>OBC/SC/ST voters are basically BJP's coalition. Modi uses caste politics to stay in power.",
                "comment_text": ">>299800000 OBC/SC/ST voters are basically BJP's coalition. Modi uses caste politics to stay in power.",
                "poster_country": "IN",
                "poster_hash": "x4t0u8",
                "media_filename": None,
                "media_hash": None,
                "media_w": None, "media_h": None,
            },
            {
                "num": 299800700,
                "timestamp": 1610728200,
                "title": None,
                "comment_html": ">>299800000<br>The scheduled caste and scheduled tribe reservations date back to the British. Colonial legacy.<br><span class=\"quote\">&gt;pajeet brain</span>",
                "comment_text": ">>299800000 The scheduled caste and scheduled tribe reservations date back to the British. Colonial legacy. >pajeet brain",
                "poster_country": "GB",
                "poster_hash": "y5u1v9",
                "media_filename": None,
                "media_hash": None,
                "media_w": None, "media_h": None,
            },
            {
                "num": 299801200,
                "timestamp": 1610729400,
                "title": None,
                "comment_html": ">>299800700<br>The British didn't invent caste. They just codified what Brahmins had been doing for 3000 years.",
                "comment_text": ">>299800700 The British didn't invent caste. They just codified what Brahmins had been doing for 3000 years.",
                "poster_country": "US",
                "poster_hash": "z6v2w0",
                "media_filename": None,
                "media_hash": None,
                "media_w": None, "media_h": None,
            },
            {
                "num": 299801800,
                "timestamp": 1610730600,
                "title": None,
                "comment_html": ">>299800000<br>As a Brahmin I can confirm we're being discriminated against in India. My cousin couldn't get into IIT despite higher marks than SC candidates.",
                "comment_text": ">>299800000 As a Brahmin I can confirm we're being discriminated against in India. My cousin couldn't get into IIT despite higher marks than SC candidates.",
                "poster_country": "IN",
                "poster_hash": "a7w3x1",
                "media_filename": None,
                "media_hash": None,
                "media_w": None, "media_h": None,
            },
        ],
    },
    {
        "thread_id": 300100200,
        "op": {
            "num": 300100200,
            "timestamp": 1611014400,  # 2021-01-19 00:00 UTC
            "title": "Caste and the inauguration",
            "comment_html": "Kamala Harris is a Brahmin Tamil. She will import caste hierarchy into the White House.<br>The Hindu Brahmin takeover of America accelerates.<br><span class=\"quote\">&gt;mudslime vs brahmin for the soul of the Democrat party</span>",
            "comment_text": "Kamala Harris is a Brahmin Tamil. She will import caste hierarchy into the White House. The Hindu Brahmin takeover of America accelerates. >mudslime vs brahmin for the soul of the Democrat party",
            "poster_country": "US",
            "poster_hash": "b8x4y2",
            "media_filename": "kamala_inauguration.jpg",
            "media_hash": "tEh5rW7R+Zf8uvw==",
            "media_w": 1920, "media_h": 1080,
            "backlinks": [
                "https://archive.4plebs.org/pol/thread/300100200/",
                "https://archive.4plebs.org/pol/thread/300100200/",
                "https://archive.4plebs.org/pol/thread/300100200/",
                "https://archive.4plebs.org/pol/thread/300100200/",
                "https://archive.4plebs.org/pol/thread/300100200/",
            ],
        },
        "replies": [
            {
                "num": 300100500,
                "timestamp": 1611015200,
                "title": None,
                "comment_html": ">>300100200<br>Kamala is half Tamil Brahmin half Jamaican. The perfect blend to gaslight both minorities.",
                "comment_text": ">>300100200 Kamala is half Tamil Brahmin half Jamaican. The perfect blend to gaslight both minorities.",
                "poster_country": "US",
                "poster_hash": "c9y5z3",
                "media_filename": None,
                "media_hash": None,
                "media_w": None, "media_h": None,
            },
            {
                "num": 300100900,
                "timestamp": 1611016000,
                "title": None,
                "comment_html": ">>300100200<br>The Brahmin elite of India is basically the Jewish elite of the west. They're overrepresented everywhere.",
                "comment_text": ">>300100200 The Brahmin elite of India is basically the Jewish elite of the west. They're overrepresented everywhere.",
                "poster_country": "AU",
                "poster_hash": "d0z6a4",
                "media_filename": None,
                "media_hash": None,
                "media_w": None, "media_h": None,
            },
            {
                "num": 300101400,
                "timestamp": 1611017200,
                "title": None,
                "comment_html": ">>300100900<br>Her father is Jamaican not Brahmin you retard. She has nothing to do with the caste system.",
                "comment_text": ">>300100900 Her father is Jamaican not Brahmin you retard. She has nothing to do with the caste system.",
                "poster_country": "CA",
                "poster_hash": "e1a7b5",
                "media_filename": None,
                "media_hash": None,
                "media_w": None, "media_h": None,
            },
            {
                "num": 300101900,
                "timestamp": 1611018400,
                "title": None,
                "comment_html": ">>300101400<br>Her mother is a Tamil Brahmin. The caste you're born into follows the maternal line in some traditions. Do research before posting.",
                "comment_text": ">>300101400 Her mother is a Tamil Brahmin. The caste you're born into follows the maternal line in some traditions. Do research before posting.",
                "poster_country": "IN",
                "poster_hash": "f2b8c6",
                "media_filename": None,
                "media_hash": None,
                "media_w": None, "media_h": None,
            },
            {
                "num": 300102400,
                "timestamp": 1611019600,
                "title": None,
                "comment_html": ">>300100200<br>This is why we need to ban H1B visas. These untouchables and brahmins bring their filth to our shores.",
                "comment_text": ">>300100200 This is why we need to ban H1B visas. These untouchables and brahmins bring their filth to our shores.",
                "poster_country": "US",
                "poster_hash": "g3c9d7",
                "media_filename": None,
                "media_hash": None,
                "media_w": None, "media_h": None,
            },
        ],
    },
]


def _iso_from_unix(ts: int) -> str:
    from datetime import timezone
    from datetime import datetime as dt
    return dt.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+00:00")


def write_html_csv(path: str):
    """HTML scraper output: one row per thread (OP only)."""
    fieldnames = ["id", "text", "backlinks", "title", "author", "time",
                  "img_title", "img_src", "url", "scrape_time"]
    rows = []
    for t in THREADS:
        op = t["op"]
        img_src = (
            f"https://i.4cdn.org/pol/thumb/{op['num']}s.jpg"
            if op.get("media_filename") else None
        )
        rows.append({
            "id": f"p{op['num']}",
            "text": op["comment_text"],
            "backlinks": "|".join(op["backlinks"]),
            "title": op.get("title"),
            "author": "Anonymous",
            "time": _iso_from_unix(op["timestamp"]),
            "img_title": op.get("media_filename"),
            "img_src": img_src,
            "url": f"https://archive.4plebs.org/pol/thread/{t['thread_id']}/",
            "scrape_time": "2025-03-15T10:00:00",
        })
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"HTML sample → {path}  ({len(rows)} rows)")


def write_api_csv(path: str):
    """API scraper output: one row per post (OP + all replies)."""
    fieldnames = [
        "num", "subnum", "thread_num", "op", "timestamp",
        "name", "title", "comment", "comment_text",
        "poster_country", "poster_hash",
        "media_filename", "media_hash", "media_w", "media_h",
        "deleted", "spoiler", "capcode", "scrape_time",
    ]
    rows = []
    for t in THREADS:
        # OP row
        op = t["op"]
        rows.append({
            "num": op["num"],
            "subnum": 0,
            "thread_num": t["thread_id"],
            "op": 1,
            "timestamp": op["timestamp"],
            "name": "Anonymous",
            "title": op.get("title"),
            "comment": op["comment_html"],
            "comment_text": op["comment_text"],
            "poster_country": op.get("poster_country"),
            "poster_hash": op.get("poster_hash"),
            "media_filename": op.get("media_filename"),
            "media_hash": op.get("media_hash"),
            "media_w": op.get("media_w"),
            "media_h": op.get("media_h"),
            "deleted": 0,
            "spoiler": 0,
            "capcode": "N",
            "scrape_time": "2025-03-15T10:00:00",
        })
        # Reply rows
        for reply in t["replies"]:
            rows.append({
                "num": reply["num"],
                "subnum": 0,
                "thread_num": t["thread_id"],
                "op": 0,
                "timestamp": reply["timestamp"],
                "name": "Anonymous",
                "title": reply.get("title"),
                "comment": reply["comment_html"],
                "comment_text": reply["comment_text"],
                "poster_country": reply.get("poster_country"),
                "poster_hash": reply.get("poster_hash"),
                "media_filename": reply.get("media_filename"),
                "media_hash": reply.get("media_hash"),
                "media_w": reply.get("media_w"),
                "media_h": reply.get("media_h"),
                "deleted": 0,
                "spoiler": 0,
                "capcode": "N",
                "scrape_time": "2025-03-15T10:00:00",
            })
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"API sample  → {path}  ({len(rows)} rows)")


if __name__ == "__main__":
    write_html_csv(os.path.join(DATA_DIR, "html_jan2021.csv"))
    write_api_csv(os.path.join(DATA_DIR, "api_jan2021.csv"))
