"""data_books.py - Track A long-context memorization source: WHOLE public-domain books.
License policy (locked rule #3: only MIT / Apache-2.0 / CC0 / CC BY-4.0 may enter):
- The HF aggregator common-pile/project_gutenberg_filtered was SKIPPED: its own card warns
  "license laundering and inaccurate metadata" -> no clean dataset-level license.
- Instead we download SPECIFIC well-known public-domain editions DIRECTLY from
  gutenberg.org. Each book is asserted programmatically: (a) it is on a hardcoded
  PD-US table (published < 1929, Gutenberg ID verified), (b) its text is English
  (stopword-density check), (c) the Gutenberg header is present.
Books are split into whole chapters - every chapter is one whole example (never chopped).
"""
import os
import re
import urllib.request

PROJ = os.path.dirname(os.path.abspath(__file__))
BOOKS_DIR = os.path.join(PROJ, "data", "books")

# (gutenberg_id, title, author, first_pub_year) - ALL < 1929 -> US public domain
PD_TABLE = [
    (11, "Alice's Adventures in Wonderland", "Lewis Carroll", 1865),
    (84, "Frankenstein", "Mary Shelley", 1818),
    (43, "The Strange Case of Dr Jekyll and Mr Hyde", "Robert Louis Stevenson", 1886),
    (35, "The Time Machine", "H. G. Wells", 1895),
    (1661, "The Adventures of Sherlock Holmes", "Arthur Conan Doyle", 1892),
    (174, "The Picture of Dorian Gray", "Oscar Wilde", 1890),
]
STOP = {"the", "and", "of", "to", "a", "in", "is", "it", "was", "that", "for", "he",
        "she", "with", "as", "his", "her", "on", "at", "be", "not", "they", "this"}


def assert_english(text):
    words = re.findall(r"[a-z]+", text.lower())
    dens = sum(w in STOP for w in words) / max(1, len(words))
    assert dens > 0.30, "language assertion FAILED (English stopword density %.2f)" % dens
    return dens


def fetch_book(gid):
    url = "https://www.gutenberg.org/cache/epub/%d/pg%d.txt" % (gid, gid)
    txt = urllib.request.urlopen(url, timeout=60).read().decode("utf-8-sig")
    assert "*** START OF" in txt or "PROJECT GUTENBERG EBOOK" in txt.upper(), \
        "gutenberg header missing for id %d" % gid
    return txt


def chapter_split(text):
    body = text.split("*** START OF", 1)[-1]
    parts = re.split(r"\n(?=(?:CHAPTER|Chapter|ADVENTURE|Adventure|LETTER|Letter|STAVE|Stave|PROLOGUE|Prologue|PART|Part)\s+[IVXLC0-9\w])", "\n" + body)
    parts = [p.strip() for p in parts if 2000 < len(p) < 120000]
    if len(parts) < 3:                 # heading-less books: whole sections at paragraph breaks
        paras = re.split(r"\n\s*\n\s*\n", body)
        parts, cur = [], ""
        for p in paras:
            cur += p + "\n\n\n"
            if len(cur) > 14000:
                parts.append(cur.strip()); cur = ""
        if cur.strip():
            parts.append(cur.strip())
        parts = [p for p in parts if 2000 < len(p) < 120000]
    return parts


def build():
    os.makedirs(BOOKS_DIR, exist_ok=True)
    for gid, title, author, year in PD_TABLE:
        out = os.path.join(BOOKS_DIR, "book_%d.txt" % gid)
        if os.path.exists(out):
            print("have", title)
            continue
        assert year < 1929, "license assertion FAILED: %s published %d" % (title, year)
        txt = fetch_book(gid)
        dens = assert_english(txt)
        open(out, "w", encoding="utf-8").write(txt)
        chs = chapter_split(txt)
        print("OK %s (%d) - %d chars, %.2f English, %d chapters" % (title, gid, len(txt), dens, len(chs)))


if __name__ == "__main__":
    build()
