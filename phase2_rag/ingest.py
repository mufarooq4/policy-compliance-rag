"""Phase 2 - ingestion: load PDFs / HTML / TXT (local files or URLs), clean artefacts, section-aware chunking."""
import glob
import os
import re
from collections import Counter

DOC_EXTS = (".pdf", ".html", ".htm", ".txt", ".md")


# --------------------------------------------------------------------------- loading
def make_doc_id(name, used):
    base = re.sub(r"\.[a-z]+$", "", os.path.basename(name), flags=re.I)
    base = "".join(w.capitalize() for w in re.findall(r"[A-Za-z0-9]+", base))[:28] or "Doc"
    doc_id, k = base, 2
    while doc_id in used:
        doc_id, k = f"{base}{k}", k + 1
    used.add(doc_id)
    return doc_id


def _pdf_pages(path):
    try:
        import pymupdf as fitz  # PyMuPDF >= 1.24 name
    except ImportError:
        import fitz
    with fitz.open(path) as pdf:
        return [(i + 1, page.get_text("text")) for i, page in enumerate(pdf)]


def _html_to_text(html):
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else ""
    for t in soup(["script", "style", "noscript", "nav", "footer", "header", "form", "svg", "button", "aside"]):
        t.decompose()
    # prefer the main content region when the page marks one (drops menus / cookie banners / footers)
    main = soup.find("main") or soup.find("article") or soup.find(attrs={"role": "main"})
    if main is not None and len(main.get_text(" ").split()) >= 150:
        soup = main
    for h in soup.find_all(["h1", "h2", "h3", "h4"]):        # keep headings visible for section detection
        h.insert_before("\n## ")
        h.insert_after("\n")
    for li in soup.find_all("li"):
        li.insert_before("\n- ")
    return title, soup.get_text("\n")


def load_documents(docs_dirs=(), urls=(), min_words=150, raw_dir=None):
    """Returns list of {doc_id, title, source, pages: [(page_no, text)]}.
    urls: plain URLs or (name, url) pairs; HTML pages and PDF links are both supported.
    raw_dir: if given, every fetched page is also saved there (re-upload it as a Kaggle Dataset for reproducibility)."""
    docs, used = [], set()
    files = []
    for d in docs_dirs:
        if d and os.path.isdir(d):
            files += [f for f in sorted(glob.glob(os.path.join(d, "**", "*"), recursive=True))
                      if f.lower().endswith(DOC_EXTS) and "/raw_docs/" not in f]
    for f in files:
        try:
            if f.lower().endswith(".pdf"):
                pages, title = _pdf_pages(f), os.path.basename(f)
            elif f.lower().endswith((".html", ".htm")):
                title, text = _html_to_text(open(f, encoding="utf-8", errors="ignore").read())
                title = os.path.basename(f)
                pages = [(1, text)]
            else:
                pages, title = [(1, open(f, encoding="utf-8", errors="ignore").read())], os.path.basename(f)
        except Exception as e:  # noqa: BLE001
            print(f"  ! could not read {f}: {e}")
            continue
        n_words = sum(len(p[1].split()) for p in pages)
        if n_words < min_words:
            print(f"  ! skipped {os.path.basename(f)} (only {n_words} words - scanned PDF or empty page?)")
            continue
        docs.append({"doc_id": make_doc_id(f, used), "title": re.sub(r"\.[a-z]+$", "", title, flags=re.I),
                     "source": f, "pages": pages})
        print(f"  + {docs[-1]['doc_id']:28s} {n_words:6d} words  ({os.path.basename(f)})")
    if raw_dir:
        os.makedirs(raw_dir, exist_ok=True)
    for item in urls:
        name, u = item if isinstance(item, (tuple, list)) else (None, item)
        try:
            import requests
            r = requests.get(u, timeout=45, headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                              "Chrome/124.0 Safari/537.36", "Accept-Language": "en-US,en;q=0.9"})
            r.raise_for_status()
            is_pdf = "pdf" in r.headers.get("content-type", "").lower() or u.lower().split("?")[0].endswith(".pdf")
            if is_pdf:
                import tempfile
                with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                    tmp.write(r.content)
                pages = _pdf_pages(tmp.name)
                title = name or u.rstrip("/").split("/")[-1]
            else:
                title, text = _html_to_text(r.text)
                pages = [(1, text)]
                title = name or title or u.rstrip("/").split("/")[-1]
        except Exception as e:  # noqa: BLE001
            print(f"  ! could not fetch {u}: {e}")
            continue
        n_words = sum(len(p[1].split()) for p in pages)
        if n_words < min_words:
            print(f"  ! skipped {u} (only {n_words} words - page is probably rendered by JavaScript; "
                  f"open it in a browser and Print -> Save as PDF instead)")
            continue
        doc_id = make_doc_id(name or title, used)
        if raw_dir:
            with open(os.path.join(raw_dir, doc_id + (".pdf" if is_pdf else ".html")), "wb") as fh:
                fh.write(r.content)
        docs.append({"doc_id": doc_id, "title": title, "source": u, "pages": pages})
        print(f"  + {doc_id:28s} {n_words:6d} words  ({u})")
    return docs


# --------------------------------------------------------------------------- cleaning
_PAGE_NUM = re.compile(r"^\s*(page\s*)?\d+(\s*(of|/)\s*\d+)?\s*$", re.I)
_JUNK = re.compile(r"^(cookie|accept all|sign in|log in|subscribe|share this|skip to|back to top|©|copyright)", re.I)


def clean_pages(pages):
    """Remove running headers/footers, page numbers, web chrome; fix hyphenation and whitespace."""
    lines_per_page = [[ln.strip() for ln in text.splitlines()] for _, text in pages]
    repeated = set()
    if len(pages) >= 3:
        cnt = Counter(ln for lines in lines_per_page for ln in set(lines) if ln)
        repeated = {ln for ln, c in cnt.items() if c >= 0.5 * len(pages) and len(ln) < 120}
    out = []
    for (pno, _), lines in zip(pages, lines_per_page):
        keep = []
        for ln in lines:
            if not ln or ln in repeated or _PAGE_NUM.match(ln) or _JUNK.match(ln):
                keep.append("")
                continue
            keep.append(re.sub(r"\s+", " ", ln))
        text = "\n".join(keep)
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # de-hyphenate line breaks
        text = re.sub(r"\n{3,}", "\n\n", text)
        out.append((pno, text.strip()))
    return out


# --------------------------------------------------------------------------- section detection + chunking
_NUMBERED = re.compile(r"^(\d+(\.\d+)*[.)]?|[A-Z][.)]|section\s+\d+|article\s+\d+|clause\s+\d+)\s+\S", re.I)


def is_heading(line):
    s = line.strip()
    if s.startswith("## "):
        return True
    words = s.split()
    if not (1 <= len(words) <= 14) or len(s) > 100:
        return False
    if s.endswith("?") and len(words) <= 16:               # FAQ question = section title
        return True
    if s[-1] in ".,;:" and not _NUMBERED.match(s):
        return False
    letters = [c for c in s if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.8 and len(words) <= 10:
        return True
    if _NUMBERED.match(s) and len(words) <= 10:
        return True
    caps = sum(w[0].isupper() for w in words if w[0].isalpha())
    return len(words) <= 8 and caps / max(1, len(words)) >= 0.6 and s[-1] not in ".,;"


def split_sentences(text):
    text = re.sub(r"\s+", " ", text).strip()
    parts = re.split(r"(?<=[.!?;])\s+(?=[A-Z0-9(\"'])|\s+(?=- )", text)
    return [p.strip(" -") for p in parts if len(p.strip(" -")) > 2]


def parse_sections(doc):
    """-> list of {section, page, sentences: [(page, sentence)]} in reading order."""
    sections, cur = [], {"section": "Introduction", "page": 1, "sentences": []}
    for pno, text in clean_pages(doc["pages"]):
        para = []

        def flush():
            if para:
                for s in split_sentences(" ".join(para)):
                    cur["sentences"].append((pno, s))
                para.clear()

        for ln in text.split("\n"):
            if not ln.strip():
                flush()
                continue
            if is_heading(ln):
                flush()
                if cur["sentences"]:
                    sections.append(cur)
                cur = {"section": ln.strip().lstrip("# ").strip()[:90], "page": pno, "sentences": []}
            else:
                para.append(ln.strip())
        flush()
    if cur["sentences"]:
        sections.append(cur)
    # merge tiny sections into the next one (e.g. a heading followed by a single short line)
    merged, carry = [], None
    for sec in sections:
        if carry:
            sec = {"section": f"{carry['section']} / {sec['section']}"[:120], "page": carry["page"],
                   "sentences": carry["sentences"] + sec["sentences"]}
            carry = None
        if sum(len(s.split()) for _, s in sec["sentences"]) < 25:
            carry = sec
        else:
            merged.append(sec)
    if carry:
        if merged:
            merged[-1]["sentences"] += carry["sentences"]
        else:
            merged.append(carry)
    return merged


def chunk_documents(docs, chunk_words=220, overlap_words=40):
    """Section-aware chunking: chunks never cross a section boundary; consecutive chunks share ~overlap words."""
    chunks = []
    for doc in docs:
        n = 0
        for sec in parse_sections(doc):
            sents = sec["sentences"]
            i = 0
            while i < len(sents):
                j, words = i, 0
                while j < len(sents) and (words < chunk_words or j == i):
                    words += len(sents[j][1].split())
                    j += 1
                body = " ".join(s for _, s in sents[i:j])
                n += 1
                chunks.append({
                    "chunk_id": f"{doc['doc_id']}_Chunk{n}", "doc_id": doc["doc_id"], "title": doc["title"],
                    "section": sec["section"], "page": sents[i][0], "text": body,
                    "n_words": len(body.split()), "source": doc["source"]})
                if j >= len(sents):
                    break
                # step back so that the next chunk starts with ~overlap_words of the previous one
                back, k = 0, j
                while k > i + 1 and back < overlap_words:
                    k -= 1
                    back += len(sents[k][1].split())
                i = k if back <= chunk_words // 2 else j
    return chunks


def embed_text(c):
    """Contextual header prepended before embedding / BM25 so chunks know which policy + section they belong to."""
    return f"{c['title']} | {c['section']}\n{c['text']}"
