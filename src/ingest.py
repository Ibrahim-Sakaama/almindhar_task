import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import pdfplumber
from tqdm import tqdm

from src.models import Chunk
from src.retrieval import build_and_save_retrieval


ERROR_CODE_RE = re.compile(r"\bE\d{1,3}\b")
TEST_REF_RE = re.compile(r"refer to test\s*\(?\s*(\d+)\s*\)?", re.IGNORECASE)

# ✅ Stronger: matches Test 3:, TEST (3), Test No. 3, Test #3, and French "Essai 3", "Essai n°3"
TEST_HEADER_RE = re.compile(
    r"\b(?:test|essai)(?:\s*(?:no\.|n°|#))?\s*\(?\s*(\d+)\s*\)?\s*[:\-]?",
    re.IGNORECASE
)

# Chart detection hints
CHART_ROW_HINT_RE = re.compile(r"(fault condition|refer to test|error code chart)", re.IGNORECASE)
CHART_HEADER_RE = re.compile(r"(error code chart|error\s*code\s+fault\s+condition)", re.IGNORECASE)


def _read_pdf_pages(pdf_path: Path) -> List[Tuple[int, str]]:
    pages: List[Tuple[int, str]] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            text = re.sub(r"[ \t]+", " ", text)
            text = re.sub(r"\n{3,}", "\n\n", text).strip()
            pages.append((i + 1, text))
    return pages


def _guess_section(page_text: str) -> str:
    t = page_text.lower()
    if "error code" in t or "error codes" in t:
        return "Error Code Chart"
    if "test" in t and ("procedure" in t or "steps" in t):
        return "Test Procedures"
    # French variants sometimes appear
    if "essai" in t and ("proc" in t or "etape" in t or "étape" in t):
        return "Test Procedures"
    return "Manual"


def _split_into_chunks(page_text: str, max_chars: int = 900) -> List[str]:
    paras = [p.strip() for p in page_text.split("\n\n") if p.strip()]
    chunks: List[str] = []
    buf = ""
    for p in paras:
        if not buf:
            buf = p
        elif len(buf) + 2 + len(p) <= max_chars:
            buf += "\n\n" + p
        else:
            chunks.append(buf)
            buf = p
    if buf:
        chunks.append(buf)
    return chunks


def _dedupe_keep_order(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in items:
        k = x.strip()
        if not k or k in seen:
            continue
        seen.add(k)
        out.append(k)
    return out


def _parse_chart_row(code: str, line: str) -> Tuple[str, str, str]:
    raw = re.sub(rf"\b{re.escape(code)}\b\s*", "", line).strip()

    test_id = ""
    m = TEST_REF_RE.search(raw)
    if m:
        test_id = m.group(1)

    parts = [p.strip() for p in re.split(r"\.\s+", raw) if p.strip()]
    root = parts[0].strip(" .-") if parts else raw.strip(" .-")

    rest = ""
    if len(parts) > 1:
        rest = ". ".join(parts[1:]).strip()

    if "refer to test" in raw.lower() and "refer to test" not in rest.lower():
        idx = raw.lower().find("refer to test")
        if idx >= 0:
            tail = raw[idx:].strip()
            rest = (rest + " " + tail).strip() if rest else tail

    rest = re.sub(r"\s+", " ", rest).strip(" .-")
    return root, rest, test_id


def _steps_from_check_text(check_text: str) -> List[str]:
    if not check_text:
        return []
    parts = re.split(r"(?:;|\.\s+|\n+)", check_text)
    steps = [p.strip(" .-") for p in parts if p and p.strip()]
    return _dedupe_keep_order(steps)[:8]


def _extract_step_lines(text: str) -> List[str]:
    lines = [ln.strip(" -•\t") for ln in text.splitlines() if ln.strip()]
    steps: List[str] = []
    for ln in lines:
        if re.match(r"^(step\s*\d+|(\d+[\).\]])|check|inspect|verify|test|replace|ensure|measure)\b", ln.lower()):
            steps.append(ln)

    if not steps:
        steps = lines[:10]

    bad = {"error code chart", "error", "code fault condition check", "fault condition", "check"}
    steps = [s for s in steps if s.strip().lower() not in bad]
    return _dedupe_keep_order(steps)[:14]


def _build_test_index(chunks: List[Chunk]) -> Dict[str, Dict[str, Any]]:
    """
    tests[source][test_id] = {steps: [...], citation: {...}}
    """
    tests: Dict[str, Dict[str, Any]] = defaultdict(dict)

    for ch in chunks:
        # accept anywhere, but prefer Test Procedures/Manual
        m = TEST_HEADER_RE.search(ch.text)
        if not m:
            continue

        test_id = m.group(1)
        steps = _extract_step_lines(ch.text)
        if not steps:
            continue

        # Keep richest version if duplicates found
        if test_id not in tests[ch.source] or len(steps) > len(tests[ch.source][test_id]["steps"]):
            tests[ch.source][test_id] = {
                "test_id": test_id,
                "steps": steps,
                "citation": {"source": ch.source, "section": ch.section, "page": ch.page},
            }

    return tests


def _extract_kb_per_source(chunks: List[Chunk], tests_index: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    kb: Dict[str, Dict[str, Any]] = {}

    for ch in chunks:
        codes = sorted(set(ERROR_CODE_RE.findall(ch.text)))
        if not codes:
            continue

        lines = [ln.strip(" -•\t") for ln in ch.text.splitlines() if ln.strip()]
        if not lines:
            continue

        for code in codes:
            chart_line: Optional[str] = None
            for ln in lines[:50]:
                if code in ln:
                    chart_line = ln
                    break
            if not chart_line:
                continue

            is_chart_section = (ch.section == "Error Code Chart")
            has_chart_hints = bool(CHART_ROW_HINT_RE.search(chart_line) or CHART_HEADER_RE.search(ch.text))
            if not is_chart_section and not has_chart_hints:
                continue

            root_cause, check_text, test_id = _parse_chart_row(code, chart_line)

            entry_key = f"{ch.source}::{code}"
            citation_chart = {"source": ch.source, "section": ch.section, "page": ch.page}

            citations = [citation_chart]
            steps: List[str] = []

            if test_id and test_id in tests_index.get(ch.source, {}):
                tinfo = tests_index[ch.source][test_id]
                steps = tinfo["steps"]
                citations.append(tinfo["citation"])
            else:
                steps = _steps_from_check_text(check_text)
                if not steps:
                    steps = [f"Refer to test ({test_id})"] if test_id else ["No specific steps found."]

            kb[entry_key] = {
                "error_code": code,
                "root_cause": root_cause,
                "linked_test": test_id,
                "steps": steps[:12],
                "citations": citations[:3],
                "source": ch.source,
            }

    return kb


def ingest_pdfs(data_dir: Path, out_dir: Path) -> Dict[str, Any]:
    pdf_paths = sorted([p for p in data_dir.glob("*.pdf")])
    if not pdf_paths:
        raise FileNotFoundError(f"No PDFs found in: {data_dir.resolve()}")

    all_chunks: List[Chunk] = []

    for pdf in tqdm(pdf_paths, desc="Parsing PDFs"):
        pages = _read_pdf_pages(pdf)
        for page_num, text in pages:
            if not text:
                continue
            section = _guess_section(text)
            for chunk_text in _split_into_chunks(text):
                all_chunks.append(
                    Chunk(
                        text=chunk_text,
                        source=pdf.name,
                        page=page_num,
                        section=section,
                    )
                )

    tests_index = _build_test_index(all_chunks)
    kb = _extract_kb_per_source(all_chunks, tests_index)

    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "chunks.jsonl").write_text(
        "\n".join(json.dumps(ch.__dict__, ensure_ascii=False) for ch in all_chunks),
        encoding="utf-8",
    )
    (out_dir / "kb.json").write_text(json.dumps(kb, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "tests.json").write_text(json.dumps(tests_index, indent=2, ensure_ascii=False), encoding="utf-8")

    build_and_save_retrieval(chunks=all_chunks, out_dir=out_dir)

    return {
        "pdfs_ingested": [p.name for p in pdf_paths],
        "num_chunks": len(all_chunks),
        "num_error_code_entries": len(kb),
        "artifacts": ["chunks.jsonl", "kb.json", "tests.json", "tfidf.joblib"],
        "out_dir": str(out_dir),
    }
