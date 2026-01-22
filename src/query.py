import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.retrieval import load_retrieval, retrieve


ERROR_CODE_RE = re.compile(r"\bE\d{1,3}\b")
MODEL_RE = re.compile(r"\b[A-Z]{3,6}\d{3,6}[A-Z]{1,3}\d?\b", re.IGNORECASE)
TEST_REF_RE = re.compile(r"test\s*\((\d+)\)|\btest\s+(\d+)\b", re.IGNORECASE)

WATER_HINT_RE = re.compile(r"\b(fill|filling|water|drain|draining|pump|pumping|leak|tub)\b", re.IGNORECASE)
HEAT_HINT_RE = re.compile(r"\b(no heat|not heating|heat)\b", re.IGNORECASE)


def _load_json(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _available_sources(out_dir: Path) -> List[str]:
    p = out_dir / "chunks.jsonl"
    if not p.exists():
        return []
    sources = set()
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("source"):
                sources.add(obj["source"])
    return sorted(sources)


def _extract_model_tokens(query: str) -> List[str]:
    toks = [m.group(0).upper() for m in MODEL_RE.finditer(query.upper())]
    toks.sort(key=len, reverse=True)
    return toks


def _detect_model_source_and_token(query: str, out_dir: Path) -> Tuple[Optional[str], Optional[str]]:
    sources = _available_sources(out_dir)
    if not sources:
        return None, None

    tokens = _extract_model_tokens(query)
    if not tokens:
        return None, None

    sources_u = [(s, s.upper()) for s in sources]
    for tok in tokens:
        expected = f"TECH_SHEET_{tok}.PDF"
        for s, su in sources_u:
            if su == expected:
                return s, tok
        for s, su in sources_u:
            if tok in su:
                return s, tok
    return None, None


def _is_likely_dryer_source(source: str) -> bool:
    u = source.upper()
    return "FFLE" in u or "FFQE" in u


def _pick_best_kb_entry(kb: Dict[str, Any], code: str, source: Optional[str]) -> Optional[Dict[str, Any]]:
    cands = []
    for _, v in kb.items():
        if v.get("error_code") == code and (not source or v.get("source") == source):
            cands.append(v)
    if not cands:
        return None

    def score(e):
        c = e.get("citations", [])
        return 2 if c and c[0].get("section") == "Error Code Chart" else 1

    cands.sort(key=score, reverse=True)
    return cands[0]


def _extract_steps_from_chunk_text(text: str, max_lines: int = 12) -> List[str]:
    lines = [l.strip(" -•\t") for l in text.splitlines() if l.strip()]

    drop = (
        "dryer tech data sheet", "this information is intended", "caution:",
        "please return", "error code chart", "function test sequence",
        "code fault possible", "possible fault", "possible solutions",
        "dryer error code table", "contents page", "acronym table"
    )

    cleaned = []
    for l in lines:
        ll = l.lower()
        if ll.startswith(drop):
            continue
        if ll == "code":
            continue
        cleaned.append(l)

    steps = []
    for l in cleaned:
        if re.match(r"^(step\s*\d+|\d+[\).\]]|check|inspect|verify|measure|replace|ensure|clean|is|are)\b", l.lower()):
            steps.append(l)

    if not steps:
        steps = cleaned[:max_lines]

    out, seen = [], set()
    for s in steps:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out[:max_lines]


def _build_best_effort_from_results(results, max_items=3):
    steps, citations = [], []
    for _, meta in results[:max_items]:
        for s in _extract_steps_from_chunk_text(meta.get("text", "")):
            if s not in steps:
                steps.append(s)
        c = {"source": meta.get("source"), "section": meta.get("section"), "page": meta.get("page")}
        if c.get("source") and c not in citations:
            citations.append(c)
    return steps[:10], citations[:3]


def _filter_results_to_source(results, source: str):
    return [(s, m) for s, m in results if m.get("source") == source]


def _extract_test_number(steps: List[str]) -> Optional[str]:
    for s in steps:
        m = TEST_REF_RE.search(s)
        if m:
            return m.group(1) or m.group(2)
    return None


def _is_error_code_chart(meta: Dict[str, Any]) -> bool:
    sec = (meta.get("section") or "").lower()
    return "error code chart" in sec


def _load_chunks_for_source(out_dir: Path, source: str) -> List[Dict[str, Any]]:
    p = out_dir / "chunks.jsonl"
    if not p.exists():
        return []
    out = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("source") == source:
                out.append(obj)
    return out


def _find_test_steps_in_chunks(out_dir: Path, source: str, test_no: str) -> Tuple[List[str], List[Dict[str, Any]]]:
    chunks = _load_chunks_for_source(out_dir, source)
    if not chunks:
        return [], []

    pat = re.compile(rf"\btest\s*\(?\s*{re.escape(test_no)}\s*\)?\b", re.IGNORECASE)

    hit_idx = None
    for i, ch in enumerate(chunks):
        if pat.search(ch.get("text", "")):
            hit_idx = i
            break

    if hit_idx is None:
        return [], []

    window = chunks[hit_idx: hit_idx + 4]
    combined = "\n".join(ch.get("text", "") for ch in window)

    steps = _extract_steps_from_chunk_text(combined, max_lines=12)

    citations = []
    for ch in window[:2]:
        citations.append({"source": ch.get("source"), "section": ch.get("section"), "page": ch.get("page")})

    uniq = []
    seen = set()
    for c in citations:
        key = (c.get("source"), c.get("section"), c.get("page"))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(c)

    return steps, uniq


def _direct_fallback_chunks_for_source(out_dir: Path, source: str, limit: int = 3) -> List[Dict[str, Any]]:
    """
    Deterministic: grab a few chunks from chunks.jsonl for that PDF
    so citations stay correct when retrieval drifts to other PDFs.
    """
    chunks = _load_chunks_for_source(out_dir, source)
    return chunks[:limit]


def answer_query(
    query: str,
    out_dir: Path,
    top_k: int = 8,
    threshold: float = 0.28,
) -> Dict[str, Any]:

    store = load_retrieval(out_dir)
    kb = _load_json(out_dir / "kb.json") or {}
    tests = _load_json(out_dir / "tests.json") or {}

    source, model_tok = _detect_model_source_and_token(query, out_dir)
    mismatch = bool(source and _is_likely_dryer_source(source) and WATER_HINT_RE.search(query))

    # ---- 1) Explicit error code via KB ----
    explicit = ERROR_CODE_RE.search(query)
    if explicit:
        code = explicit.group(0)
        entry = _pick_best_kb_entry(kb, code, source)
        if entry:
            steps = entry.get("steps", [])
            citations = entry.get("citations", [])

            test_no = _extract_test_number(steps)
            if test_no and source:
                test_steps = tests.get(source, {}).get(str(test_no))
                if isinstance(test_steps, list) and test_steps:
                    steps = test_steps
                else:
                    steps3, cits3 = _find_test_steps_in_chunks(out_dir, source, test_no)
                    if steps3:
                        steps = steps3
                        for c in cits3:
                            if c not in citations:
                                citations.append(c)
                    else:
                        q = f'{model_tok or ""} "Test ({test_no})" test {test_no} procedure verification correction'
                        r = retrieve(q, store, top_k=20)
                        r = _filter_results_to_source(r, source)
                        r_nonchart = [(s, m) for (s, m) in r if not _is_error_code_chart(m)]
                        if r_nonchart:
                            steps2, c2 = _build_best_effort_from_results(r_nonchart, max_items=3)
                            if steps2:
                                steps = steps2
                            for c in c2:
                                if c not in citations:
                                    citations.append(c)

            return {
                "error_code": code,
                "confidence": 0.95 if not mismatch else 0.55,
                "root_cause": entry.get("root_cause", ""),
                "steps": steps or ["No specific steps found."],
                "citations": citations,
                "fallback_used": mismatch,
            }

    # ---- 2) Retrieval path (KB miss or symptom-only) ----
    results = retrieve(query, store, top_k)

    if source:
        filtered = _filter_results_to_source(results, source)
        if not filtered:
            q2 = f"{model_tok or ''} {query}"
            results2 = retrieve(q2, store, top_k)
            filtered2 = _filter_results_to_source(results2, source)
            results = filtered2 or results
        else:
            results = filtered

    # KB missed explicit code → best-effort recovery
    if explicit and source:
        code = explicit.group(0)
        if any(code in (m.get("text", "")) for _, m in results):
            steps, citations = _build_best_effort_from_results(results)
            return {
                "error_code": code,
                "confidence": max(threshold, 0.25),
                "root_cause": "Extracted from manual error-code table (KB entry missing due to formatting).",
                "steps": steps,
                "citations": citations,
                "fallback_used": True,
            }

    steps, citations = _build_best_effort_from_results(results)

    # ✅ Critical: if model is known, don't allow citations to drift to other PDFs
    if source:
        if not citations or any(c.get("source") != source for c in citations):
            direct = _direct_fallback_chunks_for_source(out_dir, source, limit=3)
            if direct:
                steps = []
                citations = []
                for obj in direct:
                    for ln in _extract_steps_from_chunk_text(obj.get("text", ""), max_lines=8):
                        if ln not in steps:
                            steps.append(ln)
                    citations.append({"source": obj.get("source"), "section": obj.get("section"), "page": obj.get("page")})

    if HEAT_HINT_RE.search(query) and source and _is_likely_dryer_source(source):
        pref = [
            "Check the power supply and confirm the cycle is not set to Air/No Heat.",
            "Clean lint filter and ensure vent/duct is not blocked.",
        ]
        steps = pref + steps

    if mismatch:
        steps = ["Symptom does not match appliance type. Please verify model."] + steps

    return {
        "error_code": "",
        "confidence": results[0][0] if results else 0.0,
        "root_cause": "Best-effort guidance from retrieved manual sections.",
        "steps": steps[:10] if steps else ["No strong match found."],
        "citations": citations[:3],
        "fallback_used": True,
    }
