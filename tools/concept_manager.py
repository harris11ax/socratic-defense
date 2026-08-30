#!/usr/bin/env python3
"""concept_manager — build, advance, and query the Socratic-defense concept map.

Owns `concept_map.json`. Concepts are grouped into prerequisite-ordered clusters
of 3-6 nodes and move along the strict progression
`unexplored -> defined -> integrated`.

Subcommands:
  init <pdf_or_md_path>              ingest a lecture (PDF / image / Markdown /
      [--backend gemini|local]       text). Default `--backend gemini` sends the
                                     document to Gemini and writes concept_map.json
                                     from the Structured Outputs response; `local`
                                     uses the deterministic pypdf/heuristic path.
  update <concept_id> <state>        advance one concept (validates the
      --reasoning "<why>"            progression) and print an ASCII status table
  get-next-target                    print the next unmastered concept whose
                                     prerequisites are already integrated

Global option: --map <path> (default: $CONCEPT_MAP_PATH or ./concept_map.json).
"""

import argparse
import json
import os
import re
import sys
import tempfile
from datetime import datetime, timezone

ALLOWED_STATES = ("unexplored", "defined", "integrated")
FORWARD_EDGES = {("unexplored", "defined"), ("defined", "integrated")}
MAX_CONCEPTS_PER_CLUSTER = 6
MIN_CONCEPTS_PER_CLUSTER = 3
TOTAL_CONCEPTS_FALLBACK = 18  # 3 clusters x 6 for heading-less inputs
DEFAULT_MAP_PATH = os.environ.get("CONCEPT_MAP_PATH", "concept_map.json")

STOPWORDS = frozenset(
    """a an and are as at be been being but by can could did do does doing for
    from had has have having he her hers him his how i if in into is it its just
    may me might most must my no nor not of off on once only or our ours out over
    own shall she should so some such than that the their theirs them then there
    these they this those to too under until up upon us very was we were what
    when where which while who whom why will with would you your yours
    along also via using per within during between without""".split()
)

HEADING_RE = re.compile(r"^(#{1,4})[ \t]+(.+?)[ \t]*$", re.MULTILINE)
BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
CODE_RE = re.compile(r"`([^`\n]+)`")
LIST_ITEM_RE = re.compile(r"^[ \t]*(?:[-*+]|\d+[.)])[ \t]+(.+)$", re.MULTILINE)


# --------------------------------------------------------------------------- #
# JSON persistence
# --------------------------------------------------------------------------- #
def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _load_map(path=DEFAULT_MAP_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"concept map not found at {path!r} — run `init` first")
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _save_map_atomic(data, path=DEFAULT_MAP_PATH):
    """Write the map atomically (temp file + os.replace) so a crash never
    leaves a half-written concept_map.json."""
    target_dir = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp = tempfile.mkstemp(dir=target_dir, prefix=".concept_map.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# --------------------------------------------------------------------------- #
# Text extraction
# --------------------------------------------------------------------------- #
def _extract_pdf_text(path):
    try:
        from pypdf import PdfReader
    except ImportError:
        try:
            from PyPDF2 import PdfReader
        except ImportError:
            raise RuntimeError(
                "PDF parsing requires 'pypdf' (or 'PyPDF2'); install it with "
                "`pip install pypdf`, or pass a .md/.txt file instead."
            )
    reader = PdfReader(path)
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _extract_text(source):
    if os.path.isfile(source):
        if source.lower().endswith(".pdf"):
            text = _extract_pdf_text(source)
        else:
            with open(source, "r", encoding="utf-8", errors="replace") as fh:
                text = fh.read()
    else:
        text = source  # treat the argument itself as raw input text
    if not text or not text.strip():
        raise ValueError(f"no extractable text from {source!r}")
    return text


# --------------------------------------------------------------------------- #
# Clustering helpers
# --------------------------------------------------------------------------- #
def _tokens(text):
    return re.findall(r"[A-Za-z][A-Za-z0-9_\-]{2,}", text.lower())


def _key_terms(text, limit):
    counts = {}
    for tok in _tokens(text):
        if tok in STOPWORDS:
            continue
        counts[tok] = counts.get(tok, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [term for term, _ in ranked[:limit]]


def _split_markdown_sections(text):
    matches = list(HEADING_RE.finditer(text))
    if not matches:
        return []
    sections = []
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections.append((m.group(2).strip(), text[start:end].strip()))
    if matches[0].start() > 0 and text[: matches[0].start()].strip():
        sections.insert(0, ("Overview", text[: matches[0].start()].strip()))
    return sections


def _explicit_spans(body):
    """Bold and inline-code spans, in document order (a poor-man's glossary)."""
    spans = []
    for m in BOLD_RE.finditer(body):
        spans.append(m.group(1).strip())
    for m in CODE_RE.finditer(body):
        spans.append(m.group(1).strip())
    return spans


def _list_items(body):
    return [m.group(1).strip() for m in LIST_ITEM_RE.finditer(body)]


def _clean_name(raw):
    name = re.sub(r"[*_`#]", "", raw).strip()
    name = re.sub(r"\s+", " ", name)
    return name[:60]


def _sentences(text):
    flat = re.sub(r"\s+", " ", text)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", flat) if s.strip()]


def _extract_rubric(text, term):
    """Ground-truth sentence(s) from the source that anchor the concept."""
    sentences = _sentences(text)
    hits = [s for s in sentences if term.lower() in s.lower()]
    if hits:
        return hits[0][:400]
    for s in sentences:
        if len(s) >= 20:
            return s[:400]
    return ""


def _make_concept(concept_id, name, rubric, prereqs):
    return {
        "id": concept_id,
        "name": name,
        "state": "unexplored",
        "prereqs": prereqs,
        "rubric": rubric,
        "last_reasoning": "",
    }


def _clusters_from_sections(sections):
    clusters = []
    counter = 0
    for idx, (title, body) in enumerate(sections):
        candidates = []
        for raw in _explicit_spans(body) + _list_items(body):
            name = _clean_name(raw)
            if name and name.lower() not in STOPWORDS and len(name) >= 2:
                candidates.append(name)
        # pad with frequency-ranked terms until the cluster is well-formed
        for term in _key_terms(body, 100):
            if len(candidates) >= MAX_CONCEPTS_PER_CLUSTER:
                break
            if term not in {c.lower() for c in candidates}:
                candidates.append(term)
        if not candidates:
            continue
        candidates = candidates[:MAX_CONCEPTS_PER_CLUSTER]
        concepts = []
        for j, name in enumerate(candidates):
            counter += 1
            concepts.append(
                _make_concept(
                    f"concept_{counter}",
                    name,
                    _extract_rubric(body, name),
                    [],  # prereqs filled after flattening
                )
            )
        clusters.append(
            {
                "cluster_id": f"c{idx + 1}",
                "name": title or f"Cluster {idx + 1}",
                "concepts": concepts,
            }
        )
    return clusters


def _clusters_from_terms(text):
    terms = _key_terms(text, TOTAL_CONCEPTS_FALLBACK)
    labels = ["Foundational Concepts", "Core Mechanisms", "Applied Concepts"]
    clusters = []
    counter = 0
    for tier, label in enumerate(labels):
        chunk = terms[tier * MAX_CONCEPTS_PER_CLUSTER : (tier + 1) * MAX_CONCEPTS_PER_CLUSTER]
        if not chunk:
            break
        concepts = []
        for term in chunk:
            counter += 1
            concepts.append(
                _make_concept(
                    f"concept_{counter}", term, _extract_rubric(text, term), []
                )
            )
        clusters.append(
            {
                "cluster_id": f"c{tier + 1}",
                "name": label,
                "concepts": concepts,
            }
        )
    return clusters


def _build_clusters(text):
    sections = _split_markdown_sections(text)
    if len(sections) >= 2:
        clusters = _clusters_from_sections(sections)
    else:
        clusters = _clusters_from_terms(text)
    if not clusters:
        raise ValueError("no concepts could be extracted from the input")
    return clusters


def _link_prerequisites(clusters):
    """Linear prerequisite chain across the flattened concept order: each
    concept depends on the one before it, so `get-next-target` advances in
    prerequisite order."""
    prev_id = None
    for cluster in clusters:
        for concept in cluster["concepts"]:
            concept["prereqs"] = [prev_id] if prev_id else []
            prev_id = concept["id"]
    return clusters


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def initialize_map(source_path, map_path=DEFAULT_MAP_PATH, backend="gemini"):
    """Build concept_map.json from a lecture document.

    `backend="gemini"` (default) sends the document straight to Gemini and
    populates the map from the Structured Outputs response; `backend="local"`
    uses the deterministic pypdf/heuristic extraction below.
    """
    if backend == "gemini":
        try:
            import gemini_backend
        except ImportError:
            gemini_backend = None
        if gemini_backend is None:
            raise RuntimeError(
                "gemini backend unavailable — gemini_backend.py is missing from tools/"
            )
        return gemini_backend.build_concept_map(source_path, map_path=map_path)

    text = _extract_text(source_path)
    clusters = _link_prerequisites(_build_clusters(text))
    data = {
        "source": os.path.abspath(source_path) if os.path.isfile(source_path) else "<inline text>",
        "generated_at": _now(),
        "states": list(ALLOWED_STATES),
        "clusters": clusters,
    }
    _save_map_atomic(data, map_path)
    return data


def _find_concept(data, concept_id):
    for cluster in data["clusters"]:
        for concept in cluster["concepts"]:
            if concept["id"] == concept_id:
                return cluster, concept
    raise KeyError(f"concept {concept_id!r} not found in the map")


def update_concept(concept_id, new_state, reasoning, map_path=DEFAULT_MAP_PATH):
    if new_state not in ALLOWED_STATES:
        raise ValueError(f"state must be one of {ALLOWED_STATES}, got {new_state!r}")
    data = _load_map(map_path)
    _cluster, concept = _find_concept(data, concept_id)
    old_state = concept["state"]
    if old_state == new_state:
        raise ValueError(
            f"concept {concept_id} is already {old_state!r}; no transition to record"
        )
    if (old_state, new_state) not in FORWARD_EDGES:
        raise ValueError(
            f"invalid transition {old_state!r} -> {new_state!r}; "
            f"the progression is unexplored -> defined -> integrated"
        )
    concept["state"] = new_state
    concept["last_reasoning"] = reasoning
    _save_map_atomic(data, map_path)
    return data


def get_next_target(map_path=DEFAULT_MAP_PATH):
    data = _load_map(map_path)
    ordered = [c for cluster in data["clusters"] for c in cluster["concepts"]]
    by_id = {c["id"]: c for c in ordered}
    for concept in ordered:
        if concept["state"] == "integrated":
            continue
        prereqs = concept.get("prereqs", [])
        if all(by_id[p]["state"] == "integrated" for p in prereqs):
            return concept
    return None


def render_ascii(data):
    marker = {"unexplored": " ", "defined": ".", "integrated": "x"}
    lines = []
    for cluster in data["clusters"]:
        lines.append(f"{cluster['cluster_id']}: {cluster['name']}")
        for concept in cluster["concepts"]:
            box = "[" + marker[concept["state"]] + "]"
            prereqs = ", ".join(concept.get("prereqs", [])) or "-"
            lines.append(
                f"  {box} {concept['id']:<12} {concept['name']:<24} "
                f"{concept['state']:<11} prereqs: {prereqs}"
            )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="concept_manager",
        description="Manage the Socratic-defense concept_map.json checklist.",
    )
    parser.add_argument("--map", default=DEFAULT_MAP_PATH, help="path to concept_map.json")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="ingest a lecture PDF/Markdown and build the map")
    p_init.add_argument("source", help="path to a .pdf/.md/.txt file, or raw text")
    p_init.add_argument(
        "--backend",
        choices=("gemini", "local"),
        default="gemini",
        help="extraction backend: 'gemini' (default, native Gemini structured output) "
        "or 'local' (deterministic pypdf/heuristic)",
    )

    p_update = sub.add_parser("update", help="advance one concept's state")
    p_update.add_argument("concept_id")
    p_update.add_argument("new_state", choices=ALLOWED_STATES)
    p_update.add_argument(
        "--reasoning", required=True, help="why the student earned this transition"
    )

    sub.add_parser("get-next-target", help="print the next concept whose prereqs are met")

    args = parser.parse_args(argv)

    if args.cmd == "init":
        data = initialize_map(args.source, map_path=args.map, backend=args.backend)
        n = sum(len(c["concepts"]) for c in data["clusters"])
        print(f"initialized {args.map}: {len(data['clusters'])} clusters, {n} concepts")
    elif args.cmd == "update":
        try:
            data = update_concept(
                args.concept_id, args.new_state, args.reasoning, map_path=args.map
            )
        except (ValueError, KeyError, FileNotFoundError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(render_ascii(data))
    elif args.cmd == "get-next-target":
        try:
            target = get_next_target(map_path=args.map)
        except FileNotFoundError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        if target is None:
            print("all concepts are integrated — the defense is complete")
        else:
            cluster = next(
                c for c in _load_map(args.map)["clusters"]
                if any(x["id"] == target["id"] for x in c["concepts"])
            )
            print(
                f"next target: {target['id']} ({target['name']}) "
                f"[{cluster['cluster_id']}: {cluster['name']}] — state {target['state']}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
