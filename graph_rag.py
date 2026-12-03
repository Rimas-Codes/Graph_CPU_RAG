# -*- coding: utf-8 -*-
"""
GraphRAG over a folder of PDFs (standalone - no other project files needed)
===========================================================================

Includes the base RAG parts: PDF finding/extraction/chunking, MiniLM embeddings,
the FAISS chunk index, JSON payload saving and the Groq call.

Adds
----
Indexing phase
  1. Group consecutive chunks (same PDF) into "extraction units"
  2. LLM extracts entities + relations (triples) per unit   -> CACHED to disk
  3. Entity resolution (normalise names, merge near-duplicates via embeddings)
  4. Build a networkx graph (nodes keep the chunk ids they came from)
  5. Louvain community detection
  6. LLM summarises each community                          -> CACHED to disk

Query phase
  LOCAL  search: entity seeds -> k-hop expansion -> graph facts + linked chunks
                 (blended with plain vector retrieval)
  GLOBAL search: rank community summaries -> map (key points) -> reduce (answer)
  AUTO   mode picks one with a simple heuristic; you can always force it.

Install
-------
    pip install sentence-transformers faiss-cpu pypdf numpy requests networkx

Usage
-----
    export GROQ_API_KEY="gsk_..."

    python graph_rag.py --folder "/path/to/pdfs"                  # interactive
    python graph_rag.py --folder "/path/to/pdfs" -q "How are A and B related?"
    python graph_rag.py --folder "/path/to/pdfs" -q "Main themes?" --mode global

    # interactive shortcuts:  /l <question>  local   /g <question>  global
    #                         /stats  show graph + communities    quit

In Colab / Jupyter:
    from graph_rag import build_graph_kb, ask_graph
    gkb = build_graph_kb("/content/my_pdfs")
    ask_graph(gkb, "What are the main themes?")          # auto -> global
    ask_graph(gkb, "How does X relate to Y?", mode="local")
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import faiss
import networkx as nx
import numpy as np
import requests

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Base RAG settings (this file is standalone)
# ---------------------------------------------------------------------------
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "openai/gpt-oss-120b"     # change to any model on your Groq account

CHUNK_SIZE = 200       # words per chunk
CHUNK_OVERLAP = 40     # words shared between consecutive chunks
TOP_K = 5              # chunks retrieved per question (vector part of local search)
PAYLOAD_DIR = "groq_payloads"   # every JSON request is saved here


# ---------------------------------------------------------------------------
# Base RAG: PDFs -> text -> chunks -> embeddings -> FAISS
# ---------------------------------------------------------------------------
def find_pdfs(folder: str) -> list[Path]:
    root = Path(folder).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Folder not found: {root}")
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")


def extract_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """Return [(page_number, text), ...] for one PDF. Skips empty pages."""
    reader = PdfReader(str(pdf_path))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception:
            raise RuntimeError("PDF is password-protected")
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((i, text))
    return pages


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    words = text.split()
    chunks, start = [], 0
    step = max(1, chunk_size - overlap)
    while start < len(words):
        chunks.append(" ".join(words[start:start + chunk_size]))
        if start + chunk_size >= len(words):
            break
        start += step
    return chunks


@dataclass
class KnowledgeBase:
    chunks: list[dict]               # each: {"text", "source", "page"}
    index: faiss.IndexFlatIP
    embed_model: SentenceTransformer


def build_knowledge_base(folder: str) -> KnowledgeBase:
    pdfs = find_pdfs(folder)
    if not pdfs:
        raise FileNotFoundError(f"No PDF files found in '{folder}' or its subfolders.")
    print(f"📂 Found {len(pdfs)} PDF file(s)")

    root = Path(folder).expanduser().resolve()
    chunks: list[dict] = []
    skipped: list[tuple[str, str]] = []

    for pdf in pdfs:
        rel = str(pdf.relative_to(root))
        try:
            pages = extract_pages(pdf)
        except Exception as e:
            skipped.append((rel, str(e)))
            continue
        if not pages:
            skipped.append((rel, "no extractable text (scanned image? needs OCR)"))
            continue
        n_before = len(chunks)
        for page_no, text in pages:
            for c in chunk_text(text):
                chunks.append({"text": c, "source": rel, "page": page_no})
        print(f"  ✓ {rel}  ({len(pages)} pages, {len(chunks) - n_before} chunks)")

    for rel, reason in skipped:
        print(f"  ✗ skipped {rel}: {reason}")
    if not chunks:
        raise RuntimeError("No text could be extracted from any PDF.")
    print(f"✂️  Total chunks: {len(chunks)}")

    print("⏳ Loading embedding model...")
    embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    print("🔢 Embedding chunks...")
    emb = embed_model.encode([c["text"] for c in chunks], show_progress_bar=True, batch_size=64)
    emb = np.array(emb, dtype="float32")
    faiss.normalize_L2(emb)             # inner product == cosine similarity

    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    print(f"✅ FAISS index ready ({index.ntotal} vectors)\n")
    return KnowledgeBase(chunks=chunks, index=index, embed_model=embed_model)


# ---------------------------------------------------------------------------
# Base RAG: API key, saved JSON payloads, Groq call
# ---------------------------------------------------------------------------
def get_api_key() -> str:
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        key = input("Enter your Groq API key: ").strip()
        os.environ["GROQ_API_KEY"] = key
    return key


def save_payload(payload: dict) -> str:
    os.makedirs(PAYLOAD_DIR, exist_ok=True)
    path = os.path.join(PAYLOAD_DIR, f"payload_{datetime.now():%Y%m%d_%H%M%S_%f}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return path


def call_groq(payload_path: str, retries: int = 3) -> str:
    """Load the saved JSON file and POST it to Groq."""
    with open(payload_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    headers = {"Authorization": f"Bearer {get_api_key()}", "Content-Type": "application/json"}
    for attempt in range(1, retries + 1):
        resp = requests.post(GROQ_URL, headers=headers, json=payload, timeout=60)
        if resp.status_code == 200:
            return resp.json()["choices"][0]["message"]["content"].strip()
        if resp.status_code == 429 and attempt < retries:
            wait = float(resp.headers.get("retry-after", 2 ** attempt))
            print(f"  ⏳ Rate limited, retrying in {wait:.0f}s...")
            time.sleep(wait)
            continue
        raise RuntimeError(f"Groq API error {resp.status_code}: {resp.text}")
    raise RuntimeError("Groq API: retries exhausted")

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
CACHE_DIR = "graphrag_cache"
PROMPT_VERSION = "v1"            # bump to invalidate cached triples/summaries
GROUP_SIZE = 3                   # chunks per extraction call (fewer calls = cheaper)
ENTITY_MERGE_THRESHOLD = 0.90    # cosine similarity for merging entity names
MIN_COMMUNITY_SIZE = 3           # ignore tiny communities
LOUVAIN_RESOLUTION = 1.0         # higher -> more, smaller communities
EXTRACT_MAX_TOKENS = 3000        # reasoning models spend tokens "thinking" too
CALL_SLEEP = 0.0                 # seconds to pause after each LLM call (rate limits)

# local search
LOCAL_ENTITY_SEEDS = 6
LOCAL_HOPS = 1
LOCAL_MAX_NEIGHBORS = 12         # cap per node so hubs don't flood the context
LOCAL_MAX_CHUNKS = 6
LOCAL_MAX_FACTS = 40

# global search
GLOBAL_TOP_COMMUNITIES = 5
GLOBAL_MAX_POINTS = 20

IDK = "I don't know based on the available information."


# ---------------------------------------------------------------------------
# LLM helper (Groq, same endpoint and key handling as call_groq below)
# ---------------------------------------------------------------------------
def groq_chat(messages: list[dict], max_tokens: int = 2000, json_mode: bool = False,
              retries: int = 4) -> str:
    model = GROQ_MODEL
    payload = {"model": model, "messages": messages,
               "temperature": 0, "max_tokens": max_tokens}
    if "gpt-oss" in model:
        payload["reasoning_effort"] = "low"     # extraction doesn't need deep reasoning
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    headers = {"Authorization": f"Bearer {get_api_key()}",
               "Content-Type": "application/json"}

    for attempt in range(1, retries + 1):
        resp = requests.post(GROQ_URL, headers=headers, json=payload, timeout=90)
        if resp.status_code == 200:
            if CALL_SLEEP:
                time.sleep(CALL_SLEEP)
            return (resp.json()["choices"][0]["message"].get("content") or "").strip()
        if resp.status_code == 400 and "response_format" in payload:
            payload.pop("response_format")      # model doesn't support JSON mode
            continue
        if resp.status_code in (429, 500, 502, 503) and attempt < retries:
            try:
                wait = float(resp.headers.get("retry-after", 2 ** attempt))
            except ValueError:
                wait = 2 ** attempt
            print(f"  ⏳ API {resp.status_code}, retrying in {wait:.0f}s...")
            time.sleep(wait)
            continue
        raise RuntimeError(f"Groq API error {resp.status_code}: {resp.text}")
    raise RuntimeError("Groq API: retries exhausted")


def parse_json(text: str):
    """Tolerant JSON parser: strips code fences, falls back to the outermost {...}."""
    if not text:
        return None
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    s, e = t.find("{"), t.rfind("}")
    if s != -1 and e > s:
        try:
            return json.loads(t[s:e + 1])
        except json.JSONDecodeError:
            return None
    return None


# ---------------------------------------------------------------------------
# Disk cache (append-only JSONL -> safe to Ctrl+C and resume)
# ---------------------------------------------------------------------------
class JsonlCache:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data: dict = {}
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue                 # half-written last line
                    self.data[rec["key"]] = rec["value"]

    def get(self, key: str):
        return self.data.get(key)

    def set(self, key: str, value) -> None:
        self.data[key] = value
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")


def cache_key(*parts: str) -> str:
    return hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Indexing 1 — extraction units + triple extraction (cached)
# ---------------------------------------------------------------------------
EXTRACT_SYSTEM = """You build a knowledge graph from a passage of text.
Return ONLY a JSON object with this shape:
{"entities":[{"name":"...","type":"..."}],
 "relations":[{"source":"...","relation":"...","target":"..."}]}

Rules:
- Entities are specific, meaningful things: people, organisations, methods/algorithms,
  models, datasets, metrics, concepts, tools, places, chemicals, etc.
  Skip generic words ("the paper", "results", "we").
- Use the most complete common name, never a pronoun. If the text defines an
  abbreviation, use the full name.
- "relation" is a short lowercase verb phrase ("is trained on", "improves", "is part of").
- "source" and "target" must be names that appear in your entities list.
- Only state relations supported by the passage. No outside knowledge.
- At most 15 entities and 20 relations. If nothing qualifies, return
  {"entities":[],"relations":[]}."""


def make_units(chunks: list[dict], group_size: int) -> list[dict]:
    """Group consecutive chunks from the same PDF -> fewer LLM calls."""
    groups: list[list[int]] = []
    cur: list[int] = []
    cur_src = None
    for cid, c in enumerate(chunks):
        if cur and (c["source"] != cur_src or len(cur) >= group_size):
            groups.append(cur)
            cur = []
        cur.append(cid)
        cur_src = c["source"]
    if cur:
        groups.append(cur)
    return [{"chunk_ids": ids, "text": "\n".join(chunks[i]["text"] for i in ids)}
            for ids in groups]


def clean_extraction(obj) -> dict:
    ents, rels = [], []
    if not isinstance(obj, dict):
        return {"entities": [], "relations": []}
    for e in obj.get("entities") or []:
        if isinstance(e, dict) and isinstance(e.get("name"), str) and e["name"].strip():
            ents.append({"name": e["name"].strip(), "type": str(e.get("type") or "").strip()})
        elif isinstance(e, str) and e.strip():
            ents.append({"name": e.strip(), "type": ""})
    for r in obj.get("relations") or []:
        if isinstance(r, dict) and all(isinstance(r.get(k), str) and r[k].strip()
                                       for k in ("source", "relation", "target")):
            rels.append({k: r[k].strip() for k in ("source", "relation", "target")})
    return {"entities": ents, "relations": rels}


def extract_unit(text: str) -> dict | None:
    """One LLM call (with one re-try on bad JSON). None = failed, so it is NOT cached."""
    for _ in range(2):
        try:
            out = groq_chat(
                [{"role": "system", "content": EXTRACT_SYSTEM},
                 {"role": "user", "content": text}],
                max_tokens=EXTRACT_MAX_TOKENS, json_mode=True)
        except RuntimeError as e:
            print(f"  ⚠️ extraction call failed: {e}")
            return None
        obj = parse_json(out)
        if obj is not None:
            return clean_extraction(obj)
    return None


def extract_all(units: list[dict], cache: JsonlCache) -> list[dict]:
    keys = [cache_key(GROQ_MODEL, PROMPT_VERSION, "triples", u["text"]) for u in units]
    todo = sum(1 for k in keys if cache.get(k) is None)
    print(f"🧩 {len(units)} extraction units ({len(units) - todo} cached, {todo} to extract)")

    results, done, failed = [], 0, 0
    for u, key in zip(units, keys):
        val = cache.get(key)
        if val is None:
            val = extract_unit(u["text"])
            if val is None:
                failed += 1
                results.append({"entities": [], "relations": []})
                continue
            cache.set(key, val)
            done += 1
            if done % 10 == 0 or done == todo:
                print(f"  extracted {done}/{todo}")
        results.append(val)
    if failed:
        print(f"  ⚠️ {failed} unit(s) failed - re-run to retry them (successes are cached)")
    return results


# ---------------------------------------------------------------------------
# Indexing 2 — entity resolution + graph construction
# ---------------------------------------------------------------------------
def norm_name(s: str) -> str:
    s = re.sub(r"\s+", " ", s.strip().lower())
    s = re.sub(r"^(the|a|an)\s+", "", s)
    return s.strip(" .,;:\"'")


def embed(model, texts, batch_size: int = 64) -> np.ndarray:
    emb = np.array(model.encode(list(texts), batch_size=batch_size,
                                show_progress_bar=False), dtype="float32")
    faiss.normalize_L2(emb)
    return emb


def resolve_entities(embed_model, mentions: Counter, threshold: float) -> dict[str, str]:
    """Map every normalised name -> canonical name (merge near-duplicates).

    Merging is transitive (union-find), so keep the threshold high. Names whose
    digits differ ("gpt-3" vs "gpt-4") are never merged.
    """
    names = sorted(mentions)
    if not names:
        return {}
    emb = embed(embed_model, names)
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    sims, nbrs = index.search(emb, min(8, len(names)))

    parent = list(range(len(names)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    digits = [frozenset(re.findall(r"\d+", n)) for n in names]
    for i in range(len(names)):
        for s, j in zip(sims[i], nbrs[i]):
            if j == i or s < threshold or digits[i] != digits[j]:
                continue
            ri, rj = find(i), find(int(j))
            if ri != rj:
                parent[rj] = ri

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(len(names)):
        groups[find(i)].append(i)

    mapping = {}
    for members in groups.values():
        canon = max(members, key=lambda i: (mentions[names[i]], -len(names[i])))
        for i in members:
            mapping[names[i]] = names[canon]
    return mapping


def build_graph(units: list[dict], extractions: list[dict], embed_model,
                threshold: float = ENTITY_MERGE_THRESHOLD) -> nx.Graph:
    mentions: Counter = Counter()
    for ex in extractions:
        for e in ex["entities"]:
            mentions[norm_name(e["name"])] += 1
        for r in ex["relations"]:
            mentions[norm_name(r["source"])] += 1
            mentions[norm_name(r["target"])] += 1
    mentions.pop("", None)
    mapping = resolve_entities(embed_model, mentions, threshold)
    print(f"🔗 Entity resolution: {len(mentions)} names -> {len(set(mapping.values()))} entities")

    G = nx.Graph()
    types: dict[str, Counter] = defaultdict(Counter)

    def touch(n: str, cids: set[int]) -> None:
        if n not in G:
            G.add_node(n, chunks=set(), type="")
        G.nodes[n]["chunks"].update(cids)

    for unit, ex in zip(units, extractions):
        cids = set(unit["chunk_ids"])
        for e in ex["entities"]:
            n = mapping.get(norm_name(e["name"]))
            if n:
                touch(n, cids)
                if e["type"]:
                    types[n][e["type"].lower()] += 1
        for r in ex["relations"]:
            s = mapping.get(norm_name(r["source"]))
            t = mapping.get(norm_name(r["target"]))
            if not s or not t or s == t:
                continue
            touch(s, cids)
            touch(t, cids)
            rel = {"source": s, "relation": r["relation"].lower(), "target": t}
            if G.has_edge(s, t):
                rels = G[s][t]["rels"]
                if rel not in rels:
                    rels.append(rel)
                G[s][t]["weight"] = len(rels)
            else:
                G.add_edge(s, t, rels=[rel], weight=1)

    for n, cnt in types.items():
        G.nodes[n]["type"] = cnt.most_common(1)[0][0]
    return G


# ---------------------------------------------------------------------------
# Indexing 3 — communities + summaries (cached)
# ---------------------------------------------------------------------------
def fmt_fact(r: dict) -> str:
    return f"{r['source']} --[{r['relation']}]--> {r['target']}"


def detect_communities(G: nx.Graph, resolution: float = LOUVAIN_RESOLUTION) -> list[list[str]]:
    if G.number_of_edges() == 0:
        return []
    comms = nx.community.louvain_communities(G, weight="weight",
                                             resolution=resolution, seed=42)
    comms = [sorted(c) for c in comms if len(c) >= MIN_COMMUNITY_SIZE]
    comms.sort(key=len, reverse=True)
    return comms


def community_facts(G: nx.Graph, nodes: list[str], max_facts: int = 60) -> list[str]:
    sub = G.subgraph(nodes)
    edges = sorted(sub.edges(data=True), key=lambda e: -e[2]["weight"])
    return [fmt_fact(r) for _, _, d in edges for r in d["rels"]][:max_facts]


COMMUNITY_SYSTEM = (
    "You write short reports about one cluster of a knowledge graph built from documents. "
    "Given the entities and relationships, write 3-5 sentences describing the cluster's "
    "theme, the key entities and how they relate. Use only the information given. "
    "Plain prose, no bullet points, no preamble."
)


def summarize_communities(G: nx.Graph, comms: list[list[str]], chunks: list[dict],
                          cache: JsonlCache) -> list[dict]:
    out = []
    print(f"🏘️  Summarising {len(comms)} communities...")
    for i, nodes in enumerate(comms, start=1):
        facts = community_facts(G, nodes)
        top = sorted(nodes, key=lambda n: -G.degree(n))[:40]
        key = cache_key(GROQ_MODEL, PROMPT_VERSION, "community",
                        "|".join(nodes), "|".join(facts))
        summary = cache.get(key)
        if summary is None:
            prompt = ("Entities: " + ", ".join(top) + "\n\nRelationships:\n" + "\n".join(facts))
            try:
                summary = groq_chat([{"role": "system", "content": COMMUNITY_SYSTEM},
                                     {"role": "user", "content": prompt}], max_tokens=1500)
            except RuntimeError as e:
                print(f"  ⚠️ community {i} summary failed: {e}")
                summary = ""
            if summary:
                cache.set(key, summary)
            else:                                    # cheap fallback, not cached
                summary = "Key entities: " + ", ".join(top[:15]) + ". " + " ".join(facts[:8])
        sources = sorted({chunks[c]["source"] for n in nodes for c in G.nodes[n]["chunks"]})
        out.append({"id": i, "nodes": nodes, "title": ", ".join(top[:3]),
                    "summary": summary, "sources": sources})
    return out


# ---------------------------------------------------------------------------
# GraphKB + build
# ---------------------------------------------------------------------------
@dataclass
class GraphKB:
    kb: KnowledgeBase
    G: nx.Graph
    node_names: list[str]
    node_index: faiss.IndexFlatIP
    communities: list[dict]
    comm_emb: np.ndarray | None


def export_graph_json(G: nx.Graph, communities: list[dict], path: Path) -> None:
    """Plain JSON (nodes, edges, community) - handy for D3 / vis.js visualisations."""
    comm_of = {n: c["id"] for c in communities for n in c["nodes"]}
    data = {
        "nodes": [{"id": n, "type": d["type"], "degree": G.degree(n),
                   "community": comm_of.get(n)} for n, d in G.nodes(data=True)],
        "edges": [{"source": u, "target": v, "weight": d["weight"],
                   "relations": [r["relation"] for r in d["rels"]]}
                  for u, v, d in G.edges(data=True)],
    }
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")


def build_graph_kb(folder: str, group_size: int = GROUP_SIZE, cache_dir: str = CACHE_DIR,
                   merge_threshold: float = ENTITY_MERGE_THRESHOLD) -> GraphKB:
    kb = build_knowledge_base(folder)               # PDFs -> chunks -> embeddings -> FAISS
    cache_dir_p = Path(cache_dir)
    triple_cache = JsonlCache(cache_dir_p / "triples.jsonl")
    summary_cache = JsonlCache(cache_dir_p / "community_summaries.jsonl")

    units = make_units(kb.chunks, group_size)
    extractions = extract_all(units, triple_cache)
    G = build_graph(units, extractions, kb.embed_model, merge_threshold)
    if G.number_of_nodes() == 0:
        raise RuntimeError("No entities were extracted - check the API key/model and re-run.")
    print(f"🕸️  Graph: {G.number_of_nodes()} entities, {G.number_of_edges()} relationships")

    comms = detect_communities(G)
    communities = summarize_communities(G, comms, kb.chunks, summary_cache)

    node_names = list(G.nodes)
    node_emb = embed(kb.embed_model, node_names)
    node_index = faiss.IndexFlatIP(node_emb.shape[1])
    node_index.add(node_emb)
    comm_emb = embed(kb.embed_model, [c["summary"] for c in communities]) if communities else None

    export_graph_json(G, communities, cache_dir_p / "graph.json")
    print(f"✅ GraphRAG ready ({len(communities)} communities). Graph JSON: "
          f"{cache_dir_p / 'graph.json'}\n")
    return GraphKB(kb, G, node_names, node_index, communities, comm_emb)


# ---------------------------------------------------------------------------
# LOCAL search
# ---------------------------------------------------------------------------
def expand(G: nx.Graph, seeds: list[str], hops: int) -> dict[str, int]:
    dist = {s: 0 for s in seeds}
    frontier = list(seeds)
    for h in range(1, hops + 1):
        nxt = []
        for n in frontier:
            nbrs = sorted(G[n], key=lambda m: -G[n][m]["weight"])[:LOCAL_MAX_NEIGHBORS]
            for m in nbrs:
                if m not in dist:
                    dist[m] = h
                    nxt.append(m)
        frontier = nxt
    return dist


def local_retrieve(gkb: GraphKB, query: str, hops: int = LOCAL_HOPS) -> dict:
    kb, G = gkb.kb, gkb.G
    q = embed(kb.embed_model, [query])

    # 1) entity seeds: vector match + names literally mentioned in the question
    k = min(LOCAL_ENTITY_SEEDS, len(gkb.node_names))
    scores, idxs = gkb.node_index.search(q, k)
    seeds = [gkb.node_names[i] for s, i in zip(scores[0], idxs[0]) if s >= 0.25]
    ql = query.lower()
    literal = sorted((n for n in gkb.node_names if len(n) >= 3 and n in ql), key=len, reverse=True)
    for n in literal[:5]:
        if n not in seeds:
            seeds.append(n)

    # 2) k-hop expansion
    dist = expand(G, seeds, hops) if seeds else {}

    # 3) graph facts (closest to the seeds first, then strongest edges)
    edges = sorted(G.subgraph(dist).edges(data=True),
                   key=lambda e: (min(dist[e[0]], dist[e[1]]), -e[2]["weight"]))
    facts = [fmt_fact(r) for _, _, d in edges for r in d["rels"]][:LOCAL_MAX_FACTS]

    # 4) chunk scoring = graph proximity + vector similarity
    graph_score: Counter = Counter()
    for n, d in dist.items():
        for c in G.nodes[n]["chunks"]:
            graph_score[c] += 1.0 / (1 + d)
    gmax = max(graph_score.values(), default=1.0)

    vec_scores, vec_idxs = kb.index.search(q, min(TOP_K, kb.index.ntotal))
    vec_score = {int(i): float(s) for s, i in zip(vec_scores[0], vec_idxs[0])}

    cand = set(graph_score) | set(vec_score)
    ranked = sorted(cand, key=lambda c: -(graph_score[c] / gmax + 2 * vec_score.get(c, 0.0)))
    chunks = []
    for c in ranked[:LOCAL_MAX_CHUNKS]:
        ch = kb.chunks[c]
        chunks.append({"text": ch["text"], "source": ch["source"], "page": ch["page"],
                       "score": graph_score[c] / gmax + 2 * vec_score.get(c, 0.0)})
    return {"seeds": seeds, "facts": facts, "chunks": chunks}


LOCAL_SYSTEM = (
    "You are a careful research assistant. Answer the user's question using ONLY the "
    "numbered context passages and the graph facts provided. Cite the passages you use "
    "like [1], [2]. Graph facts are automatically extracted relationship hints: use them "
    "to connect ideas across passages, but rely on the passages for specifics and do not "
    "cite graph facts. If the answer is not in the context, reply exactly: "
    f"\"{IDK}\""
)


def local_search(gkb: GraphKB, question: str, hops: int = LOCAL_HOPS) -> str:
    ctx = local_retrieve(gkb, question, hops)
    print(f"🎯 Entity seeds: {', '.join(ctx['seeds']) or '(none - vector retrieval only)'}")
    print(f"🕸️  {len(ctx['facts'])} graph facts")
    print("📄 Passages:")
    for i, r in enumerate(ctx["chunks"], start=1):
        print(f"  [{i}] score={r['score']:.3f}  {r['source']} (p.{r['page']})")

    passages = "\n\n".join(f"[{i}] (source: {r['source']}, page {r['page']})\n{r['text']}"
                           for i, r in enumerate(ctx["chunks"], start=1))
    facts = "\n".join(ctx["facts"]) or "(none)"
    user_prompt = (f"Graph facts:\n{facts}\n\nContext passages:\n{passages}\n\n"
                   f"Question: {question}\n\nAnswer:")
    payload = {"model": GROQ_MODEL,
               "messages": [{"role": "system", "content": LOCAL_SYSTEM},
                            {"role": "user", "content": user_prompt}],
               "temperature": 0.1, "max_tokens": 2500}
    path = save_payload(payload)
    print(f"💾 Request JSON saved: {path}")
    return call_groq(path)


# ---------------------------------------------------------------------------
# GLOBAL search (map-reduce over community summaries)
# ---------------------------------------------------------------------------
MAP_SYSTEM = (
    "You are given a summary of one cluster of a document knowledge graph and a question. "
    "Extract the points from the summary that help answer the question. Return ONLY JSON: "
    '{"points":[{"description":"...","score":0}]} where score (0-100) says how useful the '
    'point is for the question. If the summary is irrelevant return {"points":[]}.'
)

GLOBAL_SYSTEM = (
    "You are a careful research assistant. Answer the user's question by synthesising ONLY "
    "the key points provided, which come from clusters of a document collection. Cite the "
    "clusters you use like [C1], [C3]. Give a well-organised answer that covers the "
    "different themes. If the points do not answer the question, reply exactly: "
    f"\"{IDK}\""
)


def global_search(gkb: GraphKB, question: str, top_m: int = GLOBAL_TOP_COMMUNITIES) -> str:
    if not gkb.communities:
        print("ℹ️  No communities available (graph too small) -> using local search.")
        return local_search(gkb, question)

    q = embed(gkb.kb.embed_model, [question])
    sims = (gkb.comm_emb @ q.T).ravel()
    order = np.argsort(-sims)[:top_m]
    print("🏘️  Communities consulted:")
    for r in order:
        c = gkb.communities[int(r)]
        print(f"  [C{c['id']}] sim={sims[r]:.3f}  {c['title']}  ({len(c['nodes'])} entities)")

    points = []
    for r in order:                                          # MAP
        c = gkb.communities[int(r)]
        out = groq_chat([{"role": "system", "content": MAP_SYSTEM},
                         {"role": "user",
                          "content": f"Question: {question}\n\nCluster summary:\n{c['summary']}"}],
                        max_tokens=1500, json_mode=True)
        obj = parse_json(out) or {}
        for p in obj.get("points", []) or []:
            try:
                score = float(p.get("score", 0))
                desc = str(p.get("description", "")).strip()
            except (AttributeError, TypeError, ValueError):
                continue
            if desc and score >= 20:
                points.append({"cid": c["id"], "sources": c["sources"],
                               "score": score, "text": desc})

    if not points:
        print("ℹ️  No relevant community points -> falling back to local search.")
        return local_search(gkb, question)

    points.sort(key=lambda p: -p["score"])                   # REDUCE
    points = points[:GLOBAL_MAX_POINTS]
    ctx = "\n\n".join(f"[C{p['cid']}] (files: {', '.join(p['sources'][:4])})\n{p['text']}"
                      for p in points)
    payload = {"model": GROQ_MODEL,
               "messages": [{"role": "system", "content": GLOBAL_SYSTEM},
                            {"role": "user",
                             "content": f"Key points:\n{ctx}\n\nQuestion: {question}\n\nAnswer:"}],
               "temperature": 0.1, "max_tokens": 2500}
    path = save_payload(payload)
    print(f"💾 Request JSON saved: {path}")
    return call_groq(path)


# ---------------------------------------------------------------------------
# Router + full pipeline
# ---------------------------------------------------------------------------
GLOBAL_HINTS = re.compile(
    r"\b(main|key|major|overall|overview|themes?|topics?|summari[sz]e|summary|across|"
    r"trends?|corpus|collection|all (the )?(documents|papers|files|pdfs))\b", re.I)


def choose_mode(question: str) -> str:
    return "global" if GLOBAL_HINTS.search(question) else "local"


def ask_graph(gkb: GraphKB, question: str, mode: str = "auto") -> str:
    if mode == "auto":
        mode = choose_mode(question)
    print("=" * 70)
    print(f"❓ {question}   [{mode.upper()} search]")
    answer = global_search(gkb, question) if mode == "global" else local_search(gkb, question)
    print(f"\n🤖 Answer:\n{answer}")
    print("=" * 70 + "\n")
    return answer


def print_stats(gkb: GraphKB) -> None:
    G = gkb.G
    print(f"\nEntities: {G.number_of_nodes()}   Relationships: {G.number_of_edges()}   "
          f"Communities: {len(gkb.communities)}")
    print("Top entities by degree:")
    for n, d in sorted(G.degree, key=lambda x: -x[1])[:10]:
        print(f"  {n}  ({d} links, type={G.nodes[n]['type'] or '?'})")
    print("Communities:")
    for c in gkb.communities[:10]:
        print(f"  [C{c['id']}] {c['title']}  ({len(c['nodes'])} entities, {len(c['sources'])} files)")
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    global CALL_SLEEP
    ap = argparse.ArgumentParser(description="GraphRAG over a folder of PDFs (Groq)")
    ap.add_argument("--folder", default=r"C:\Users\rimas\Desktop\rag_test", help="PDF folder")
    ap.add_argument("-q", "--question", help="one-shot question (otherwise interactive)")
    ap.add_argument("--mode", choices=["auto", "local", "global"], default="auto")
    ap.add_argument("--group-size", type=int, default=GROUP_SIZE,
                    help="chunks per extraction call (default %(default)s)")
    ap.add_argument("--cache-dir", default=CACHE_DIR)
    ap.add_argument("--merge-threshold", type=float, default=ENTITY_MERGE_THRESHOLD)
    ap.add_argument("--sleep", type=float, default=0.0,
                    help="seconds to pause after each LLM call (rate limits)")
    args = ap.parse_args()
    CALL_SLEEP = args.sleep

    get_api_key()
    gkb = build_graph_kb(args.folder, args.group_size, args.cache_dir, args.merge_threshold)

    if args.question:
        ask_graph(gkb, args.question, args.mode)
        return

    print("Ask a question. /l = local, /g = global, /stats, or 'quit'.")
    while True:
        q = input("\n> ").strip()
        if q.lower() in {"quit", "exit", "q"}:
            break
        if not q:
            continue
        if q == "/stats":
            print_stats(gkb)
        elif q.startswith("/l "):
            ask_graph(gkb, q[3:].strip(), "local")
        elif q.startswith("/g "):
            ask_graph(gkb, q[3:].strip(), "global")
        else:
            ask_graph(gkb, q, args.mode)


if __name__ == "__main__":
    main()