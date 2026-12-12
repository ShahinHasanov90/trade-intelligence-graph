"""Reproducible performance benchmark for trade-intelligence-graph.

Generates deterministic synthetic declarations (fixed seed), builds the graph
with ``TradeGraphBuilder`` and times:

* graph construction (``add_declarations`` + ``build``)
* Louvain community detection (``CommunityDetector.detect_louvain``)
* PageRank (``CentralityAnalyzer.compute_pagerank``, 100 iterations max)
* bounded cycle detection (``FraudRingDetector.find_circular_trade``)
* risk propagation (``RiskPropagator.propagate_from_node``, max_depth=4)
* GraphQL ``neighbors`` and ``shortestPath`` queries, measured IN-PROCESS
  with FastAPI's TestClient against the synthetic graph (no network hop)

Usage::

    PYTHONPATH=src python benchmarks/bench_graph.py \
        --construction-sizes 1000 2000 5000 --declarations 10000 --runs 5

Graph construction is timed separately for each size in
``--construction-sizes``; the analysis and GraphQL timings use one graph built
from ``--declarations`` declarations.
"""

from __future__ import annotations

import argparse
import logging
import platform
import random
import statistics
import time
from typing import Any, Callable

import networkx as nx
import numpy as np
import structlog

SEED = 42
COUNTRIES = ["US", "GB", "DE", "FR", "CN", "VN", "IN", "TR", "AZ", "GE",
             "KZ", "RU", "AE", "IT", "NL", "PL", "UZ", "IR", "JP", "KR"]


def make_declarations(n: int, seed: int = SEED) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    n_imp, n_exp = max(5, n // 10), max(3, n // 20)
    n_hs, n_agents = 1000, 200
    decls = []
    for i in range(n):
        imp = rng.randrange(n_imp)
        exp = rng.randrange(n_exp)
        origin, dest = rng.sample(COUNTRIES, 2)
        decls.append({
            "declaration_id": f"DEC-{i:07d}",
            "importer": {
                "tax_id": f"IMP{imp:06d}",
                "name": f"Importer {imp}",
                "country": dest,
                "address": f"{imp // 2} Trade Street, Block {imp % 7}",
            },
            "exporter": {
                "tax_id": f"EXP{exp:06d}",
                "name": f"Exporter {exp}",
                "country": origin,
            },
            "commodity": {"hs_code": f"{rng.randrange(1, 98):02d}{rng.randrange(n_hs // 97 + 1):02d}.{rng.randrange(100):02d}",
                          "description": "synthetic"},
            "route": {"origin": origin, "destination": dest, "transit": []},
            "agent": {"license_id": f"BRK-{rng.randrange(n_agents):04d}", "name": "Broker"},
            "phone": f"+99450{imp // 2:07d}",
            "value": round(rng.lognormvariate(10, 1.2), 2),
            "weight": round(rng.lognormvariate(6, 1.0), 1),
            "date": f"2025-{rng.randrange(1, 13):02d}-{rng.randrange(1, 29):02d}",
        })
    return decls


def timed(fn: Callable[[], Any], runs: int) -> tuple[list[float], Any]:
    times, out = [], None
    for _ in range(runs):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return times, out


def fmt(times: list[float]) -> str:
    return f"median {statistics.median(times):.3f}s (min {min(times):.3f}, max {max(times):.3f})"


def pct(values: list[float], q: float) -> float:
    return float(np.percentile(values, q))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--construction-sizes", type=int, nargs="+", default=[1000, 2000, 5000])
    ap.add_argument("--declarations", type=int, default=10_000)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--queries", type=int, default=500, help="GraphQL requests per query type")
    args = ap.parse_args()

    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.ERROR))
    logging.disable(logging.WARNING)

    from graph_intel.analysis.centrality import CentralityAnalyzer
    from graph_intel.analysis.community import CommunityDetector
    from graph_intel.analysis.propagation import RiskPropagator
    from graph_intel.detection.rings import FraudRingDetector
    from graph_intel.graph.builder import TradeGraphBuilder

    print(f"python {platform.python_version()}, networkx {nx.__version__}, runs={args.runs}")

    def build(decls: list[dict[str, Any]]) -> nx.MultiDiGraph:
        b = TradeGraphBuilder()
        b.add_declarations(decls)
        return b.build()

    for n in args.construction_sizes:
        decls = make_declarations(n)
        t, g = timed(lambda: build(decls), args.runs)
        print(f"construction {n:>7,} declarations: {fmt(t)} -> "
              f"{n / statistics.median(t):,.0f} declarations/s "
              f"({g.number_of_nodes():,} nodes, {g.number_of_edges():,} edges)")

    t0 = time.perf_counter()
    graph = build(make_declarations(args.declarations))
    n_nodes, n_edges = graph.number_of_nodes(), graph.number_of_edges()
    print(f"analysis graph: {args.declarations:,} declarations -> {n_nodes:,} nodes, "
          f"{n_edges:,} edges (built once in {time.perf_counter() - t0:.1f}s)")

    t, res = timed(lambda: CommunityDetector(graph).detect_louvain(resolution=1.0, random_state=SEED), args.runs)
    print(f"louvain:           {fmt(t)}  ({res.num_communities:,} communities)")

    t, _ = timed(lambda: CentralityAnalyzer(graph).compute_pagerank(max_iter=100), args.runs)
    print(f"pagerank:          {fmt(t)}")

    t, rings = timed(lambda: FraudRingDetector(graph).find_circular_trade(max_depth=5), args.runs)
    print(f"cycles (depth=5):  {fmt(t)}  ({len(rings)} cycles found)")

    agents = sorted(n for n, d in graph.nodes(data=True) if d.get("node_type") == "AGENT")
    source = max(agents, key=graph.degree)
    for label, thr in (("default threshold", None), ("min_threshold=0", 0.0)):
        t, prop = timed(lambda: RiskPropagator(graph).propagate_from_node(
            source, risk_score=0.9, max_depth=4, min_threshold=thr, update_graph=False), args.runs)
        print(f"propagation (d=4, {label}): {fmt(t)}  (source {source}, degree "
              f"{graph.degree(source)}, {len(prop.affected_nodes):,} nodes affected, "
              f"depth reached {prop.max_depth_reached})")

    # --- GraphQL, in-process ------------------------------------------------
    from fastapi.testclient import TestClient

    import graph_intel.api.app as api
    from graph_intel.api.resolvers import GraphResolver
    from graph_intel.graph.store import NetworkXStore

    api._resolver = GraphResolver(NetworkXStore(graph))
    client = TestClient(api.app)  # lifespan not run: keep the synthetic graph

    rng = random.Random(SEED)
    importers = sorted(n for n, d in graph.nodes(data=True) if d.get("node_type") == "IMPORTER")
    comm_set = {n for n, d in graph.nodes(data=True) if d.get("node_type") == "COMMODITY"}

    def latency(query: str, variables_list: list[dict]) -> tuple[list[float], list[dict]]:
        out, bodies = [], []
        for v in variables_list[:20]:  # warm-up
            client.post("/graphql", json={"query": query, "variables": v})
        for v in variables_list:
            t0 = time.perf_counter()
            r = client.post("/graphql", json={"query": query, "variables": v})
            out.append((time.perf_counter() - t0) * 1000)
            body = r.json()
            assert r.status_code == 200 and "errors" not in body, body
            bodies.append(body)
        return out, bodies

    q_nb = "query($id: String!) { neighbors(nodeId: $id) { nodeId nodeType riskScore } }"
    vs = [{"id": rng.choice(importers)} for _ in range(args.queries)]
    ms, bodies = latency(q_nb, vs)
    sizes = [len(b["data"]["neighbors"]) for b in bodies]
    print(f"graphql neighbors: p50 {pct(ms, 50):.2f} ms, p95 {pct(ms, 95):.2f} ms "
          f"({len(ms)} requests, random importer, median {statistics.median(sizes):.0f} neighbors)")

    q_sp = ("query($s: String!, $t: String!) { shortestPath(sourceId: $s, targetId: $t, weighted: true) "
            "{ exists length } }")
    # Edges are directed (importer -> declaration -> commodity), so a random
    # importer/commodity pair usually has no path. Pick a commodity that is
    # reachable from the importer so every query returns a path.
    vs = []
    for _ in range(args.queries):
        s_node = rng.choice(importers)
        reachable = sorted(n for n in nx.descendants(graph, s_node) if n in comm_set)
        vs.append({"s": s_node, "t": rng.choice(reachable)})
    ms, bodies = latency(q_sp, vs)
    found = sum(b["data"]["shortestPath"]["exists"] for b in bodies)
    lengths = [b["data"]["shortestPath"]["length"] for b in bodies]
    print(f"graphql shortest:  p50 {pct(ms, 50):.2f} ms, p95 {pct(ms, 95):.2f} ms "
          f"({len(ms)} requests, random importer -> reachable commodity, weighted, "
          f"path found in {found}, median length {statistics.median(lengths):.0f})")


if __name__ == "__main__":
    main()
