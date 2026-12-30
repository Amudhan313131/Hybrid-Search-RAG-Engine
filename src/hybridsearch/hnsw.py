"""HNSW: approximate nearest-neighbour search over vectors, by walking a layered graph.

After Malkov and Yashunin, "Efficient and robust approximate nearest neighbor search using
Hierarchical Navigable Small World graphs" (arXiv 1603.09320). Comments name the paper's
algorithms.

Every vector is a node linked to some of its near neighbours. Layer 0 holds all nodes, and
each layer above holds a random 1/m of the layer below. A search starts at the top, where
hops are long, moves to whichever neighbour is closest to the query, and drops a layer when
no neighbour is closer. On layer 0 it widens: it keeps the best `ef` nodes seen, not just one.

The loops are plain Python compiled by Numba. Vectors must have unit length, and distance is
1 - dot product: 0 for the same direction, 2 for opposite.
"""

import heapq
import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numba import njit

from hybridsearch.bm25 import Hit

_NONE = -1  # marks the unused end of a node's row of links
_BATCH = 50_000  # nodes inserted between progress reports


class Graph(NamedTuple):
    """The index as flat arrays. A node has one row of links per layer it belongs to."""

    vectors: np.ndarray  # float32, (nodes, dimensions)
    levels: np.ndarray  # int32, the highest layer each node belongs to
    links0: np.ndarray  # int32, (nodes, 2 * m): layer 0
    upper_links: np.ndarray  # int32, (sum of levels, m): layers 1 and up, node after node
    upper_start: np.ndarray  # int64, a node's first row in upper_links


@njit(cache=True, nogil=True, fastmath=True)
def _distance(a, b):
    dot = np.float32(0)
    for i in range(a.shape[0]):
        dot += a[i] * b[i]
    return np.float32(1) - dot


@njit(cache=True, nogil=True)
def _links(graph, node, layer):
    """A node's row of neighbours on a layer, as a view that can be written to."""
    if layer == 0:
        return graph.links0[node]
    return graph.upper_links[graph.upper_start[node] + layer - 1]


@njit(cache=True, nogil=True)
def _search_layer(graph, query, start, ef, layer, visited):
    """Algorithm 2: find about the ef closest nodes to the query on one layer.

    `start` is a list of (distance, node). Returns the same, closest first, and the number
    of distances computed.

    visited[node] == visited[-1] means "seen in this search". Raising visited[-1] forgets
    every node at once, instead of clearing an array as long as the index.
    """
    visited[-1] += 1
    seen = visited[-1]
    for _, node in start:
        visited[node] = seen
    # Two heaps: nodes still to expand, with the closest on top, and the best `ef` nodes so
    # far, with the farthest on top (Python only has min-heaps, so distances are negated).
    candidates = [(distance, node) for distance, node in start]
    best = [(-distance, node) for distance, node in start]
    heapq.heapify(candidates)
    heapq.heapify(best)
    computed = 0

    while candidates:
        distance, node = heapq.heappop(candidates)
        if len(best) >= ef and distance > -best[0][0]:
            break  # the closest unexpanded node is worse than all we hold, so stop
        for neighbour in _links(graph, node, layer):
            if neighbour == _NONE:
                break
            if visited[neighbour] == seen:
                continue
            visited[neighbour] = seen
            d = _distance(query, graph.vectors[neighbour])
            computed += 1
            if len(best) < ef or d < -best[0][0]:
                heapq.heappush(candidates, (d, neighbour))
                heapq.heappush(best, (-d, neighbour))
                if len(best) > ef:
                    heapq.heappop(best)

    found = [(-negated, node) for negated, node in best]
    found.sort()
    return found, computed


@njit(cache=True, nogil=True)
def _select_neighbours(graph, candidates, limit):
    """Algorithm 4: choose up to `limit` links that point in different directions.

    `candidates` is a list of (distance to the new node, node), closest first. A candidate is
    skipped if it is closer to a neighbour already chosen than to the new node: the search
    can reach it through that neighbour. The links saved go to other directions, which is
    what keeps separate clusters connected.
    """
    chosen = [candidates[0]]
    for distance, node in candidates[1:]:
        if len(chosen) == limit:
            break
        vector = graph.vectors[node]
        for _, other in chosen:
            if _distance(vector, graph.vectors[other]) < distance:
                break
        else:
            chosen.append((distance, node))
    return chosen


@njit(cache=True, nogil=True)
def _add_link(graph, node, new, distance, layer):
    """Link node -> new. If the row is full, choose again among the old links and the new."""
    row = _links(graph, node, layer)
    for i in range(len(row)):
        if row[i] == _NONE:
            row[i] = new
            return
    vector = graph.vectors[node]
    candidates = [(distance, new)]
    for neighbour in row:
        candidates.append((_distance(vector, graph.vectors[neighbour]), neighbour))
    candidates.sort()
    chosen = _select_neighbours(graph, candidates, len(row))
    row[:] = _NONE
    for i in range(len(chosen)):
        row[i] = chosen[i][1]


@njit(cache=True, nogil=True)
def _insert(graph, node, entry, m, ef_construction, visited):
    """Algorithm 1: link one new node into the graph. Returns the entry point to use next."""
    vector = graph.vectors[node]
    level, top = graph.levels[node], graph.levels[entry]
    nearest = [(_distance(vector, graph.vectors[entry]), entry)]

    # Above the new node's own layers, only find the way: keep the single closest node.
    for layer in range(top, level, -1):
        nearest, _ = _search_layer(graph, vector, nearest[:1], 1, layer, visited)

    # On each of its layers, find close nodes, pick good neighbours, link both ways.
    for layer in range(min(top, level), -1, -1):
        nearest, _ = _search_layer(graph, vector, nearest, ef_construction, layer, visited)
        row = _links(graph, node, layer)
        chosen = _select_neighbours(graph, nearest, m)
        for i in range(len(chosen)):
            distance, neighbour = chosen[i]
            row[i] = neighbour
            _add_link(graph, neighbour, node, distance, layer)

    return node if level > top else entry


@njit(cache=True, nogil=True)
def _insert_range(graph, start, stop, entry, m, ef_construction, visited):
    for node in range(start, stop):
        entry = _insert(graph, np.int32(node), entry, m, ef_construction, visited)
    return entry


@njit(cache=True, nogil=True)
def _search(graph, query, entry, ef, visited):
    """Algorithm 5: greedy descent to layer 1, then a wide search on layer 0."""
    nearest = [(_distance(query, graph.vectors[entry]), entry)]
    total = 1
    for layer in range(graph.levels[entry], 0, -1):
        nearest, computed = _search_layer(graph, query, nearest[:1], 1, layer, visited)
        total += computed
    nearest, computed = _search_layer(graph, query, nearest, ef, 0, visited)
    return nearest, total + computed


class HNSW:
    def __init__(self, graph: Graph, entry: int, m: int, ef_construction: int):
        self.graph = graph
        self.m = m
        self.ef_construction = ef_construction
        self._entry = np.int32(entry)
        self._scratch = threading.local()
        self.distances_computed = 0  # over all searches: a cost that does not depend on hardware

    def _visited(self) -> np.ndarray:
        """This thread's own `visited` array. Compiled searches run truly in parallel, so
        sharing one array would make them skip nodes that another search had seen."""
        if not hasattr(self._scratch, "visited"):
            self._scratch.visited = np.zeros(len(self.graph.levels) + 1, dtype=np.int32)
        return self._scratch.visited

    @classmethod
    def build(
        cls,
        vectors: np.ndarray,
        m: int = 16,
        ef_construction: int = 200,
        seed: int = 0,
        progress: Callable[[int], None] | None = None,
    ) -> "HNSW":
        """Insert every row of `vectors`, which must be float32 with unit-length rows.

        m: links per node (2 * m on layer 0). More gives better recall and a larger index.
        ef_construction: how widely to look for neighbours. More gives better links, slower.
        """
        n = len(vectors)
        if n == 0:
            raise ValueError("cannot build an index with no vectors")
        # Each layer holds about 1/m of the nodes of the layer below.
        uniform = 1.0 - np.random.default_rng(seed).random(n)  # in (0, 1], so log is finite
        levels = np.floor(-np.log(uniform) / np.log(m)).astype(np.int32)
        graph = Graph(
            vectors=vectors,
            levels=levels,
            links0=np.full((n, 2 * m), _NONE, dtype=np.int32),
            upper_links=np.full((int(levels.sum()), m), _NONE, dtype=np.int32),
            upper_start=np.concatenate(([0], np.cumsum(levels[:-1]))).astype(np.int64),
        )
        visited = np.zeros(n + 1, dtype=np.int32)
        entry = np.int32(0)
        for start in range(1, n, _BATCH):
            stop = min(start + _BATCH, n)
            # Numba returns a plain int, but compiled code needs node ids to stay int32.
            entry = np.int32(_insert_range(graph, start, stop, entry, m, ef_construction, visited))
            if progress:
                progress(stop)
        return cls(graph, int(entry), m, ef_construction)

    def search(self, query: np.ndarray, k: int = 10, ef: int = 160) -> list[Hit]:
        """Return about the k nearest nodes, best first, scored by dot product.

        ef: how many nodes to keep while searching. More gives better recall, slower. The
        default finds 95% of the true 10 nearest products (benchmarks/hnsw_curve.py).
        """
        nearest, computed = _search(self.graph, query, self._entry, max(ef, k), self._visited())
        self.distances_computed += computed
        return [Hit(int(node), 1.0 - float(distance)) for distance, node in nearest[:k]]

    def save(self, directory: Path) -> None:
        """Save the links only. The vectors live in their own file, so keep that too."""
        directory.mkdir(parents=True, exist_ok=True)
        for name in Graph._fields[1:]:
            np.save(directory / f"{name}.npy", getattr(self.graph, name))
        settings = {"entry": int(self._entry), "m": self.m, "ef_construction": self.ef_construction}
        (directory / "hnsw.json").write_text(json.dumps(settings) + "\n")

    @classmethod
    def load(cls, directory: Path, vectors: np.ndarray) -> "HNSW":
        arrays = {name: np.load(directory / f"{name}.npy") for name in Graph._fields[1:]}
        if len(vectors) != len(arrays["levels"]):
            raise ValueError(f"index has {len(arrays['levels'])} nodes, got {len(vectors)} vectors")
        return cls(
            Graph(vectors=vectors, **arrays), **json.loads((directory / "hnsw.json").read_text())
        )


def exact_search(vectors: np.ndarray, queries: np.ndarray, k: int) -> np.ndarray:
    """The true k nearest rows for each query, best first, by comparing with every vector."""
    results = np.empty((len(queries), k), dtype=np.int64)
    for start in range(0, len(queries), 64):
        scores = queries[start : start + 64] @ vectors.T
        top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1, kind="stable")
        results[start : start + 64] = np.take_along_axis(top, order, axis=1)
    return results
