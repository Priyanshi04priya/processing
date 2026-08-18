#!/usr/bin/env python3
"""
Lowest Common Ancestor (LCA)

Optimal query method: Euler tour + RMQ sparse table
  - Preprocess: O(n log n)
  - Query:      O(1)

Also includes the one-pass binary-tree algorithm (O(n) time, O(h) space)
which is optimal when you only need a single query.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Binary tree: one DFS, O(n)
# ---------------------------------------------------------------------------


@dataclass
class TreeNode:
    val: int
    left: Optional["TreeNode"] = None
    right: Optional["TreeNode"] = None


def lca_binary_tree(root: Optional[TreeNode], p: TreeNode, q: TreeNode) -> Optional[TreeNode]:
    """Return the LCA of p and q in a binary tree.

    Recurse once. A node is the LCA if p and q are found in different
    subtrees (or the node itself is p or q and the other is below it).
    """
    if root is None or root is p or root is q:
        return root
    left = lca_binary_tree(root.left, p, q)
    right = lca_binary_tree(root.right, p, q)
    if left and right:
        return root
    return left or right


# ---------------------------------------------------------------------------
# General tree: Euler tour + sparse table RMQ  (O(1) queries)
# ---------------------------------------------------------------------------


class OptimalLCA:
    """LCA on a rooted tree with O(1) queries after O(n log n) preprocess.

    Method:
      1. DFS Euler tour: record first occurrence of each node and the
         depth of every position on the tour.
      2. LCA(u, v) is the node of minimum depth on the tour between the
         first occurrences of u and v (range-minimum query).
      3. Sparse table answers RMQ in O(1).
    """

    def __init__(self, n: int, edges: list[tuple[int, int]], root: int = 0) -> None:
        self.n = n
        adj: list[list[int]] = [[] for _ in range(n)]
        for u, v in edges:
            adj[u].append(v)
            adj[v].append(u)

        self.euler: list[int] = []
        self.depth: list[int] = []
        self.first: list[int] = [-1] * n
        self._dfs(adj, root, -1, 0)
        self._build_sparse_table()

    def _dfs(self, adj: list[list[int]], u: int, parent: int, d: int) -> None:
        self.first[u] = len(self.euler)
        self.euler.append(u)
        self.depth.append(d)
        for v in adj[u]:
            if v == parent:
                continue
            self._dfs(adj, v, u, d + 1)
            self.euler.append(u)
            self.depth.append(d)

    def _build_sparse_table(self) -> None:
        m = len(self.depth)
        k = m.bit_length()
        # st[j][i] = index of min depth in depth[i : i + 2^j]
        self.st: list[list[int]] = [[0] * m for _ in range(k)]
        self.st[0] = list(range(m))
        for j in range(1, k):
            length = 1 << j
            half = length >> 1
            row, prev = self.st[j], self.st[j - 1]
            for i in range(m - length + 1):
                a, b = prev[i], prev[i + half]
                row[i] = a if self.depth[a] <= self.depth[b] else b

    def query(self, u: int, v: int) -> int:
        """Return the LCA of nodes u and v. O(1)."""
        left, right = self.first[u], self.first[v]
        if left > right:
            left, right = right, left
        span = right - left + 1
        j = span.bit_length() - 1
        a = self.st[j][left]
        b = self.st[j][right - (1 << j) + 1]
        idx = a if self.depth[a] <= self.depth[b] else b
        return self.euler[idx]


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------


def build_sample_binary_tree() -> tuple[TreeNode, dict[int, TreeNode]]:
    """
            3
           / \\
          5   1
         / \\ / \\
        6  2 0  8
          / \\
         7   4
    """
    nodes = {v: TreeNode(v) for v in (3, 5, 1, 6, 2, 0, 8, 7, 4)}
    nodes[3].left, nodes[3].right = nodes[5], nodes[1]
    nodes[5].left, nodes[5].right = nodes[6], nodes[2]
    nodes[1].left, nodes[1].right = nodes[0], nodes[8]
    nodes[2].left, nodes[2].right = nodes[7], nodes[4]
    return nodes[3], nodes


def main() -> None:
    print("=== Binary tree LCA (one-pass, O(n)) ===")
    root, nodes = build_sample_binary_tree()
    pairs = [(5, 1), (6, 4), (7, 8), (7, 6)]
    for a, b in pairs:
        ancestor = lca_binary_tree(root, nodes[a], nodes[b])
        print(f"LCA({a}, {b}) = {ancestor.val if ancestor else None}")

    print("\n=== General tree LCA (Euler tour + sparse table, O(1) query) ===")
    # Same shape as the binary tree above, nodes 0..8, root = 3
    n = 9
    edges = [(3, 5), (3, 1), (5, 6), (5, 2), (1, 0), (1, 8), (2, 7), (2, 4)]
    lca = OptimalLCA(n, edges, root=3)
    for a, b in pairs:
        print(f"LCA({a}, {b}) = {lca.query(a, b)}")


if __name__ == "__main__":
    main()
