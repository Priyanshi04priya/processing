from lca import OptimalLCA, TreeNode, lca_binary_tree, build_sample_binary_tree


def test_binary_tree_lca():
    root, nodes = build_sample_binary_tree()
    assert lca_binary_tree(root, nodes[5], nodes[1]).val == 3
    assert lca_binary_tree(root, nodes[6], nodes[4]).val == 5
    assert lca_binary_tree(root, nodes[7], nodes[8]).val == 3
    assert lca_binary_tree(root, nodes[7], nodes[6]).val == 5
    assert lca_binary_tree(root, nodes[5], nodes[5]).val == 5


def test_optimal_lca_matches_binary():
    n = 9
    edges = [(3, 5), (3, 1), (5, 6), (5, 2), (1, 0), (1, 8), (2, 7), (2, 4)]
    lca = OptimalLCA(n, edges, root=3)
    pairs = [(5, 1), (6, 4), (7, 8), (7, 6), (0, 8), (4, 4), (6, 8)]
    expected = [3, 5, 3, 5, 1, 4, 3]
    for (a, b), exp in zip(pairs, expected):
        assert lca.query(a, b) == exp
        assert lca.query(b, a) == exp


def test_chain_tree():
    # 0-1-2-3-4 rooted at 0
    lca = OptimalLCA(5, [(0, 1), (1, 2), (2, 3), (3, 4)], root=0)
    assert lca.query(4, 3) == 3
    assert lca.query(4, 0) == 0
    assert lca.query(2, 4) == 2


def test_star_tree():
    # 0 connected to 1,2,3,4
    lca = OptimalLCA(5, [(0, 1), (0, 2), (0, 3), (0, 4)], root=0)
    assert lca.query(1, 2) == 0
    assert lca.query(3, 4) == 0
    assert lca.query(0, 4) == 0
