"""Toy example: scores, ranks and the Eq. 3 decomposition on a 3-user, 4-item graph.

Run from the project root: python -m tests.test_toy_example
"""
import numpy as np
from models.lightgcn import Graph, LightGCN

# u0:{i0,i1}  u1:{i1,i2}  u2:{i0,i1,i3};  every node gets its own unit vector
edges = np.array([[0, 0], [0, 1], [1, 1], [1, 2], [2, 0], [2, 1], [2, 3]])
G = Graph(3, 4, edges[:, 0], edges[:, 1])
model = LightGCN(np.eye(7), 3, 4, n_layers=3)
cand = G.candidate_mask(0)                      # {i2, i3}, fixed


def table_row(graph):
    s = model.scores(graph, 0)
    return round(s[2], 4), round(s[3], 4), model.rank(s, 3, cand)


def test_toy_scores_and_ranks():
    assert table_row(G) == (0.0495, 0.0760, 1)
    assert table_row(G.without_edges(0, [0])) == (0.0648, 0.0455, 2)
    assert table_row(G.without_edges(0, [1])) == (0.0052, 0.0660, 1)


def test_equation_3():
    own, _, terms = model.score_terms(G, 0, 3)
    assert (round(own, 4), *np.round(terms, 4)) == (0.0123, 0.0372, 0.0265)
    assert np.isclose(own + terms.sum(), model.scores(G, 0)[3])   # sum equals the score


def test_sum_differs_from_removal():
    _, _, terms = model.score_terms(G, 0, 3)
    assert round(model.scores(G, 0)[3] - terms[0], 4) == 0.0387   # subtract the term ...
    assert table_row(G.without_edges(0, [0]))[1] == 0.0455        # ... vs remove the edge


if __name__ == "__main__":
    test_toy_scores_and_ranks(); test_equation_3(); test_sum_differs_from_removal()
    print("all toy-example tests passed")
