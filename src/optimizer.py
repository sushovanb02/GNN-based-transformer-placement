import numpy as np


def compute_distance(p1, p2):
    return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)


def select_transformers(G, scores, k=10):
    """
    Greedy optimization:
    Select nodes maximizing demand coverage
    """

    nodes = list(G.nodes())
    selected = []

    covered = np.zeros(len(nodes))

    for _ in range(k):

        best_node = None
        best_gain = -1

        for i in nodes:
            if i in selected:
                continue

            gain = 0

            for j in nodes:
                demand = G.nodes[j]["demand"]
                dist = compute_distance(G.nodes[i]["pos"], G.nodes[j]["pos"])

                coverage = demand * np.exp(-dist)

                gain += max(0, coverage - covered[j])

            if gain > best_gain:
                best_gain = gain
                best_node = i

        # update coverage
        for j in nodes:
            dist = compute_distance(G.nodes[best_node]["pos"], G.nodes[j]["pos"])
            coverage = G.nodes[j]["demand"] * np.exp(-dist)
            covered[j] = max(covered[j], coverage)

        selected.append(best_node)

    return selected