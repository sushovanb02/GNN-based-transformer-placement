import numpy as np
import matplotlib.pyplot as plt
import networkx as nx

def compute_coverage(G, selected_nodes, decay=3.0):
    """
    Computes how well each node is 'covered' by selected transformers.
    """

    nodes = list(G.nodes())
    coverage = {n: 0.0 for n in nodes}

    for i in selected_nodes:
        xi, yi = G.nodes[i]["pos"]

        for j in nodes:
            xj, yj = G.nodes[j]["pos"]

            dist = np.sqrt((xi - xj)**2 + (yi - yj)**2)

            influence = np.exp(-decay * dist) * G.nodes[j]["demand"]

            coverage[j] = max(coverage[j], influence)

    return coverage


def visualize_coverage(G, selected_nodes, coverage):
    """
    Visualizes transformer coverage intensity.
    """

    pos = nx.get_node_attributes(G, "pos")

    cov_values = [coverage[n] for n in G.nodes()]

    plt.figure(figsize=(8, 8))

    # nodes colored by coverage
    nodes = nx.draw_networkx_nodes(
        G,
        pos,
        node_size=120,
        node_color=cov_values,
        cmap=plt.cm.plasma
    )

    nx.draw_networkx_edges(G, pos, alpha=0.2)

    # highlight transformers
    nx.draw_networkx_nodes(
        G,
        pos,
        nodelist=selected_nodes,
        node_size=250,
        node_color="red",
        label="Transformers"
    )

    plt.title("Transformer Coverage Map (Demand-Aware)")
    plt.colorbar(nodes, label="Coverage Intensity")
    plt.axis("off")
    plt.legend()
    plt.show()