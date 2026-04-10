import matplotlib.pyplot as plt
import networkx as nx


def visualize_predictions(G, preds):
    """
    Shows:
    - Red = predicted transformer nodes
    - Blue = normal nodes
    """

    pos = nx.get_node_attributes(G, "pos")

    node_colors = []

    for node in G.nodes():
        if preds[node] == 1:
            node_colors.append("red")   # transformer
        else:
            node_colors.append("skyblue")  # normal

    plt.figure(figsize=(8, 8))

    nx.draw(
        G,
        pos,
        node_color=node_colors,
        node_size=120,
        with_labels=False,
        edge_color="gray",
        alpha=0.6
    )

    plt.title("Predicted Transformer Locations (GNN Output)")
    plt.show()

def visualize_ground_truth_vs_prediction(G, preds):
    import matplotlib.pyplot as plt
    import networkx as nx

    pos = nx.get_node_attributes(G, "pos")

    fig, axs = plt.subplots(1, 2, figsize=(14, 7))

    # Ground truth
    true_colors = ["red" if G.nodes[n]["label"] == 1 else "skyblue" for n in G.nodes()]
    nx.draw(G, pos, node_color=true_colors, ax=axs[0], node_size=120, with_labels=False)
    axs[0].set_title("Ground Truth")

    # Predictions
    pred_colors = ["red" if preds[n] == 1 else "skyblue" for n in G.nodes()]
    nx.draw(G, pos, node_color=pred_colors, ax=axs[1], node_size=120, with_labels=False)
    axs[1].set_title("Predictions")

    plt.show()