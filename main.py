import matplotlib.pyplot as plt
import networkx as nx
import torch

from src.graph_builder import create_spatial_graph
from src.feature_engineering import add_advanced_features
from src.labels import generate_labels
from src.pyg_converter import convert_to_pyg_graph
from src.train import train_model
from src.predict import get_predictions
from src.visualize_predictions import (
    visualize_predictions,
    visualize_ground_truth_vs_prediction
)
from src.optimizer import select_transformers
from src.coverage import compute_coverage, visualize_coverage

def visualize_graph(G):
    pos = nx.get_node_attributes(G, "pos")
    demand = [G.nodes[node]["demand"] for node in G.nodes()]

    plt.figure(figsize=(8, 8))

    nodes = nx.draw_networkx_nodes(
        G,
        pos,
        node_size=[max(50, d * 300) for d in demand],
        node_color=demand,
        cmap=plt.cm.viridis
    )

    nx.draw_networkx_edges(G, pos, alpha=0.3)

    plt.title("Spatial Graph with Demand-Based Coloring")
    plt.colorbar(nodes, label="Demand")
    plt.axis("off")
    plt.show()


def print_stats(data, preds):
    print("\nPrediction distribution:")
    print("Class 0:", (preds == 0).sum().item())
    print("Class 1:", (preds == 1).sum().item())

    print("\nLabel distribution:")
    print("Class 0:", (data.y == 0).sum().item())
    print("Class 1:", (data.y == 1).sum().item())

    print("\nPredicted transformer count:", (preds == 1).sum().item())


def main():
    # Build graph
    G = create_spatial_graph(num_nodes=50, connection_radius=0.25)

    # Feature engineering
    G = add_advanced_features(G)

    # Generate labels
    G = generate_labels(G)

    visualize_graph(G)

    # Convert to PyG format
    data = convert_to_pyg_graph(G)

    print("\nLabel check:")
    print(torch.bincount(data.y))

    # Train model
    model = train_model(data)

    print("\nTraining complete!")

    # GNN SCORING
    model.eval()
    with torch.no_grad():
        out = model(data)
        probs = torch.softmax(out, dim=1)

    scores = probs[:, 1].cpu().numpy()

    # OPTIMIZATION
    k = int(0.2 * len(G.nodes()))  # 20% transformers

    selected_nodes = select_transformers(G, scores, k=k)

    # convert to prediction vector
    preds = torch.zeros(len(G.nodes()), dtype=torch.long)
    preds[selected_nodes] = 1

    # COVERAGE ANALYSIS
    coverage = compute_coverage(G, selected_nodes)

    # Stats

    print_stats(data, preds)

    # Visualization

    visualize_predictions(G, preds)
    visualize_ground_truth_vs_prediction(G, preds)
    visualize_coverage(G, selected_nodes, coverage)

if __name__ == "__main__":
    main()