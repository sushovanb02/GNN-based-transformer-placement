# GNN-Based Transformer Placement in Power Distribution Networks

A hybrid **Graph Neural Network (GNN) + Optimization framework** for determining optimal transformer locations in spatial power distribution systems.

---

## Overview

Efficient transformer placement is a critical challenge in modern power grids. Traditional approaches rely on heuristics and manual planning, which struggle to scale with increasing grid complexity and spatial constraints.

This project introduces a **data-driven and optimization-aware approach** that combines:

- **Graph Neural Networks (GNNs)** for learning node importance  
- **Spatial graph modeling** of demand and connectivity  
- **Optimization layer** for selecting transformer locations  

---

## Problem Statement

We model the power distribution network as a graph:

- **Nodes** → Consumer locations  
- **Edges** → Spatial proximity connections  
- **Objective** → Select optimal transformer locations  

### Key Insight

> Transformer placement is not just a classification task — it is a **global optimization problem**.

Instead of predicting labels directly, we aim to:
- Maximize demand coverage  
- Ensure spatial efficiency  
- Select a fixed number of transformer locations  

---

## System Architecture

Graph Construction
↓
Feature Engineering
↓
Graph Neural Network (GAT)
↓
Node Importance Scores
↓
Greedy Optimization
↓
Final Transformer Placement


---

##  Methodology

### 1. Graph Construction

- Nodes are randomly placed in a 2D spatial grid  
- Edges are formed based on distance threshold  

### 2. Feature Engineering
- Each node is enriched with domain-inspired features:
- Demand (higher near center → urban density simulation)
- Node degree (connectivity strength)
- Graph centrality (importance in network)
- Distance to center

### 3. Graph Neural Network (GAT)
- We use a Graph Attention Network (GAT) to learn node representations
- The model:
  - Aggregates neighborhood information
  - Learns spatial dependencies
  - Outputs node-level importance scores
 
### 4. Optimization Layer
- Instead of directly using predictions:
  - Convert GNN outputs → importance scores
  - Select top-k nodes using greedy strategy
 
---

## Results
- Training Metrics
  - Accuracy: ~0.78 – 0.82
  - F1 Score: ~0.40 – 0.60
- Final Output
  - Total nodes: 50
  - Transformer nodes selected: 10 (20%)
- Key Outcome
> The optimization layer ensures balanced and spatially meaningful transformer placement, even when classification is imperfect.
