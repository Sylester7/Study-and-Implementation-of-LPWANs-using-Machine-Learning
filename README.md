# Energy-Aware Data Routing in Wireless Sensor Networks (WSN)

This repository contains the Jupyter Notebooks developed during my research internship, focusing on intelligent data routing algorithms for Wireless Sensor Networks (WSNs). The project implements and compares three distinct approaches—**Reinforcement Learning (Actor-Critic & Q-Learning)** and **Graph Neural Networks (GNNs)**—to optimize data routing paths, maximize node longevity, and balance energy consumption across the network.

---

## 📂 Project Structure & Notebooks

### 1. 🤖 Actor‑Critic WSN Routing (`actor_critic_wsn.ipynb`)
This notebook trains and evaluates a standalone **Actor–Critic reinforcement learning policy** for data routing with energy-aware reward shaping. 
* **Key Features**:
  * Action masking to dynamically avoid neighbors with energy levels below 5% of maximum capacity.
  * Custom step rewards: rewards progress to the sink, penalizes edge costs, encourages high residual energy of next hops, and severely penalizes node deaths and routing loops.
  * Trains for 5,000 episodes and evaluates performance over 2,000 test transmissions on synthetic or user-provided WSN topologies (300+ nodes).
  * Tracks and prints routing paths and the count of dead nodes over transmissions.

### 2. ⚡ Q-Learning Routing with Plotly Animation (`qlearn  latest work .ipynb`)
An interactive implementation of **tabular Q-Learning** to determine optimal routing paths while monitoring node energy dissipation.
* **Key Features**:
  * Q-table initialization and update rules based on step-wise routing rewards and transition costs.
  * Interactive 2D/3D visualizations and animations using **Plotly Express** and **Matplotlib**.
  * Shows transmission path progressions and dynamic updates of residual node energies over time.

### 3. 🕸️ Supervised Graph Neural Network Router (`GNN.ipynb`)
A deep learning approach that frames routing as a node-wise classification task. A **Graph Neural Network (GNN)** is trained using supervised learning to imitate Dijkstra's shortest-path next-hop selection.
* **Key Features**:
  * Topological node feature extraction: degree, clustering coefficient, unweighted hop distance to base station/gateway, and normalized coordinates.
  * Implemented using **PyTorch Geometric (PyG)** with GraphSAGE (`SAGEConv`) and Graph Convolution (`GCNConv`) layers.
  * Ignored unreachable nodes using Cross-Entropy loss mapping.
  * Includes loop-safe inference routing functions to construct paths from any source node to the gateway using GNN next-hop predictions.

---

## ⚙️ Environment Setup & Installation

All notebooks are designed to run in **Google Colab** or a local Python environment. To set up the dependencies locally, run:

```bash
pip install numpy pandas networkx matplotlib plotly torch
```

For the GNN implementation, install **PyTorch Geometric** and its extension packages:
```bash
pip install torch-geometric torch-scatter torch-sparse torch-cluster -f https://data.pyg.org/whl/torch-2.0.0+cpu.html
```
*(Replace `torch-2.0.0+cpu.html` with your specific PyTorch and CUDA versions if running on GPU).*

---

## 🚀 How to Run

1. Open any of the notebooks in Google Colab or your local Jupyter environment.
2. Run cells sequentially from top to bottom. 
3. *Note*: The notebooks contain pre-defined synthetic 300-node network configurations so they run out-of-the-box. You can paste your own NetworkX graph representations at the designated input cells to run on custom topologies.
