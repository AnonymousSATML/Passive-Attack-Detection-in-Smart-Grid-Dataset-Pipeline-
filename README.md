# SmartGrid Passive Attack Dataset Generator + Detection Pipeline

This repository provides two complementary components:

1. **Dataset Generator** – produces synthetic smart grid communication data with passive attack injection.
2. **Detection Pipeline** – a federated multimodal learning framework (GCN+GRU with FedProx) for detecting passive eavesdropping attacks.

---

## Dataset Generator

### Purpose
Smart grid datasets rarely include **passive attacks** (silent eavesdropping).  
This generator creates a **synthetic but realistic dataset** that captures temporal, spatial, and behavioral patterns while including stealthy attack windows.

### Features
- **Raw features:** CSI amplitude, SNR, latency, packet error rate, transmission count.  
- **Derived features:** entropy, skewness, kurtosis, ΔCSI, slope, MAD-z, EWMA ratio, FFT features, dwell time, neighbor divergence.  
- **Neighbor features:** averages of CSI/SNR/latency/PER, rho-like divergences.  
- All features are **causal** (computed from past/present only) → no leakage.

### Topology
- Nodes organized into HAN, NAN, and WAN layers.  
- Adjacency (`network_adjacency.csv`) defines valid communication links (e.g., HAN↔NAN allowed, HAN↔HAN forbidden).  
- Metadata (`metadata_ohe.csv`) includes node role, layer, communication type.

### Output
- `RichDataset/` folder with:
  - **Clients/**: per-node train/val/test splits (leak-safe).  
  - **network_adjacency.csv**  
  - **metadata.csv**, **metadata_ohe.csv**  
  - **attack_metadata.csv**  

### Suggested Research Tasks
- Binary detection (attack vs normal)  
- Sequence labeling (attack window detection)  
- Forecasting & change-point detection  
- Federated vs centralized comparisons  

---

## Passive Attack Detection Pipeline

The repository also includes a **federated multimodal learning framework** for passive attack detection using **GCN+GRU with FedProx**.

### Components
- **Configuration**: hyperparameters, paths, seeds, knobs.  
- **Adjacency + Metadata loading**: parse node roles/layers/communication types.  
- **Client discovery**: wireless-only, ensures train/val/test splits exist.  
- **Data pipeline**: windowing, feature selection, DataLoader preparation.  
- **Model**: `GCNGRUDetector` – fuses raw, neighbor, and metadata features.  
- **Client wrapper**: training with supervised + sequence loss + FedProx proximal term.  
- **Strategy**: FedProx (aggregation + best-by-sequence accuracy checkpointing).  
- **Simulation runner**: `start_simulation` with Flower.  
- **Evaluation**: per-client and global test metrics (per-timestep, per-sequence, exact match).

### Outputs
- **Training logs** with round-by-round metrics.  
- **Best global model** saved (`best_val_params.npz`).  
- **Final evaluation**:  
  - Per-timestep metrics (accuracy, precision, recall, F1).  
  - Per-sequence metrics with $(\tau, m)$ decision thresholds.  
  - Exact match accuracy across sequences.  

---

## Usage

1. **Generate Dataset**
   ```bash
   python dataset_generator.py
