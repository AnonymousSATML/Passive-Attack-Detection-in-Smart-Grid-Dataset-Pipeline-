# -*- coding: utf-8 -*-
"""Detection of passive attacks.ipynb


Dependency Management
"""

# 1. Uninstall any existing versions of Flower (flwr) and Ray
# 2. Reinstall pinned versions to guarantee reproducibility:
#       - ray[default]==2.48.0     → parallel backend for FL clients
#       - flwr[simulation]==1.15.2 → Flower framework for FL simulation
!pip uninstall -y flwr ray
!pip install -U "ray[default]==2.48.0"
!pip install -U "flwr[simulation]==1.15.2"
import flwr as fl
import ray
print(fl.__version__)
print(ray.__version__)

"""Warning Filter"""

# Suppress DeprecationWarnings in the output log.
# This keeps the notebook cleaner and avoids clutter from
# library deprecation messages (common with Ray/Flower).
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

"""Minimal Flower smoke test (no dataset needed)"""

# ============================================================
# FLOWER SMOKE TEST (MINIMAL CLIENT + SERVER)
# ------------------------------------------------------------
# - Imports Flower components: ClientApp, ServerApp, FedAvg strategy
# - Defines DummyClient (returns nonzero counts to avoid errors)
# - client_fn: wraps DummyClient into a Flower client
# - server_fn: sets up FedAvg strategy with safe parameters
#       • fraction_fit=1.0 → use all clients each round
#       • fraction_evaluate=0.0 → skip eval in this smoke test
#       • min_fit_clients=2, min_available_clients=2 → ensure enough clients
# - Runs run_simulation with 2 dummy supernodes
# - Confirms environment setup with: "Simulation completed"
# ============================================================

from flwr.client import ClientApp, NumPyClient
from flwr.server import ServerApp, ServerConfig, ServerAppComponents
from flwr.server.strategy import FedAvg
from flwr.simulation import run_simulation
from flwr.common import Context

# ---- Minimal client that returns nonzero counts ----
class DummyClient(NumPyClient):
    def get_parameters(self, config):
        # Return some (possibly empty) parameters; FedAvg can handle empty for a smoke test
        return []
    def fit(self, parameters, config):
        # Return updated params, *num_examples > 0*, and optional metrics
        return [], 1, {}          # <-- 1 avoids ZeroDivisionError
    def evaluate(self, parameters, config):
        # Return loss, *num_examples > 0*, and optional metrics
        return 0.0, 1, {}         # <-- 1 avoids ZeroDivisionError

def client_fn(context: Context):
    return DummyClient().to_client()

client_app = ClientApp(client_fn=client_fn)

def server_fn(context: Context) -> ServerAppComponents:
    # Make sure strategy won’t sample zero clients by accident
    strat = FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=0.0,   # skip eval in this smoke test
        min_fit_clients=2,
        min_available_clients=2,
    )
    cfg = ServerConfig(num_rounds=1)
    return ServerAppComponents(strategy=strat, config=cfg)

server_app = ServerApp(server_fn=server_fn)

run_simulation(server_app=server_app, client_app=client_app, num_supernodes=2)
print("Simulation completed")

"""Dependency Cleanup + Pytorch Geometric Install"""

# Commented out IPython magic to ensure Python compatibility.
# 
# # - Removes existing Flower, Ray, Pandas (to avoid version conflicts)
# # - Reinstalls pinned core deps:
# #       • flwr[simulation]==1.15.2
# #       • pandas==2.2.2 (stable with Colab)
# #       • scikit-learn (latest available at install time)
# #
# # - Dynamically installs PyTorch Geometric (PyG) matching Torch/CUDA:
# #       • Detects Torch version and CUDA build (e.g., 2.8.0 + cu126)
# #       • Constructs wheel index from data.pyg.org
# #       • Installs compiled ops: pyg-lib, torch-scatter, torch-sparse,
# #         torch-cluster, torch-spline-conv
# #       • Installs meta package: torch-geometric
# #
# # Purpose: ensures your Colab environment is clean and that
# # Torch-Geometric is compatible with your current Torch/CUDA build.
# 
# 
# %%bash
# set -euo pipefail
# 
# # Clean and install core deps (pin pandas to keep Colab happy)
# pip -q uninstall -y flwr ray pandas || true
# pip -q install -U "flwr[simulation]==1.15.2" pandas==2.2.2 scikit-learn
# 
# # Install PyG wheels that match your Torch/CUDA build
# python - <<'PY'
# import sys, subprocess, torch
# 
# print("Torch:", torch.__version__, "CUDA:", torch.version.cuda)
# 
# tv = torch.__version__.split('+')[0]        # e.g. "2.8.0"
# cuda = (torch.version.cuda or 'cpu')        # e.g. "12.6" or "cpu"
# tag = "cpu" if cuda == "cpu" else f"cu{cuda.replace('.','')}"
# idx = f"https://data.pyg.org/whl/torch-{tv}+{tag}.html"
# print("Using PyG wheel index:", idx)
# 
# # Base PyG ops (compiled wheels)
# subprocess.check_call([sys.executable, "-m", "pip", "install", "-U",
#     "pyg-lib", "torch-scatter", "torch-sparse", "torch-cluster", "torch-spline-conv",
#     "-f", idx
# ])
# 
# # Meta package
# subprocess.check_call([sys.executable, "-m", "pip", "install", "-U", "torch-geometric"])
# PY
#

# Clean reinstall scikit-learn
!pip uninstall -y scikit-learn scikit_learn || true
!pip install --no-cache-dir "scikit-learn==1.5.2"

"""Environment Version Check"""

# Prints versions of all key libraries to ensure reproducibility:
#   • Python, Torch, CUDA
#   • Flower (flwr), Ray
#   • PyTorch-Geometric (torch_geometric)
#   • Pandas, Scikit-Learn


import sys, torch, flwr, ray, pandas as pd, sklearn, torch_geometric
print("======== ENVIRONMENT VERSIONS ========")
print(f"Python:          {sys.version.split()[0]}")
print(f"Torch:           {torch.__version__}")
print(f"CUDA (torch):    {torch.version.cuda}")
print(f"Flower:          {flwr.__version__}")
print(f"Ray:             {ray.__version__}")
print(f"Torch-Geometric: {torch_geometric.__version__}")
print(f"Pandas:          {pd.__version__}")
print(f"Scikit-Learn:    {sklearn.__version__}")
print("======================================")

"""Dataset Mount & Path Checks"""

# 1. Mount Google Drive to access RichDataset
from google.colab import drive
drive.mount('/content/drive', force_remount=True)

# 2. Define dataset base path (update if your folder name changes)
import os
OUT_BASE = "/content/drive/MyDrive/RichDataset"
os.environ["OUT_BASE"] = OUT_BASE  # make available to other parts of code

# 3. Quick sanity checks for required files and folders
print("adjacency file exists?:", os.path.isfile(f"{OUT_BASE}/network_adjacency.csv"))
print("metadata file exists?:", os.path.isfile(f"{OUT_BASE}/metadata_ohe.csv"))
print("clients directory exists?:", os.path.isdir(f"{OUT_BASE}/clients"))

"""Smart Grid Passive Attack Detection Pipeline"""

# - Uses GCN+GRU model with FedProx strategy for federated training
# - Components included:
#     • Configuration (hyperparameters, paths, seeds, knobs)
#     • Adjacency + Metadata loading (parse node roles/layers/comm type)
#     • Client discovery (wireless-only, checks for train/val/test splits)
#     • Data pipeline (windowing, feature building, DataLoader wrappers)
#     • Model definition (GCNGRUDetector → fuses raw, neighbor, metadata)
#     • Client wrapper (training + FedProx proximal loss + evaluation)
#     • FedProx strategy (aggregates, tracks best seq-acc, saves params)
#     • Simulation runner (start_simulation with Flower)
#     • Test evaluation (loads best params, reports per-client & global metrics)
#
# - Output:
#     • Training logs with per-round metrics
#     • Best aggregated parameters saved to BEST_PARAMS_PATH
#     • Final test evaluation (per-timestep, per-sequence, exact match)


# Silence noisy TF/XLA logs on Colab
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# === IMPORTS ===
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torch_geometric.nn import GCNConv
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)

import flwr as fl
from flwr.server.strategy import FedAvg
from flwr.simulation import start_simulation
from flwr.common import FitIns, parameters_to_ndarrays

# ============================================================
#                    CONFIGURATION
# ============================================================
# NOTE: You can override OUT_BASE by setting an env var OUT_BASE="/path/to/RichDataset"
OUT_BASE     = "/content/drive/MyDrive/RichDataset"
CLIENTS_DIR  = os.path.join(OUT_BASE, "clients")
ADJ_PATH     = os.path.join(OUT_BASE, "network_adjacency.csv")
META_OHE_CSV = os.path.join(OUT_BASE, "metadata_ohe.csv")

# Match generator's training window (no leakage; windows are per-split files)
WINDOW_SIZE  = 9
BATCH_SIZE   = 64
LR           = 1e-3
HIDDEN       = 128         # ↑ from 64
GRU_HIDDEN   = 192         # ↑ from 128
GRU_LAYERS   = 2
NUM_ROUNDS   = 10          # ↑ from 5 (more steps for bigger model)
GCN_DROPOUT  = 0.2
GRU_DROPOUT  = 0.2
SEED         = 7

# new knobs
WEIGHT_DECAY   = 5e-5      # ↓ a tad from 1e-4
MAX_GRAD_NORM  = 1.0       # gradient clipping
FEDPROX_MU     = 0.01      # proximal coefficient
LAMBDA_SEQ     = 0.20      # ↓ a bit to not over-regularize sequence proxy
FRACTION_FIT   = 1.0       # fraction of clients sampled each round

BEST_PARAMS_PATH = "/content/best_val_params.npz"  # where to save the best aggregated global params

# TEST decision rule (robust "any-attack")
TEST_TIME_TAU = 0.55  # ↑ slightly stricter
TEST_TIME_M   = 2     # keep 2 for W=9

# Optional diagnostics
DIAG_FEATURE_AUC = False  # flip to True to print per-feature AUCs on each client's val split

np.random.seed(SEED)
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
print("[DATA ROOT]", os.path.abspath(OUT_BASE))

# ============================================================
#                 LOAD ADJACENCY + METADATA
# ============================================================
adj_df = pd.read_csv(ADJ_PATH, header=None)
assert adj_df.shape[0] == adj_df.shape[1], "Adjacency must be square"
NUM_NODES = adj_df.shape[0]

meta_df = pd.read_csv(META_OHE_CSV)
if "node" not in meta_df.columns or "is_wired" not in meta_df.columns:
    raise KeyError("metadata_ohe.csv must contain 'node' and 'is_wired' columns.")

meta_df["node"] = pd.to_numeric(meta_df["node"], errors="raise")
if meta_df["is_wired"].dtype == object:
    meta_df["is_wired"] = meta_df["is_wired"].replace({"True": 1, "False": 0})
meta_df["is_wired"] = pd.to_numeric(meta_df["is_wired"], errors="coerce").fillna(1).astype(int)

numeric_cols = meta_df.select_dtypes(include=[np.number]).columns.tolist()
FEATURE_COLS = [c for c in numeric_cols if c != "node"]  # includes is_wired + one-hots

meta_feats = meta_df[FEATURE_COLS].fillna(0.0).astype(np.float32)  # [N, F_meta]
nodes_array = meta_df["node"].astype(int).to_numpy()
is_wired_vec = meta_df["is_wired"].astype(int).to_numpy()

# ---- make metadata tensors from safe/writable numpy
NODE_METADATA = {
    int(n): torch.from_numpy(meta_feats.iloc[i].values.copy())
    for i, n in enumerate(nodes_array)
}
IS_WIRED = {int(n): int(is_wired_vec[i]) for i, n in enumerate(nodes_array)}

print(f"[META] using {meta_feats.shape[1]} meta features; matrix = {tuple(meta_feats.shape)}")

# ============================================================
#          DISCOVER **WIRELESS** CLIENTS WITH train/val
# ============================================================
def available_wireless_clients():
    ids = []
    if not os.path.isdir(CLIENTS_DIR):
        return ids
    for name in sorted(os.listdir(CLIENTS_DIR)):
        if not name.startswith("client_node"):
            continue
        try:
            nid = int(name.replace("client_node", ""))
        except Exception:
            continue
        if IS_WIRED.get(nid, 1) == 1:
            continue  # skip wired clients
        p_train = os.path.join(CLIENTS_DIR, name, "train.csv")
        p_val   = os.path.join(CLIENTS_DIR, name, "val.csv")
        if os.path.isfile(p_train) and os.path.isfile(p_val):
            ids.append(nid)
    return sorted(ids)

VALID_CLIENT_IDS = available_wireless_clients()
assert len(VALID_CLIENT_IDS) > 0, f"No wireless clients with train/val found under {CLIENTS_DIR}"
CLIENT_ID_MAP = {i: cid for i, cid in enumerate(VALID_CLIENT_IDS)}
WIRELESS_SET = set(VALID_CLIENT_IDS)
INVERSE_CLIENT_ID_MAP = {v: k for k, v in CLIENT_ID_MAP.items()}
print("WIRELESS clients used:", VALID_CLIENT_IDS)

# ============================================================
#                       HELPERS
# ============================================================
def _seed_everywhere(seed: int):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def fetch_client_edge_index_and_neighbors(client_id: int):
    """
    Build star subgraph for this client, keeping ONLY wireless neighbors.
    Returns:
      edge_index_local [2, E], neighbor_ids (list), N_local = 1 + K
      Local indexing: 0 = ego, 1..K map to neighbor_ids.
    """
    row = adj_df.iloc[client_id].to_numpy(copy=True)  # ensure writable/owned memory
    neighbor_ids = [nid for nid, val in enumerate(row) if val > 0 and nid != client_id and (nid in WIRELESS_SET)]
    K = len(neighbor_ids)
    if K == 0:
        edge_index_local = torch.zeros((2, 0), dtype=torch.long)
    else:
        src, dst = [], []
        for j in range(1, K + 1):
            src += [0, j]
            dst += [j, 0]
        edge_index_local = torch.tensor([src, dst], dtype=torch.long)
    return edge_index_local, neighbor_ids, (1 + K)

def slide_windows(mat: np.ndarray, W: int):
    """mat: [T, F] -> [B, W, F] (stride=1)."""
    T = mat.shape[0]
    B = T - W + 1
    if B <= 0:
        raise ValueError(f"Not enough timesteps ({T}) for window size ({W}).")
    return np.stack([mat[t:t+W] for t in range(B)], axis=0)

def load_split_df(node_id: int, split: str) -> pd.DataFrame:
    p = f"{CLIENTS_DIR}/client_node{node_id}/{split}.csv"
    return pd.read_csv(p)

# ---- Base required ego & neighbor features (from your previous code)
_BASE_RAW = [
    "z_tx_count","z_csi_entropy","z_snr","z_csi_amp","z_latency",
    "z_packet_error","z_latency_smooth","z_csi_skewness",
    "z_csi_kurtosis","z_time_since_last_tx","z_csi_drift"
]  # 11
_BASE_NEI = [
    "z_avg_neighbor_snr","z_avg_neighbor_latency","z_avg_neighbor_csi_amp","z_avg_neighbor_packet_error",
    "z_rho_like_snr","z_rho_like_latency","z_rho_like_csi_amp","z_rho_like_packet_error"
]  # 8

# ---- Optional new ego features (use if present; otherwise ignore)
_OPT_EGO = [
    "z_csi_madz","z_csi_delta1","z_csi_slope5",
    "z_ewm_ratio","z_fft_flat","z_nbr_div_prev_csi"
]

def build_feature_lists_from_df(df: pd.DataFrame):
    raw_cols = [c for c in _BASE_RAW if c in df.columns] + [c for c in _OPT_EGO if c in df.columns]
    nei_cols = [c for c in _BASE_NEI if c in df.columns]
    # hard checks: must have all base features (as in your generator output)
    missing_base = [c for c in _BASE_RAW if c not in df.columns]
    if missing_base:
        raise KeyError(f"Dataset is missing required base features: {missing_base}")
    # neighbor features are produced by generator; fail if missing
    missing_nei = [c for c in _BASE_NEI if c not in df.columns]
    if missing_nei:
        raise KeyError(f"Dataset is missing required neighbor features: {missing_nei}")
    return raw_cols, nei_cols

def _check_cols(df, cols, split, node_id):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Node {node_id} {split}.csv missing columns: {missing}")

def _feature_auc_report(df, cols):
    try:
        y = df["attack_label"].values
        if y.min() == y.max():
            return
        for c in cols:
            s = df[c].values
            if np.std(s) < 1e-6:
                continue
            auc = roc_auc_score(y, s)
            print(f"AUC[{c}]= {auc:.3f}")
    except Exception:
        pass

def to_windows_for_client(df, window, K, RAW_FEATURE_COLS, NEIGHBOR_FEATURE_COLS):
    # Ego raw features: [T, F_raw] -> [B, W, F_raw]
    Xr = df[RAW_FEATURE_COLS].values.astype(np.float32, copy=True)
    XrW = slide_windows(Xr, window)
    # Neighbor features (aggregated per ego per time)
    Xn = df[NEIGHBOR_FEATURE_COLS].values.astype(np.float32, copy=True)
    XnW = slide_windows(Xn, window)  # [B, W, F_nbr]
    if K > 0:
        XnW = np.broadcast_to(XnW[:, :, None, :], (XnW.shape[0], XnW.shape[1], K, XnW.shape[2]))  # [B,W,K,F_nbr]
    else:
        XnW = np.zeros((XnW.shape[0], XnW.shape[1], 0, XnW.shape[2]), dtype=np.float32)
    y  = df["attack_label"].values.astype(np.int64, copy=True)
    yW = slide_windows(y[:, None], window)[..., 0]  # [B, W]
    return XrW, XnW, yW

def make_loaders_for_client(node_id: int, window=WINDOW_SIZE, batch=BATCH_SIZE, want_test=False):
    df_tr = load_split_df(node_id, "train")
    df_va = load_split_df(node_id, "val")

    RAW_FEATURE_COLS, NEIGHBOR_FEATURE_COLS = build_feature_lists_from_df(df_tr)
    # sanity print of exactly which features went in
    print(f"[Features] node={node_id} raw={len(RAW_FEATURE_COLS)} nei={len(NEIGHBOR_FEATURE_COLS)}")
    print("  RAW:", RAW_FEATURE_COLS)
    print("  NEI:", NEIGHBOR_FEATURE_COLS)

    # ensure val/test have them too
    _check_cols(df_va, RAW_FEATURE_COLS + NEIGHBOR_FEATURE_COLS + ["attack_label"], "val", node_id)
    if len(df_tr) < window or len(df_va) < window:
        raise ValueError(f"Node {node_id}: not enough rows for window={window} (train={len(df_tr)}, val={len(df_va)})")

    if DIAG_FEATURE_AUC:
        print(f"[AUC DIAG] node={node_id} (val)")
        _feature_auc_report(df_va, RAW_FEATURE_COLS)

    edge_index_local, neighbor_ids, N_local = fetch_client_edge_index_and_neighbors(node_id)
    K = N_local - 1
    print(f"[Topo] node={node_id} K={K}")

    Xr_tr, Xn_tr, y_tr = to_windows_for_client(df_tr, window, K, RAW_FEATURE_COLS, NEIGHBOR_FEATURE_COLS)
    Xr_va, Xn_va, y_va = to_windows_for_client(df_va, window, K, RAW_FEATURE_COLS, NEIGHBOR_FEATURE_COLS)

    # ---- SAFE tensor conversions (copy)
    Xr_tr_t = torch.from_numpy(Xr_tr.copy())   # [B,W,F_raw]
    Xn_tr_t = torch.from_numpy(Xn_tr.copy())   # [B,W,K,F_nbr]
    y_tr_t  = torch.from_numpy(y_tr.copy()).long()
    Xr_va_t = torch.from_numpy(Xr_va.copy())
    Xn_va_t = torch.from_numpy(Xn_va.copy())
    y_va_t  = torch.from_numpy(y_va.copy()).long()

    train_loader = DataLoader(TensorDataset(Xr_tr_t, Xn_tr_t, y_tr_t), batch_size=batch, shuffle=True)
    val_loader   = DataLoader(TensorDataset(Xr_va_t, Xn_va_t, y_va_t), batch_size=batch, shuffle=False)

    test_loader = None
    if want_test:
        p_test = f"{CLIENTS_DIR}/client_node{node_id}/test.csv"
        if os.path.isfile(p_test):
            df_te = pd.read_csv(p_test)
            _check_cols(df_te, RAW_FEATURE_COLS + NEIGHBOR_FEATURE_COLS + ["attack_label"], "test", node_id)
            if len(df_te) >= window:
                Xr_te, Xn_te, y_te = to_windows_for_client(df_te, window, K, RAW_FEATURE_COLS, NEIGHBOR_FEATURE_COLS)
                Xr_te_t = torch.from_numpy(Xr_te.copy())
                Xn_te_t = torch.from_numpy(Xn_te.copy())
                y_te_t  = torch.from_numpy(y_te.copy()).long()
                test_loader = DataLoader(TensorDataset(Xr_te_t, Xn_te_t, y_te_t), batch_size=batch, shuffle=False)

    F_raw = Xr_tr.shape[-1]
    F_nbr = Xn_tr.shape[-1] if K > 0 else len(NEIGHBOR_FEATURE_COLS)
    print(f"Client {node_id}: F_raw={F_raw}, F_nbr={F_nbr}, K={K}, trainB={len(train_loader.dataset)}, valB={len(val_loader.dataset)}")
    return train_loader, val_loader, test_loader, edge_index_local, (F_raw, F_nbr, K)

# ============================================================
#                        MODEL
# ============================================================
class GCNGRUDetector(nn.Module):
    """
    Inputs:
      X_raw: [B, W, F_raw]
      X_nbr: [B, W, K, F_nbr]
      edge_index: [2, E] over N_local=1+K  (0=ego, 1..K=neighbors)
      meta: [F_meta]
    """
    def __init__(self, F_raw, F_nbr, F_meta, hidden=HIDDEN, gru_hidden=GRU_HIDDEN, num_layers=GRU_LAYERS,
                 num_classes=2, gcn_dropout=GCN_DROPOUT, gru_dropout=GRU_DROPOUT):
        super().__init__()
        H = hidden
        self.raw_proj  = nn.Linear(F_raw,  H)
        self.nbr_proj  = nn.Linear(F_nbr,  H, bias=False)
        self.meta_proj = nn.Linear(F_meta, H)

        self.gcn1 = GCNConv(2*H, 2*H)  # e.g., 256 -> 256 when H=128
        self.gcn2 = GCNConv(2*H, H)    # 256 -> 128

        self.act = nn.ReLU()
        self.gcn_dropout = nn.Dropout(gcn_dropout)

        # NEW: LayerNorm before GRU for stability with wider input
        self.pre_ln = nn.LayerNorm(4*H)

        self.gru = nn.GRU(
            input_size=4*H,          # g + h_nbr + meta + raw = 4*H
            hidden_size=gru_hidden,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=gru_dropout if num_layers > 1 else 0.0
        )
        self.fc = nn.Linear(2*gru_hidden, num_classes)

    def forward(self, X_raw, X_nbr, edge_index, meta):
        device = X_raw.device
        B, W, F_raw = X_raw.shape
        K = X_nbr.size(2) if X_nbr.dim() == 4 else 0
        N_local = 1 + K

        # Metadata
        h_meta = self.act(self.meta_proj(meta.to(device)))       # [H]
        h_meta_bw = h_meta.unsqueeze(0).repeat(B*W, 1)           # [BW,H]

        # Flatten BW
        ego_raw = X_raw.reshape(B*W, F_raw)                      # [BW, F_raw]
        ego_rawH = self.act(self.raw_proj(ego_raw))              # [BW, H]

        if K > 0:
            nbr = X_nbr.reshape(B*W*K, X_nbr.size(-1))           # [BW*K, F_nbr]
            nbrH = self.act(self.nbr_proj(nbr)).view(B*W, K, -1) # [BW,K,H]
        else:
            nbrH = torch.zeros(B*W, 0, h_meta_bw.size(-1), device=device)

        # Build GCN node features per timestep: [N_local, 2H]
        zeros_ego_nei = torch.zeros(B*W, h_meta_bw.size(-1), device=device)  # [BW,H]
        ego_row = torch.cat([ego_rawH, zeros_ego_nei], dim=-1).unsqueeze(1)  # [BW,1,2H]
        if K > 0:
            zeros_nei_raw = torch.zeros(B*W, K, h_meta_bw.size(-1), device=device)
            nei_rows = torch.cat([zeros_nei_raw, nbrH], dim=-1)              # [BW,K,2H]
            Xg = torch.cat([ego_row, nei_rows], dim=1)                        # [BW,N_local,2H]
        else:
            Xg = ego_row                                                      # [BW,1,2H]

        Xg = Xg.reshape(B*W*N_local, -1)                                      # [BW*N_local,2H]

        # Replicate edge_index over BW
        if edge_index.numel() == 0:
            ei = torch.zeros((2, 0), dtype=torch.long, device=device)
        else:
            offsets = torch.arange(B*W, device=device) * N_local              # [BW]
            ei = edge_index.to(device).unsqueeze(0).repeat(B*W, 1, 1)         # [BW,2,E]
            ei = (ei + offsets.view(-1,1,1)).reshape(2, -1)                   # [2, BW*E]

        # Two-layer GCN with dropout
        g = self.act(self.gcn1(Xg, ei))                                       # [BW*N_local,2H]
        g = self.gcn_dropout(g)
        g = self.act(self.gcn2(g, ei))                                        # [BW*N_local,H]
        g_nodes = g.view(B*W, N_local, -1)
        g = g_nodes.mean(dim=1) if N_local > 1 else ego_rawH                  # [BW,H]

        # Neighbor pooled H-d
        h_nbr = nbrH.mean(dim=1) if K > 0 else torch.zeros(B*W, h_meta_bw.size(-1), device=device)
        h_raw = ego_rawH

        fused_bw = torch.cat([g, h_nbr, h_meta_bw, h_raw], dim=-1)            # [BW,4H]
        fused = self.pre_ln(fused_bw.view(B, W, -1))                          # [B,W,4H] (LayerNorm)

        h_seq, _ = self.gru(fused)                                            # [B,W,2*gru_hidden]
        logits = self.fc(h_seq)                                               # [B,W,2]
        return logits

# ============================================================
#           PARAMETER <-> NUMPY CONVERSION (robust)
# ============================================================
def get_parameters_from_model(model: nn.Module):
    return [p.detach().cpu().numpy() for p in model.parameters()]

def load_parameters_into_model(model: nn.Module, ndarrays):
    for p, w in zip(model.parameters(), ndarrays):
        p.data = torch.tensor(w, device=p.device, dtype=p.dtype)

# ============================================================
#                    CLIENT WRAPPER (patched)
# ============================================================
class SmartGridClient(fl.client.NumPyClient):
    def __init__(self, client_id, model, train_loader, val_loader, edge_index, metadata_vector,
                 lr=LR, weight_decay=WEIGHT_DECAY, lambda_seq=LAMBDA_SEQ, max_grad_norm=MAX_GRAD_NORM):
        self.client_id = client_id
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.edge = edge_index.to(device)
        self.metadata_vector = metadata_vector.to(device)

        # --- class weights from train labels (per-timestep) ---
        y_tr_all = self.train_loader.dataset.tensors[2].view(-1).cpu().numpy()
        pos = float((y_tr_all == 1).sum())
        neg = float((y_tr_all == 0).sum())
        w0 = 0.5 * (pos + neg) / max(neg, 1.0)
        w1 = 0.5 * (pos + neg) / max(pos, 1.0)
        w0 = float(np.clip(w0, 0.25, 4.0))
        w1 = float(np.clip(w1, 0.25, 4.0))
        self.ce_weights = torch.tensor([w0, w1], device=device, dtype=torch.float32)

        self.criterion = nn.CrossEntropyLoss(weight=self.ce_weights)
        self.bce = nn.BCELoss()  # for sequence auxiliary loss

        # Optimizer
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)

        # Hyperparams
        self.lambda_seq = float(lambda_seq)
        self.max_grad_norm = float(max_grad_norm)

        # Stored global params snapshot for FedProx per-round
        self._global_params = None

    def get_parameters(self, config=None):
        return get_parameters_from_model(self.model)

    def set_parameters(self, parameters):
        load_parameters_into_model(self.model, parameters)

    def fit(self, parameters, config):
        _seed_everywhere(SEED + int(self.client_id))
        self.set_parameters(parameters)

        mu = float(config.get("mu", FEDPROX_MU))
        with torch.no_grad():
            self._global_params = [p.detach().clone().to(device) for p in self.model.parameters()]

        self.model.train()
        for X_raw, X_nbr, y in self.train_loader:
            X_raw, X_nbr, y = X_raw.to(device), X_nbr.to(device), y.to(device)  # y: [B,W]
            self.optimizer.zero_grad()
            logits = self.model(X_raw, X_nbr, self.edge, self.metadata_vector)   # [B,W,2]

            # timestep CE
            loss_t = self.criterion(logits.view(-1, 2), y.view(-1))

            # sequence auxiliary (Any-Attack)
            with torch.no_grad():
                y_seq = (y.sum(dim=1) > 0).float()  # [B]
            p_attack_t = torch.softmax(logits, dim=-1)[..., 1]      # [B,W]
            k = min(3, p_attack_t.size(1))
            topk_vals, _ = torch.topk(p_attack_t, k=k, dim=1)       # [B,k]
            p_attack_seq = topk_vals.mean(dim=1)                    # [B]
            loss_s = self.bce(p_attack_seq, y_seq)

            # FedProx
            prox = torch.tensor(0.0, device=device)
            nparams = 0
            for p, gp in zip(self.model.parameters(), self._global_params):
                diff = p - gp
                prox = prox + torch.sum(diff * diff)
                nparams += diff.numel()
            prox = (prox / max(1, nparams)) * (mu / 2.0)

            loss = 0.7 * loss_t + self.lambda_seq * loss_s + prox
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.max_grad_norm)
            self.optimizer.step()

        return self.get_parameters(), len(self.train_loader.dataset), {}

    def evaluate(self, parameters, config):
        try:
            self.set_parameters(parameters)
            self.model.eval()

            ys_all, pr_all = [], []
            with torch.no_grad():
                for X_raw, X_nbr, y in self.val_loader:
                    X_raw, X_nbr = X_raw.to(device), X_nbr.to(device)
                    logits = self.model(X_raw, X_nbr, self.edge, self.metadata_vector)  # [B,W,2]
                    pred = logits.argmax(dim=-1)                                        # [B,W]
                    ys_all.extend(y.view(-1).cpu().tolist())         # Python ints
                    pr_all.extend(pred.view(-1).cpu().tolist())      # Python ints

            n = int(len(ys_all))
            if n == 0:
                return float(1.0), 0, {
                    "t_tn": 0, "t_fp": 0, "t_fn": 0, "t_tp": 0,
                    "s_tn": 0, "s_fp": 0, "s_fn": 0, "s_tp": 0,
                    "exact": 0.0,
                }

            # Per-timestep counts
            tn = fp = fn = tp = 0
            for yv, pv in zip(ys_all, pr_all):
                if yv == 0 and pv == 0: tn += 1
                elif yv == 0 and pv == 1: fp += 1
                elif yv == 1 and pv == 0: fn += 1
                else: tp += 1

            # Per-sequence (Any Attack)
            ys_np = np.array(ys_all, dtype=np.int64)
            pr_np = np.array(pr_all, dtype=np.int64)
            usable = (ys_np.size // WINDOW_SIZE) * WINDOW_SIZE
            if usable == 0:
                stn = sfp = sfn = stp = 0
                exact = 0.0
            else:
                ys_np = ys_np[:usable]; pr_np = pr_np[:usable]
                B = ys_np.size // WINDOW_SIZE
                ys_seq = ys_np.reshape(B, WINDOW_SIZE)
                pr_seq = pr_np.reshape(B, WINDOW_SIZE)
                y_any  = (ys_seq.sum(axis=1) > 0).astype(np.int64)
                p_any  = (pr_seq.sum(axis=1) > 0).astype(np.int64)
                stn = int(((y_any == 0) & (p_any == 0)).sum())
                sfp = int(((y_any == 0) & (p_any == 1)).sum())
                sfn = int(((y_any == 1) & (p_any == 0)).sum())
                stp = int(((y_any == 1) & (p_any == 1)).sum())
                exact = float(np.mean(np.all(ys_seq == pr_seq, axis=1)))

            denom = max(1, (tn + fp + fn + tp))
            loss_val = float(1.0 - (tn + tp) / denom)

            # *** Only primitives ***
            return float(loss_val), n, {
                "t_tn": int(tn), "t_fp": int(fp), "t_fn": int(fn), "t_tp": int(tp),
                "s_tn": int(stn), "s_fp": int(sfp), "s_fn": int(sfn), "s_tp": int(stp),
                "exact": float(exact),
            }
        except Exception as e:
            import traceback
            print(f"[EVAL-CRASH] client={self.client_id}: {e}")
            traceback.print_exc()
            return float(1.0), 0, {
                "t_tn": 0, "t_fp": 0, "t_fn": 0, "t_tp": 0,
                "s_tn": 0, "s_fp": 0, "s_fn": 0, "s_tp": 0,
                "exact": 0.0,
            }

# ============================================================
#           STRATEGY: FedProx + Save Best-by-SeqAcc
# ============================================================
class FedProxStrategy(FedAvg):
    def __init__(self, mu=FEDPROX_MU, save_path=BEST_PARAMS_PATH, fraction_fit=FRACTION_FIT):
        super().__init__()
        self.mu = mu
        self.save_path = save_path
        self.current_params = None
        self.best_params = None
        self.best_seq_acc = -1.0
        self.fraction_fit = float(fraction_fit)

    def configure_fit(self, server_round, parameters, client_manager):
        config = {"mu": float(self.mu)}  # primitives only
        fit_ins = FitIns(parameters, config)
        n_avail = client_manager.num_available()
        n_sample = max(1, int(self.fraction_fit * n_avail))
        sample_clients = client_manager.sample(num_clients=n_sample, min_num_clients=n_sample)
        return [(client, fit_ins) for client in sample_clients]

    def _extract_params_from_aggregate(self, agg_result):
        if agg_result is None:
            return None
        if isinstance(agg_result, tuple) and len(agg_result) >= 1:
            return agg_result[0]
        return None

    def aggregate_fit(self, server_round, results, failures):
        agg = super().aggregate_fit(server_round, results, failures)
        params_obj = self._extract_params_from_aggregate(agg)
        if params_obj is not None:
            try:
                self.current_params = parameters_to_ndarrays(params_obj)
            except Exception:
                self.current_params = fl.common.parameters_to_ndarrays(params_obj)
        return agg

    def aggregate_evaluate(self, server_round, results, failures):
        import numpy as np

        if len(results) == 0:
            print(f"\n=== Round {server_round} Evaluation ===")
            print(f"No client eval results (failures={len(failures)}); skipping aggregation.")
            return super().aggregate_evaluate(server_round, results, failures)

        # Sum scalar metrics
        t_tn = t_fp = t_fn = t_tp = 0
        s_tn = s_fp = s_fn = s_tp = 0
        exact_vals = []
        eval_count = 0

        for _, eval_res in results:
            m = eval_res.metrics or {}
            try:
                t_tn += int(m.get("t_tn", 0)); t_fp += int(m.get("t_fp", 0))
                t_fn += int(m.get("t_fn", 0)); t_tp += int(m.get("t_tp", 0))
                s_tn += int(m.get("s_tn", 0)); s_fp += int(m.get("s_fp", 0))
                s_fn += int(m.get("s_fn", 0)); s_tp += int(m.get("s_tp", 0))
                exact_vals.append(float(m.get("exact", 0.0)))
                eval_count += 1
            except Exception as e:
                print("[AGG-EVAL WARN] bad metrics payload from a client:", e)

        print(f"\n=== Round {server_round} Evaluation ===")
        if eval_count == 0:
            print("No valid evaluation payloads; skipping aggregation.")
            return super().aggregate_evaluate(server_round, results, failures)

        # Per-timestep
        total_t = max(1, t_tn + t_fp + t_fn + t_tp)
        t_acc = (t_tn + t_tp) / total_t
        print("--- PER-TIMESTEP ---")
        print(f"Acc: {t_acc:.4f}")
        print(f"Confusion Matrix:\n[[{t_tn} {t_fp}]\n [{t_fn} {t_tp}]]")

        # Per-sequence
        total_s = max(1, s_tn + s_fp + s_fn + s_tp)
        s_acc = (s_tn + s_tp) / total_s
        fpr   = s_fp / max(1, (s_fp + s_tn))
        exact = float(np.mean(exact_vals)) if exact_vals else 0.0

        print("--- PER-SEQUENCE (Any Attack) ---")
        print(f"Acc: {s_acc:.4f}, FPR: {fpr:.4f}")
        print(f"Confusion Matrix:\n[[{s_tn} {s_fp}]\n [{s_fn} {s_tp}]]")
        print("--- SEQUENCE EXACT MATCH ---")
        print(f"Exact Match Accuracy: {exact:.4f}")

        # Save best-by sequence accuracy
        if s_acc > self.best_seq_acc and self.current_params is not None:
            np.savez(self.save_path, *self.current_params)
            self.best_params = self.current_params
            self.best_seq_acc = s_acc
            print(f"[BEST] Updated best params at round {server_round} (SeqAcc={s_acc:.4f}) -> {self.save_path}")

        return super().aggregate_evaluate(server_round, results, failures)

# ============================================================
#                      RUN TRAINING (start_simulation)
# ============================================================
def client_fn(cid: str):
    # Flower passes '0', '1', ..., 'N-1'
    internal_idx = int(cid)
    node_id = CLIENT_ID_MAP[internal_idx]
    train_loader, val_loader, _, edge_idx_local, shape_info = make_loaders_for_client(node_id)
    F_raw, F_nbr, K = shape_info
    metadata_vector = NODE_METADATA[node_id]
    model = GCNGRUDetector(
        F_raw=F_raw, F_nbr=F_nbr, F_meta=metadata_vector.shape[0],
        hidden=HIDDEN, gru_hidden=GRU_HIDDEN, num_layers=GRU_LAYERS,
        num_classes=2, gcn_dropout=GCN_DROPOUT, gru_dropout=GRU_DROPOUT,
    )
    return SmartGridClient(
        node_id, model, train_loader, val_loader, edge_idx_local, metadata_vector
    ).to_client()

strategy = FedProxStrategy(mu=FEDPROX_MU, save_path=BEST_PARAMS_PATH, fraction_fit=FRACTION_FIT)

start_simulation(
    client_fn=client_fn,
    num_clients=len(CLIENT_ID_MAP),
    config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
    strategy=strategy,
    ray_init_args={"ignore_reinit_error": True, "include_dashboard": False, "num_cpus": 1},
)

# ============================================================
#                  EVALUATE ON TEST SET
# ============================================================
def load_best_params_npz(path):
    if not os.path.isfile(path):
        print(f"[WARN] Best params not found at {path}. Skipping test evaluation.")
        return None
    data = np.load(path, allow_pickle=False)
    keys = sorted(list(data.files), key=lambda k: int(k.split('_')[-1]))
    return [data[k] for k in keys]

def evaluate_test_all_clients():
    print("\n================ TEST EVALUATION (Best-by-Val SeqAcc) ================")
    best_params = load_best_params_npz(BEST_PARAMS_PATH)
    if best_params is None:
        return

    all_ys_t, all_pr_t = [], []
    all_ys_seq_list, all_pr_seq_list = [], []

    for internal_idx, node_id in CLIENT_ID_MAP.items():
        train_loader, val_loader, test_loader, edge_idx_local, shape_info = make_loaders_for_client(
            node_id, window=WINDOW_SIZE, batch=BATCH_SIZE, want_test=True
        )
        if test_loader is None or len(test_loader.dataset) == 0:
            print(f"[TEST] Client {node_id}: no test set found or not enough rows. Skipping.")
            continue

        F_raw, F_nbr, K = shape_info
        metadata_vector = NODE_METADATA[node_id]
        model = GCNGRUDetector(
            F_raw=F_raw, F_nbr=F_nbr, F_meta=metadata_vector.shape[0],
            hidden=HIDDEN, gru_hidden=GRU_HIDDEN, num_layers=GRU_LAYERS,
            num_classes=2, gcn_dropout=GCN_DROPOUT, gru_dropout=GRU_DROPOUT
        ).to(device)

        load_parameters_into_model(model, best_params)
        model.eval()

        ys_flat, pr_flat = [], []
        with torch.no_grad():
            for X_raw, X_nbr, y in test_loader:
                X_raw = X_raw.to(device); X_nbr = X_nbr.to(device)
                logits = model(X_raw, X_nbr, edge_idx_local.to(device), metadata_vector.to(device))
                probs = torch.softmax(logits, dim=-1)[..., 1]                 # [B,W]
                pred  = (probs > TEST_TIME_TAU).long()                         # timestep decision
                ys_flat.extend(y.view(-1).cpu().tolist())
                pr_flat.extend(pred.view(-1).cpu().tolist())

        ys_flat = np.array(ys_flat); pr_flat = np.array(pr_flat)
        c_acc = accuracy_score(ys_flat, pr_flat)
        c_cm  = confusion_matrix(ys_flat, pr_flat, labels=[0,1])
        c_prec = precision_score(ys_flat, pr_flat, labels=[0,1], average=None, zero_division=0)
        c_rec  = recall_score(ys_flat,  pr_flat, labels=[0,1], average=None, zero_division=0)
        c_f1   = f1_score(ys_flat,      pr_flat, labels=[0,1], average=None, zero_division=0)

        assert len(ys_flat) % WINDOW_SIZE == 0, "Test eval length not multiple of WINDOW_SIZE"
        B = len(ys_flat) // WINDOW_SIZE
        ys_seq = ys_flat.reshape(B, WINDOW_SIZE)
        pr_seq = pr_flat.reshape(B, WINDOW_SIZE)
        y_any  = (ys_seq.sum(axis=1) > 0).astype(int)
        p_any  = (pr_seq.sum(axis=1) >= TEST_TIME_M).astype(int)   # m = 2 for W=9

        s_acc  = accuracy_score(y_any, p_any)
        s_cm   = confusion_matrix(y_any, p_any, labels=[0,1])
        s_prec = precision_score(y_any, p_any, labels=[0,1], average=None, zero_division=0)
        s_rec  = recall_score(y_any,   p_any, labels=[0,1], average=None, zero_division=0)
        s_f1   = f1_score(y_any,       p_any, labels=[0,1], average=None, zero_division=0)
        exact  = np.mean(np.all(ys_seq == pr_seq, axis=1))
        fpr    = s_cm[0][1] / (s_cm[0][1] + s_cm[0][0] + 1e-8)

        print(f"\n--- Client {node_id} TEST ---")
        print(f"[Per-timestep] Acc={c_acc:.4f}, Prec={c_prec}, Rec={c_rec}, F1={c_f1}")
        print(f"Confusion:\n{c_cm}")
        print(f"[Per-sequence] Acc={s_acc:.4f}, FPR={fpr:.4f} (m={TEST_TIME_M}, tau={TEST_TIME_TAU})")
        print(f"Normal(0): Prec={s_prec[0]:.4f}, Rec={s_rec[0]:.4f}, F1={s_f1[0]:.4f}")
        print(f"Attack(1): Prec={s_prec[1]:.4f}, Rec={s_rec[1]:.4f}, F1={s_f1[1]:.4f}")
        print(f"Confusion:\n{s_cm}")
        print(f"[Exact Match] {exact:.4f}")

        all_ys_t.append(ys_flat); all_pr_t.append(pr_flat)
        all_ys_seq_list.append(y_any); all_pr_seq_list.append(p_any)

    if len(all_ys_t) == 0:
        print("\n[TEST] No test data found across clients.")
        return

    ys_all_t = np.concatenate(all_ys_t); pr_all_t = np.concatenate(all_pr_t)
    g_acc = accuracy_score(ys_all_t, pr_all_t)
    g_cm  = confusion_matrix(ys_all_t, pr_all_t, labels=[0,1])
    g_prec = precision_score(ys_all_t, pr_all_t, labels=[0,1], average=None, zero_division=0)
    g_rec  = recall_score(ys_all_t,  pr_all_t, labels=[0,1], average=None, zero_division=0)
    g_f1   = f1_score(ys_all_t,      pr_all_t, labels=[0,1], average=None, zero_division=0)

    ys_any_all = np.concatenate(all_ys_seq_list)
    pr_any_all = np.concatenate(all_pr_seq_list)
    s_acc  = accuracy_score(ys_any_all, pr_any_all)
    s_cm   = confusion_matrix(ys_any_all, pr_any_all, labels=[0,1])
    s_prec = precision_score(ys_any_all, pr_any_all, labels=[0,1], average=None, zero_division=0)
    s_rec  = recall_score(ys_any_all,   pr_any_all, labels=[0,1], average=None, zero_division=0)
    s_f1   = f1_score(ys_any_all,       pr_any_all, labels=[0,1], average=None, zero_division=0)
    fpr    = s_cm[0][1] / (s_cm[0][1] + s_cm[0][0] + 1e-8)

    print("\n================ GLOBAL TEST SUMMARY ================")
    print("[Per-timestep]")
    print(f"Acc={g_acc:.4f}")
    print(f"Confusion:\n{g_cm}")
    print(f"Precision: {g_prec}, Recall: {g_rec}, F1={g_f1}")
    print("[Per-sequence]")
    print(f"Acc={s_acc:.4f}, FPR={fpr:.4f} (m={TEST_TIME_M}, tau={TEST_TIME_TAU})")
    print(f"Normal(0): Prec={s_prec[0]:.4f}, Rec={s_rec[0]:.4f}, F1={s_f1[0]:.4f}")
    print(f"Attack(1): Prec={s_prec[1]:.4f}, Rec={s_rec[1]:.4f}, F1={s_f1[1]:.4f}")
    print(f"Confusion:\n{s_cm}")
    print("====================================================")

# Run test evaluation
evaluate_test_all_clients()
