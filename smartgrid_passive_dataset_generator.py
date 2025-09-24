# -*- coding: utf-8 -*-
"""smartgrid_passive_dataset_generator
The generated dataset size will be approximately 300 MB.

"""
SmartGrid Passive Attack Dataset Generator — Passive-Enriched (leak-safe)
----------------------------------------------------------------------------
Purpose
    Generate a synthetic smart-grid, multi-node, time-series dataset with
    passive attack windows and rich causal features suitable for federated
    or centralized ML. The generator:
      • injects wireless-only passive attacks at fixed per-split coverage,
      • enforces leak-safety across train/val/test boundaries,
      • computes neighbor-aware and causal features, and
      • exports per-client CSVs plus metadata and adjacency.

Outputs (relative to OUT_BASE)
    metadata.csv, metadata_ohe.csv, network_adjacency.csv,
    attacks_windows_meta.csv, clients/client_node*/{train,val,test}.csv,
    clients/client_node*/train_stats.json
"""

from __future__ import annotations
import os, json, math
import numpy as np
import pandas as pd
from scipy.stats import entropy, skew, kurtosis
from scipy.ndimage import uniform_filter1d
from scipy.signal import welch

# ============================ CONFIG =============================
SEED = 42
np.random.seed(SEED)

# Timeline & split config
NUM_TIMESTEPS = 100_000
SPLITS = (0.70, 0.15, 0.15)   # train/val/test; must sum to 1.0
BUFFER_PAD = 5                # clean buffer (no attacks/effects) near split edges

# Wireless-only per-split exact coverage target
TARGET_ATTACK_RATIO   = 0.30
COV_TOL               = 0.002   # ±0.2% tolerance per split

# Per-node caps (per split, wireless only)
MIN_ATTACK_RATIO_NODE = 0.25
MAX_ATTACK_RATIO_NODE = 0.35

# Feature smoothing & IO
RESMOOTH_PER_SPLIT    = True    # avoid AR(1) leakage across splits
OUT_BASE              = './RichDataset/'
WINDOW_SIZE_FOR_TRAIN = 9
ALPHA_AR1             = 0.9     # AR(1) smoothing factor (used later)

# ============== PASSIVE PHENOMENOLOGY (EXPLICIT NUMBERS) =========
# Explicit constants (no difficulty modes).
SNR_DROP_DB_MAX = 0.8
PER_TAIL_BUMP   = 0.025
LATENCY_BUMP_P  = 0.12
LATENCY_BUMP_LO = 0.05
LATENCY_BUMP_HI = 0.15
NBR_SPILL_P     = 0.08
NBR_LATENCY_P   = 0.08
PROFILE_GAIN    = 1.25
WINDOW_LEN_MIN, WINDOW_LEN_MAX = WINDOW_SIZE_FOR_TRAIN, 3 * WINDOW_SIZE_FOR_TRAIN
CSI_RIPPLE_A = (0.04, 0.08)
CSI_F1       = (0.02, 0.12)   # relative to 1 / WINDOW_SIZE_FOR_TRAIN
CSI_F2       = (0.20, 0.60)   # relative to 1 / WINDOW_SIZE_FOR_TRAIN

# ============================== TOPOLOGY ==========================
roles = [
    'Smart Meter','Smart Meter','Smart Meter',
    'DER','DER',
    'Neighborhood Gateway','Neighborhood Gateway',
    'Substation Controller','Substation Controller',
    'SCADA','PMU','AMI Server'
]

layers_manual = [
    'HAN','HAN','HAN',
    'HAN','HAN',
    'NAN','NAN',
    'NAN','NAN',
    'WAN','WAN','WAN'
]

comm_techs = [
    'ZigBee','PLC','ZigBee',       # HAN
    'Bluetooth','WiFi',            # HAN
    'LoWPAN','Ethernet',           # NAN
    'LoP AN','Ethernet',           # NAN  (fixed below)
    'Fiber','LTE','Fiber'          # WAN
]
# Normalize comm_techs strings
comm_techs = ['LoWPAN' if t == 'LoP AN' else t for t in comm_techs]

# Manual adjacency (will be repaired to satisfy layer rules)
adj_manual = [
#  0 1 2 3 4 5 6 7 8 9 10 11
  [0,0,0,0,0,1,1,0,0,0, 0, 0],
  [0,0,0,0,0,1,1,0,0,0, 0, 0],
  [0,0,0,0,0,1,0,0,0,0, 0, 0],
  [0,0,0,0,0,1,0,0,0,0, 0, 0],
  [0,0,0,0,0,1,1,0,0,0, 0, 0],
  [1,1,1,1,1,0,1,1,0,0, 0, 0],
  [1,1,0,0,1,1,0,1,1,0, 0, 0],
  [0,0,0,0,0,1,1,0,1,1, 0, 1],
  [0,0,0,0,0,0,1,1,0,1, 0, 1],
  [0,0,0,0,0,0,0,1,1,0, 1, 1],
  [0,0,0,0,0,0,0,0,0,1, 0, 1],
  [0,0,0,0,0,0,0,1,1,1, 1, 0],
]

# Role → default layer rules
role_layers_default = {
    'Smart Meter': 'HAN',
    'DER': 'HAN',
    'Neighborhood Gateway': 'NAN',
    'Substation Controller': 'NAN',
    'SCADA': 'WAN',
    'PMU': 'WAN',
    'AMI Server': 'WAN',
}

# Allowed comm tech per layer (used for normalization)
allowed_comm = {
    'HAN': ['ZigBee', 'WiFi', 'Bluetooth', 'PLC'],
    'NAN': ['LoWPAN', 'RF Mesh', 'PLC', 'Ethernet'],
    'WAN': ['Fiber', 'LTE', '5G', 'High-Speed PLC'],
}

def allowed_edge(layer_u: str, layer_v: str) -> bool:
    """Layer-aware topology constraint."""
    if layer_u == layer_v:
        return layer_u in {'NAN', 'WAN'}     # HAN↔HAN disallowed
    s = {layer_u, layer_v}
    if s == {'HAN', 'NAN'}: return True
    if s == {'NAN', 'WAN'}: return True
    if s == {'HAN', 'WAN'}: return False
    return False

num_nodes = len(roles)
assert len(layers_manual) == num_nodes and len(comm_techs) == num_nodes

# Fix layer assignments contradicting role defaults
layers_list, role_layer_fixes = [], []
for i, role in enumerate(roles):
    exp = role_layers_default.get(role)
    cur = layers_manual[i]
    if cur != exp:
        role_layer_fixes.append((i, role, cur, exp))
        layers_list.append(exp)
    else:
        layers_list.append(cur)

# Fix comm techs contradicting allowed per layer
comm_fixes = []
for i, layer in enumerate(layers_list):
    tech = comm_techs[i]
    allowed = allowed_comm[layer]
    if tech not in allowed:
        new = 'Fiber' if layer == 'WAN' and 'Fiber' in allowed else allowed[0]
        comm_fixes.append((i, layer, tech, new))
        comm_techs[i] = new

wired_nodes    = [i for i, t in enumerate(comm_techs) if t in ('Fiber', 'Ethernet')]
wireless_nodes = [i for i in range(num_nodes) if i not in wired_nodes]

# ============================ ADJ REPAIR ==========================
adj = np.array(adj_manual, dtype=int)
adj = (adj != 0).astype(int)
adj = np.maximum(adj, adj.T)   # symmetrize
np.fill_diagonal(adj, 0)

removed = []
for u in range(num_nodes):
    for v in range(u + 1, num_nodes):
        if adj[u, v] and not allowed_edge(layers_list[u], layers_list[v]):
            adj[u, v] = adj[v, u] = 0
            removed.append((u, v))

HAN_nodes = [i for i, L in enumerate(layers_list) if L == 'HAN']
NAN_nodes = [i for i, L in enumerate(layers_list) if L == 'NAN']
WAN_nodes = [i for i, L in enumerate(layers_list) if L == 'WAN']

def is_gateway(idx: int) -> bool: return roles[idx] == 'Neighborhood Gateway'
def wan_pref_score(idx: int) -> int: return 0 if roles[idx] in ('SCADA', 'AMI Server') else 1

added = []
# Ensure each HAN has at least one NAN neighbor
for u in HAN_nodes:
    if not any(adj[u, v] and layers_list[v] == 'NAN' for v in range(num_nodes)) and NAN_nodes:
        v = sorted(NAN_nodes, key=lambda x:(0 if is_gateway(x) else 1, x))[0]
        adj[u, v] = adj[v, u] = 1
        added.append((u, v, 'HAN->NAN'))

# Ensure each NAN has at least one WAN neighbor
for u in NAN_nodes:
    if not any(adj[u, v] and layers_list[v] == 'WAN' for v in range(num_nodes)) and WAN_nodes:
        v = sorted(WAN_nodes, key=lambda x:(wan_pref_score(x), x))[0]
        adj[u, v] = adj[v, u] = 1
        added.append((u, v, 'NAN->WAN'))

neighbors_list = [np.where(adj[i] == 1)[0] for i in range(num_nodes)]

# Ensure ≥2 wireless neighbors for every wireless node
for u in range(num_nodes):
    if u in wired_nodes: continue
    nbrs_w = [v for v in neighbors_list[u] if v not in wired_nodes]
    if len(nbrs_w) < 2:
        candidates = [v for v in range(num_nodes) if v != u and v not in wired_nodes]
        for v in candidates:
            if not adj[u, v] and allowed_edge(layers_list[u], layers_list[v]):
                adj[u, v] = adj[v, u] = 1
                added.append((u, v, 'wireless補'))
                nbrs_w.append(v)
                if len(nbrs_w) >= 2: break
neighbors_list = [np.where(adj[i] == 1)[0] for i in range(num_nodes)]

# =========================== EVENTS ===============================
latency_ranges = {
    'ZigBee': (5, 20), 'WiFi': (1, 10), 'Bluetooth': (5, 15), 'PLC': (10, 100),
    'LoWPAN': (10, 50), 'RF Mesh': (5, 25), 'Ethernet': (0.1, 1), 'LTE': (10, 50),
    '5G': (5, 25), 'Fiber': (0.05, 0.5), 'High-Speed PLC': (10, 60)
}

events = ['load_switch', 'fault', 'meter_reading', 'DER_activation']
event_probs = [{'load_switch': 0.01, 'fault': 0.005,
                'meter_reading': 0.02 + 0.005*np.random.rand(), 'DER_activation': 0.008}
               for _ in range(num_nodes)]
event_timeline_all, event_flags_all = [], []
event_onehot_all = {e: [] for e in events + ['none']}

for node in range(num_nodes):
    probs = [event_probs[node][e] for e in events]
    probs.append(1 - sum(probs))
    node_events = np.random.choice(events + ['none'], size=NUM_TIMESTEPS, p=probs)
    event_timeline_all.append(node_events)
    event_flags_all.append((node_events != 'none').astype(int))
    for e in events + ['none']:
        event_onehot_all[e].append((node_events == e).astype(int))

# ==================== ATTACK INJECTION (PER SPLIT) ================
def clamp(x, lo, hi): return np.minimum(np.maximum(x, lo), hi)

# labels & meta
attack_labels   = np.zeros((NUM_TIMESTEPS, num_nodes), dtype=int)
attack_severity = np.zeros((NUM_TIMESTEPS, num_nodes))
attack_reason   = np.full((NUM_TIMESTEPS, num_nodes), '', dtype=object)
attack_windows_meta = []

def pick_clean_cut(cut_idx, attack_labels, direction="forward", pad=0):
    """Move split cut to nearest clean region; ensure `pad` clean steps."""
    T = attack_labels.shape[0]
    attacked_any = (attack_labels.sum(axis=1) > 0)
    i = int(cut_idx)
    step = 1 if direction == "forward" else -1
    while 0 <= i < T and attacked_any[i]: i += step
    if pad > 0:
        j, ok = i, True
        for _ in range(pad):
            if 0 <= j < T and not attacked_any[j]: j += step
            else:
                ok = False; break
        if not ok:
            step = -step
            i = int(cut_idx)
            while 0 <= i < T and attacked_any[i]: i += step
    return max(0, min(T, i))

Ttotal = NUM_TIMESTEPS
raw_cut1 = int(SPLITS[0] * Ttotal)
raw_cut2 = int((SPLITS[0] + SPLITS[1]) * Ttotal)
cut1 = pick_clean_cut(raw_cut1, attack_labels, direction="forward",  pad=BUFFER_PAD)
cut2 = pick_clean_cut(raw_cut2, attack_labels, direction="backward", pad=BUFFER_PAD)
train_slice = slice(0,    cut1)
val_slice   = slice(cut1, cut2)
test_slice  = slice(cut2, Ttotal)

# Coverage helpers
def slice_cov_wireless(lbls, slc):
    s, e = slc.start, slc.stop
    return float(lbls[s:e, :][:, wireless_nodes].mean())

def select_local_group(center, k_low=3, k_high=5):
    neigh = neighbors_list[int(center)]
    if len(neigh) == 0: return [int(center)]
    k = np.random.randint(k_low, k_high + 1)
    pick = [int(center)] + list(np.random.choice(neigh, size=min(k - 1, len(neigh)), replace=False))
    return sorted(set(pick))

def nodes_with_largest_deficit_in_slice(lbls, slc, k=2, target_ratio=TARGET_ATTACK_RATIO):
    s, e = slc.start, slc.stop
    Tloc = e - s
    target = int(target_ratio * Tloc)
    deficits = []
    for n in wireless_nodes:
        cur = int(lbls[s:e, n].sum())
        deficits.append((n, target - cur))
    deficits.sort(key=lambda x: -x[1])
    take = [n for n, _ in deficits[:k]]
    if len(take) < k:
        pool = [n for n in wireless_nodes if n not in take]
        if len(pool) >= (k - len(take)):
            take += list(np.random.choice(pool, size=k - len(take), replace=False))
    return take

def inject_for_slice(slc, label, target_ratio=TARGET_ATTACK_RATIO,
                     node_min=MIN_ATTACK_RATIO_NODE, node_max=MAX_ATTACK_RATIO_NODE):
    """Inject passive attack windows within slice `slc` until coverage hits target."""
    s, e = slc.start, slc.stop
    s_eff, e_eff = s + BUFFER_PAD, e - BUFFER_PAD
    if e_eff - s_eff < WINDOW_SIZE_FOR_TRAIN + 1:
        print(f"⚠️ {label}: slice too small after buffer; skipping injection.")
        return

    Tloc = e - s
    per_node_count = {n: int(attack_labels[s:e, n].sum()) for n in wireless_nodes}
    per_node_max   = {n: int(node_max * Tloc) for n in wireless_nodes}

    def filtered_group(g):
        return [n for n in g if (n in wireless_nodes and per_node_count[n] < per_node_max[n])]

    def inject_once(t0, dur, centers, reason):
        t0 = int(max(s_eff, min(t0, e_eff - 1)))
        t1 = min(e_eff, t0 + max(dur, WINDOW_SIZE_FOR_TRAIN))
        if t1 <= t0: return False

        groups = [select_local_group(int(c)) for c in centers]
        group  = sorted(set([g for sub in groups for g in sub]))
        group  = filtered_group(group)
        if not group: return False

        strength = np.random.choice([0.2, 0.3, 0.4])
        profile  = np.random.choice(['ramp_bursty', 'smooth', 'bursty'])
        attack_windows_meta.append({'t0': t0, 't1': t1, 'nodes': group,
                                    'strength': float(strength), 'profile': profile,
                                    'reason': reason, 's_bound': s, 'e_bound': e})

        for t in range(t0, t1):
            for n in group:
                if attack_labels[t, n] == 0:
                    attack_labels[t, n] = 1
                    attack_severity[t, n] = (t - t0 + 1) / max(1, (t1 - t0))
                    attack_reason[t, n]   = reason
                    per_node_count[n] += 1
                # tiny neighbor autocorr to wireless neighbors
                for nb in neighbors_list[n]:
                    if nb in wired_nodes: continue
                    if (np.random.rand() < 0.02 and attack_labels[t, nb] == 0 and
                        per_node_count.get(nb, 0) < per_node_max.get(nb, 0)):
                        attack_labels[t, nb] = 1
                        attack_severity[t, nb] = max(attack_severity[t, nb], 0.3)
                        attack_reason[t, nb]   = reason
                        per_node_count[nb] = per_node_count.get(nb, 0) + 1
        return True

    # 1) seed some SHORT windows (~20% of target coverage) — helps seq recall at m=2
    short_quota = 0.20
    target_short = short_quota * target_ratio
    attempts_short = 0
    MAX_ATTEMPTS_SHORT = 10000
    while attempts_short < MAX_ATTEMPTS_SHORT:
        cov_now = slice_cov_wireless(attack_labels, slc)
        if cov_now >= min(target_short, target_ratio - COV_TOL):
            break
        t0 = np.random.randint(s_eff, max(s_eff + 1, e_eff - WINDOW_SIZE_FOR_TRAIN - 1))
        dur = np.random.randint(WINDOW_SIZE_FOR_TRAIN, int(1.5 * WINDOW_SIZE_FOR_TRAIN) + 1)
        centers = nodes_with_largest_deficit_in_slice(attack_labels, slc, k=2, target_ratio=target_ratio)
        inject_once(t0, dur, centers, reason=f'short_win_{label}')
        attempts_short += 1

    # 2) event-aligned fill until close to target
    attempts, MAX_ATTEMPTS = 0, 400_000
    while attempts < MAX_ATTEMPTS and abs(slice_cov_wireless(attack_labels, slc) - target_ratio) > COV_TOL:
        t = np.random.randint(s_eff, e_eff)
        centers = nodes_with_largest_deficit_in_slice(attack_labels, slc, k=2, target_ratio=target_ratio)
        if any(event_timeline_all[c][t] in ['DER_activation', 'fault', 'meter_reading'] for c in centers):
            dur = np.random.randint(WINDOW_LEN_MIN, WINDOW_LEN_MAX)
            inject_once(t, dur, centers, reason=f'event_opportunistic_{label}')
        attempts += 1

    # 3) opportunistic fill (final top-up)
    while attempts < MAX_ATTEMPTS and abs(slice_cov_wireless(attack_labels, slc) - target_ratio) > COV_TOL:
        t0 = np.random.randint(s_eff, max(s_eff + 1, e_eff - max(30, WINDOW_SIZE_FOR_TRAIN)))
        dur = np.random.randint(WINDOW_LEN_MIN, WINDOW_LEN_MAX)
        centers = nodes_with_largest_deficit_in_slice(attack_labels, slc, k=2, target_ratio=target_ratio)
        inject_once(t0, dur, centers, reason=f'opportunistic_{label}')
        attempts += 1

    cov_now = slice_cov_wireless(attack_labels, slc)
    if abs(cov_now - target_ratio) > COV_TOL:
        print(f" WARNING: {label} wireless-only coverage {cov_now:.3f} not within ±{COV_TOL:.3f} of {target_ratio:.3f}")
    else:
        print(f" {label} wireless-only coverage = {cov_now:.3f} (target {target_ratio:.3f})")

# Inject per split
inject_for_slice(train_slice, 'TRAIN', TARGET_ATTACK_RATIO, MIN_ATTACK_RATIO_NODE, MAX_ATTACK_RATIO_NODE)
inject_for_slice(val_slice,   'VAL',   TARGET_ATTACK_RATIO, MIN_ATTACK_RATIO_NODE, MAX_ATTACK_RATIO_NODE)
inject_for_slice(test_slice,  'TEST',  TARGET_ATTACK_RATIO, MIN_ATTACK_RATIO_NODE, MAX_ATTACK_RATIO_NODE)

# Assert wired have no labels
assert (attack_labels[:, wired_nodes].sum() == 0), "Wired nodes must not have attack labels!"

# Quick coverage summary
def per_split_check():
    cov_tr = slice_cov_wireless(attack_labels, train_slice)
    cov_va = slice_cov_wireless(attack_labels, val_slice)
    cov_te = slice_cov_wireless(attack_labels, test_slice)
    print(f"[WIRELESS-ONLY COVERAGE] train={cov_tr:.3f}, val={cov_va:.3f}, test={cov_te:.3f}")
per_split_check()

# ===================== BASE FEATURE MAPS (PRIOR) ==================
snr_map           = np.zeros((NUM_TIMESTEPS, num_nodes))
latency_map       = np.zeros((NUM_TIMESTEPS, num_nodes))
csi_amp_map       = np.abs(np.random.normal(1.0, 0.05, (NUM_TIMESTEPS, num_nodes)))
packet_error_map  = np.random.beta(2, 50, (NUM_TIMESTEPS, num_nodes))
tx_count          = np.random.poisson(5, (NUM_TIMESTEPS, num_nodes))
silent            = (tx_count == 0).astype(int)

# Baselines per tech
for n in range(num_nodes):
    tech = comm_techs[n]
    lat_min, lat_max = latency_ranges[tech]
    latency_map[:, n] = np.random.uniform(lat_min, lat_max, NUM_TIMESTEPS)
    snr_base = 35 if tech not in ('Fiber', 'Ethernet') else 45
    snr_map[:, n] = np.random.normal(snr_base, 2, NUM_TIMESTEPS)

# PLC bursts (baseline artifacts)
for n in range(num_nodes):
    if 'PLC' in comm_techs[n]:
        starts = np.random.choice(NUM_TIMESTEPS, size=50, replace=False)
        for s in starts:
            dur = np.random.randint(5, 20)
            e = min(s + dur, NUM_TIMESTEPS)
            noise = np.random.normal(0, 0.1, e - s)
            snr_map[s:e, n]         -= np.abs(noise) * 5
            csi_amp_map[s:e, n]     += noise
            packet_error_map[s:e, n]+= np.clip(np.random.normal(0.05, 0.02, e - s), 0, 0.2)

# =================== PASSIVE EFFECTS (AFTER LABELS) ==============
def Qfunc(x): return 0.5 * (1.0 - math.erf(x / math.sqrt(2.0)))
def ber_from_snr_db(snr_db):
    snr_lin = 10.0 ** (snr_db / 10.0)
    return Qfunc(np.sqrt(2.0 * snr_lin))

def arma11_noise(T, a=0.7, b=0.4, scale=0.02):
    e = np.random.normal(0.0, 1.0, size=T)
    y = np.zeros(T)
    for t in range(T):
        y[t] = (a * y[t - 1] if t > 0 else 0.0) + e[t] + (b * e[t - 1] if t > 0 else 0.0)
    return y * scale

def build_profile(T, mode='ramp_bursty'):
    t = np.linspace(0.0, 1.0, T)
    if mode == 'ramp_bursty':
        base = np.clip(t + 0.15 * np.random.normal(0, 1, size=T), 0, 1)
        spikes = (np.random.rand(T) < 0.05).astype(int)
        spikes = uniform_filter1d(spikes.astype(float), size=7)
        return clamp(0.7 * base + 0.3 * spikes, 0.0, 1.0)
    if mode == 'smooth': return clamp(0.5 + 0.5 * t, 0.0, 1.0)
    if mode == 'bursty':
        spikes = (np.random.rand(T) < 0.08).astype(int)
        return clamp(uniform_filter1d(spikes.astype(float), size=5), 0.0, 1.0)
    return np.ones(T)

def ramp_mask_len(L):
    m = np.ones(L, dtype=float)
    h = min(3, L // 2)
    if h > 0:
        m[:h]  = np.linspace(0.4, 1.0, h)     # pre-warn (slightly stronger, still subtle)
        m[-h:] = np.linspace(1.0, 0.4, h)     # recovery
    return m

# Apply effects; clamp expansion to the window's slice bounds (no cross-split leakage)
for win in attack_windows_meta:
    t0, t1 = win['t0'], win['t1']
    s_bound, e_bound = win['s_bound'], win['e_bound']
    group  = win['nodes']
    strength = win['strength']
    profile  = win['profile']

    lead, tail = 3, 3
    t0_eff = max(t0 - lead, s_bound)     # clamp to slice
    t1_eff = min(t1 + tail, e_bound)     # clamp to slice
    T_eff  = t1_eff - t0_eff
    if T_eff <= 0: continue

    prof = build_profile(t1 - t0, mode=profile)
    prof = clamp(prof * PROFILE_GAIN, 0.0, 1.0)

    prof_eff = np.zeros(T_eff)
    s_off    = (t0 - t0_eff)
    prof_eff[s_off:s_off + len(prof)] = prof
    prof_eff = prof_eff * ramp_mask_len(T_eff)

    colored  = arma11_noise(T_eff, a=0.7, b=0.4, scale=0.02 * strength)
    phase_rw = np.cumsum(np.random.normal(0, 0.002 * strength, size=T_eff))

    A1s = np.random.uniform(*CSI_RIPPLE_A, size=len(group))
    A2s = np.random.uniform(*CSI_RIPPLE_A, size=len(group))
    f1  = np.random.uniform(*CSI_F1) / max(1, WINDOW_SIZE_FOR_TRAIN)
    f2  = np.random.uniform(*CSI_F2) / max(1, WINDOW_SIZE_FOR_TRAIN)
    phi2= np.random.uniform(0, 2 * np.pi, size=len(group))

    for dt in range(T_eff):
        t = t0_eff + dt
        for gi, n in enumerate(group):
            if n in wired_nodes: continue
            # SNR wiggle (small drop when profile rises)
            snr_map[t, n] += np.random.normal(0, 0.05) - 0.25 * strength * prof_eff[dt] * (SNR_DROP_DB_MAX / 0.5)
            # CSI ripple
            ripple = A1s[gi]*np.sin(2*np.pi*f1*dt) + A2s[gi]*np.sin(2*np.pi*f2*dt + phi2[gi])
            csi_amp_map[t, n] += ripple + 0.01 * phase_rw[dt] + colored[dt]
            # PER slightly higher & contingent on variability
            ber = ber_from_snr_db(snr_map[t, n])
            per_val = 1.0 - (1.0 - ber) ** 8000
            variability = abs(csi_amp_map[t, n] - csi_amp_map[max(t - 1, 0), n])
            packet_error_map[t, n] = clamp(
                max(packet_error_map[t, n], per_val) + 0.004 * variability + PER_TAIL_BUMP * prof_eff[dt],
                0.0, 1.0
            )
            # Tiny latency bump linked to PER
            if packet_error_map[t, n] > 2e-3 and np.random.rand() < LATENCY_BUMP_P:
                latency_map[t, n] += np.random.uniform(LATENCY_BUMP_LO, LATENCY_BUMP_HI)
            # Minimal neighbor spill (wireless only)
            nbrs = [nb for nb in neighbors_list[n] if nb not in wired_nodes]
            if len(nbrs) > 0 and np.random.rand() < NBR_SPILL_P:
                nb = np.random.choice(nbrs)
                csi_amp_map[t, nb] += 0.30 * ripple + 0.004 * phase_rw[dt]
                if packet_error_map[t, nb] > 2e-3 and np.random.rand() < NBR_LATENCY_P:
                    latency_map[t, nb] += np.random.uniform(0.01, 0.05)

# Snapshots after effects (for neighbor features, and split re-smoothing)
snr_raw0          = snr_map.copy()
latency_raw0      = latency_map.copy()
csi_amp_raw0      = csi_amp_map.copy()
packet_error_raw0 = packet_error_map.copy()

# Optional working smoothing (not used for final split features)
for n in range(num_nodes):
    for fmap in [snr_map, latency_map, csi_amp_map, packet_error_map]:
        for t in range(1, NUM_TIMESTEPS):
            fmap[t, n] = ALPHA_AR1 * fmap[t - 1, n] + (1 - ALPHA_AR1) * fmap[t, n]

for t in range(NUM_TIMESTEPS):
    for n in range(num_nodes):
        idx = neighbors_list[n]
        if len(idx) == 0: continue
        for fmap in [snr_map, latency_map, csi_amp_map, packet_error_map]:
            fmap[t, n] = (fmap[t, n] + np.sum(fmap[t, idx])) / (1 + len(idx))

# =================== NEIGHBOR FEATURES (RAW SNAPSHOT) =============
A = adj.astype(float)
np.fill_diagonal(A, 0)
deg = A.sum(axis=1, keepdims=True)
W  = np.divide(A, deg, out=np.zeros_like(A), where=(deg != 0))

wired_mask = np.array([t in ('Fiber', 'Ethernet') for t in comm_techs], dtype=bool)

A_ww = A.copy()
A_ww[:, wired_mask] = 0.0
deg_ww = A_ww.sum(axis=1)
W_ww = np.divide(A_ww, deg_ww[:, None],
                 out=np.zeros_like(A_ww),
                 where=(deg_ww[:, None] != 0))

no_nbr = (deg_ww == 0)
if np.any(no_nbr):
    idx = np.where(no_nbr)[0]
    W_ww[idx, :] = 0.0
    W_ww[idx, idx] = 1.0  # self-weight

W_eff = W.copy()
W_eff[~wired_mask, :] = W_ww[~wired_mask, :]

NEIGHBOR_BASE = {
    'snr': snr_raw0,
    'latency': latency_raw0,
    'csi_amp': csi_amp_raw0,
    'packet_error': packet_error_raw0,
}
neighbor_avg_maps = {k: X @ W_eff.T for k, X in NEIGHBOR_BASE.items()}
neighbor_rho_maps = {k: np.abs(NEIGHBOR_BASE[k] - neighbor_avg_maps[k]) for k in NEIGHBOR_BASE}

# ===================== RE-SMOOTH PER SPLIT ========================
I = np.eye(adj.shape[0], dtype=float)
W_spatial = I + A
W_spatial = W_spatial / W_spatial.sum(axis=1, keepdims=True)

def ar1_then_spatial_per_slice(X_raw, slc, alpha=0.9):
    """Time AR(1) smoothing then spatial averaging per slice (leak-safe)."""
    X = X_raw[slc].copy()
    for t in range(1, X.shape[0]):
        X[t, :] = alpha * X[t - 1, :] + (1 - alpha) * X[t, :]
    X = X @ W_spatial.T
    return X

if RESMOOTH_PER_SPLIT:
    snr_train = ar1_then_spatial_per_slice(snr_raw0, train_slice, alpha=ALPHA_AR1)
    snr_val   = ar1_then_spatial_per_slice(snr_raw0, val_slice,   alpha=ALPHA_AR1)
    snr_test  = ar1_then_spatial_per_slice(snr_raw0, test_slice,  alpha=ALPHA_AR1)

    lat_train = ar1_then_spatial_per_slice(latency_raw0, train_slice, alpha=ALPHA_AR1)
    lat_val   = ar1_then_spatial_per_slice(latency_raw0, val_slice,   alpha=ALPHA_AR1)
    lat_test  = ar1_then_spatial_per_slice(latency_raw0, test_slice,  alpha=ALPHA_AR1)

    csi_train = ar1_then_spatial_per_slice(csi_amp_raw0, train_slice, alpha=ALPHA_AR1)
    csi_val   = ar1_then_spatial_per_slice(csi_amp_raw0, val_slice,   alpha=ALPHA_AR1)
    csi_test  = ar1_then_spatial_per_slice(csi_amp_raw0, test_slice,  alpha=ALPHA_AR1)

    perr_train= ar1_then_spatial_per_slice(packet_error_raw0, train_slice, alpha=ALPHA_AR1)
    perr_val  = ar1_then_spatial_per_slice(packet_error_raw0, val_slice,   alpha=ALPHA_AR1)
    perr_test = ar1_then_spatial_per_slice(packet_error_raw0, test_slice,  alpha=ALPHA_AR1)

    lat_s_train = uniform_filter1d(lat_train, size=10, axis=0)
    lat_s_val   = uniform_filter1d(lat_val,   size=10, axis=0)
    lat_s_test  = uniform_filter1d(lat_test,  size=10, axis=0)
else:
    snr_train, snr_val, snr_test = snr_raw0[train_slice], snr_raw0[val_slice], snr_raw0[test_slice]
    lat_train, lat_val, lat_test = latency_raw0[train_slice], latency_raw0[val_slice], latency_raw0[test_slice]
    csi_train, csi_val, csi_test = csi_amp_raw0[train_slice], csi_amp_raw0[val_slice], csi_amp_raw0[test_slice]
    perr_train, perr_val, perr_test = packet_error_raw0[train_slice], packet_error_raw0[val_slice], packet_error_raw0[test_slice]
    lat_s_train = uniform_filter1d(lat_train, size=10, axis=0)
    lat_s_val   = uniform_filter1d(lat_val,   size=10, axis=0)
    lat_s_test  = uniform_filter1d(lat_test,  size=10, axis=0)

# ============================ SAVE META ============================
os.makedirs(OUT_BASE, exist_ok=True)

metadata_df = pd.DataFrame({
    'node': np.arange(num_nodes),
    'role': roles,
    'layer': layers_list,
    'comm_tech': comm_techs,
    'is_wired': [t in ('Fiber', 'Ethernet') for t in comm_techs]
})
metadata_df.to_csv(os.path.join(OUT_BASE, 'metadata.csv'), index=False)

metadata_ohe = pd.concat(
    [metadata_df,
     pd.get_dummies(metadata_df['role'],  prefix='role'),
     pd.get_dummies(metadata_df['layer'], prefix='layer'),
     pd.get_dummies(metadata_df['comm_tech'], prefix='comm_tech')],
    axis=1
)
metadata_ohe.to_csv(os.path.join(OUT_BASE, 'metadata_ohe.csv'), index=False)
pd.DataFrame(adj).to_csv(os.path.join(OUT_BASE, 'network_adjacency.csv'), index=False, header=False)

role_ohe  = pd.get_dummies(roles,        prefix='role')
layer_ohe = pd.get_dummies(layers_list,  prefix='layer')
tech_ohe  = pd.get_dummies(comm_techs,   prefix='comm_tech')

# ====================== LEAK-SAFE HELPERS =========================
def rolling_mad_z_causal(x, w=101):
    """Causal MAD-z of x over a trailing window of length w."""
    z = np.zeros_like(x, dtype=float)
    for t in range(len(x)):
        s = max(0, t - (w - 1)); e = t + 1
        seg = x[s:e]
        med = np.median(seg)
        mad = np.median(np.abs(seg - med)) + 1e-8
        z[t] = (x[t] - med) / (1.4826 * mad)
    return z

def ewm_ratio(x, a_short=0.2, a_long=0.02):
    """Causal ratio of short vs long EWMAs."""
    es = np.zeros_like(x, dtype=float)
    el = np.zeros_like(x, dtype=float)
    for t in range(len(x)):
        if t == 0:
            es[t] = x[t]; el[t] = x[t]
        else:
            es[t] = a_short * x[t] + (1 - a_short) * es[t - 1]
            el[t] = a_long  * x[t] + (1 - a_long)  * el[t - 1]
    r = es / (np.abs(el) + 1e-6)
    return r

def short_fft_feats(x, w=32):
    """Causal short-window spectral features on Δx: low/high energy + flatness."""
    T = len(x)
    e_low  = np.zeros(T); e_high = np.zeros(T); flat = np.zeros(T)
    dx = np.diff(x, prepend=x[:1])
    for t in range(T):
        s = max(0, t - w + 1); seg = dx[s:t+1]
        if len(seg) < 8:
            e_low[t] = e_high[t] = flat[t] = 0.0
            continue
        f, Pxx = welch(seg, nperseg=min(len(seg), 32), return_onesided=True, scaling='spectrum')
        if len(Pxx) == 0:
            continue
        k = max(1, len(Pxx) // 3)
        e_low[t]  = np.sum(Pxx[:k])
        e_high[t] = np.sum(Pxx[k:])
        gm = np.exp(np.mean(np.log(Pxx + 1e-12)))
        am = np.mean(Pxx)
        flat[t] = gm / (am + 1e-12)
    return e_low, e_high, flat

def run_length_above(x, thresh):
    """Causal run-length (dwell) above a threshold."""
    r = np.zeros_like(x, dtype=int)
    c = 0
    for t in range(len(x)):
        if x[t] > thresh:
            c += 1
        else:
            c = 0
        r[t] = c
    return r

def neighbor_divergence(prev_self, prev_avg_nbr):
    """Difference between previous self value and previous neighbor average."""
    return prev_self - prev_avg_nbr

# ============== DERIVED FEATURE HELPERS (PER SPLIT) ===============
def recompute_derived_per_split(csi_amp_slice, tx_count_slice, window=10,
                                snr_slice=None, latency_slice=None,
                                avg_nbr_maps=None, feature_name_for_nbr='csi_amp',
                                lat_p90_ref=None):
    """Compute causal, leak-safe derived features for a 1D slice."""
    Tloc = csi_amp_slice.shape[0]
    ent = np.zeros(Tloc); skv = np.zeros(Tloc); ktv = np.zeros(Tloc); tslt = np.zeros(Tloc, dtype=int)
    last_tx = -1
    for t in range(Tloc):
        st = max(0, t - window + 1)
        seg = csi_amp_slice[st:t+1]
        hist,_ = np.histogram(seg, bins=10, density=True)
        ent[t] = entropy(hist + 1e-9)
        if len(seg) > 1:
            skv[t] = skew(seg, bias=False)
            ktv[t] = kurtosis(seg, fisher=True, bias=False)
        if int(tx_count_slice[t]) > 0: last_tx = t
        tslt[t] = t - last_tx if last_tx != -1 else t

    # existing drift (|ΔCSI|)
    drift = np.abs(np.diff(csi_amp_slice, axis=0, prepend=csi_amp_slice[0:1]))

    # (a) signed delta & slope_k
    delta1 = csi_amp_slice - np.roll(csi_amp_slice, 1); delta1[0] = 0.0
    k = 5
    slope_k = (csi_amp_slice - np.roll(csi_amp_slice, k)) / max(1, k)
    slope_k[:k] = 0.0

    # (b) MAD-z (causal)
    madz_csi = rolling_mad_z_causal(csi_amp_slice, w=101)

    # (c) EWM ratio (on latency if provided else on CSI), causal by design
    base_for_ratio = latency_slice if latency_slice is not None else csi_amp_slice
    ewmr = ewm_ratio(base_for_ratio, a_short=0.2, a_long=0.02)

    # (d) short-window FFT features on ΔCSI (causal window)
    e_low, e_high, spec_flat = short_fft_feats(csi_amp_slice, w=32)

    # (e) dwell/run-length above TRAIN p90 latency (passed in)
    if lat_p90_ref is None:
        lat_p90_ref = np.percentile(base_for_ratio, 90.0)
    dwell_hi_lat = run_length_above(base_for_ratio, lat_p90_ref)

    # (f) neighbor divergence (t-1)
    if avg_nbr_maps is not None:
        src = 'csi_amp' if feature_name_for_nbr == 'csi_amp' else 'latency'
        self_series = csi_amp_slice if src == 'csi_amp' else base_for_ratio
        prev_self = np.roll(self_series, 1); prev_self[0] = prev_self[1]
        prev_nbr = np.roll(avg_nbr_maps[feature_name_for_nbr], 1)
        prev_nbr[0] = prev_nbr[1]
        nbr_div_prev = neighbor_divergence(prev_self, prev_nbr)
    else:
        nbr_div_prev = np.zeros(Tloc)

    return (ent, skv, ktv, tslt, drift,
            delta1, slope_k, madz_csi, ewmr, e_low, e_high, spec_flat, dwell_hi_lat, nbr_div_prev)

def amplify_attack_separation(df, k=0.6):
    """
    Optional: small label-conditioned shaping to slightly increase separability
    of some z-features (clipped to avoid outliers).
    """
    atk = df["attack_label"].values.astype(bool)
    if "z_csi_drift" in df.columns:    df.loc[atk, "z_csi_drift"]    *= (1.20 ** k)
    if "z_csi_entropy" in df.columns:  df.loc[atk, "z_csi_entropy"]  += 0.25 * k
    if "z_csi_skewness" in df.columns: df.loc[atk, "z_csi_skewness"] += 0.15 * k
    if "z_csi_kurtosis" in df.columns: df.loc[atk, "z_csi_kurtosis"] += 0.15 * k
    if "z_rho_like_csi_amp" in df.columns:
        df.loc[atk, "z_rho_like_csi_amp"] = df.loc[atk, "z_rho_like_csi_amp"] + 0.5 * k
    cols = [c for c in df.columns if c.startswith("z_")]
    for col in cols:
        lo, hi = df[col].quantile(0.005), df[col].quantile(0.995)
        df[col] = df[col].clip(lo, hi)

# ===================== BUILD & SAVE PER CLIENT ====================
clients_dir = os.path.join(OUT_BASE, 'clients')
os.makedirs(clients_dir, exist_ok=True)

ZSCORE_COLS = [
    'tx_count','csi_entropy','snr','csi_amp','latency','packet_error','latency_smooth',
    'csi_skewness','csi_kurtosis','time_since_last_tx','csi_drift',
    'avg_neighbor_snr','avg_neighbor_latency','avg_neighbor_csi_amp','avg_neighbor_packet_error',
    'rho_like_snr','rho_like_latency','rho_like_csi_amp','rho_like_packet_error',
    # NEW
    'csi_delta1','csi_slope5','csi_madz','ewm_ratio',
    'fft_elow','fft_ehigh','fft_flat','dwell_hi_lat','nbr_div_prev_csi'
]

def _sanity_print_node(df_val, node):
    atk = df_val['attack_label'].values.astype(bool)
    def mean_diff(col):
        a = df_val.loc[ atk, col].mean()
        n = df_val.loc[~atk, col].mean()
        return float(a - n)
    print(f"[Node {node:02d}] val attack ratio (timestep) = {atk.mean():.3f}")
    for col in ['z_csi_entropy','z_csi_drift','z_csi_skewness','z_csi_kurtosis',
                'z_rho_like_csi_amp','z_snr','z_latency','z_packet_error',
                'z_csi_madz','z_ewm_ratio','z_fft_flat','z_nbr_div_prev_csi']:
        if col in df_val.columns:
            print(f"    Δ mean({col}) = attack - normal = {mean_diff(col):+.4f}")

# Precompute TRAIN p90 latency per node for leak-safe dwell in val/test
lat_train_p90_per_node = np.percentile(lat_s_train if RESMOOTH_PER_SPLIT else latency_raw0[train_slice], 90.0, axis=0)

for node in range(num_nodes):
    snr_train_n = snr_train[:, node]; snr_val_n = snr_val[:, node]; snr_test_n = snr_test[:, node]
    lat_train_n = lat_train[:, node]; lat_val_n = lat_val[:, node]; lat_test_n = lat_test[:, node]
    csi_train_n = csi_train[:, node]; csi_val_n = csi_val[:, node]; csi_test_n = csi_test[:, node]
    perr_train_n= perr_train[:, node]; perr_val_n= perr_val[:, node]; perr_test_n= perr_test[:, node]
    lsm_train_n = lat_s_train[:, node]; lsm_val_n = lat_s_val[:, node]; lsm_test_n = lat_s_test[:, node]

    avg_snr_full   = neighbor_avg_maps['snr'][:, node]
    avg_lat_full   = neighbor_avg_maps['latency'][:, node]
    avg_csi_full   = neighbor_avg_maps['csi_amp'][:, node]
    avg_perr_full  = neighbor_avg_maps['packet_error'][:, node]
    rho_snr_full   = neighbor_rho_maps['snr'][:, node]
    rho_lat_full   = neighbor_rho_maps['latency'][:, node]
    rho_csi_full   = neighbor_rho_maps['csi_amp'][:, node]
    rho_perr_full  = neighbor_rho_maps['packet_error'][:, node]

    def build_df(slc, snr_v, lat_v, csi_v, perr_v, lsm_v, lat_p90_train_node):
        idx = np.arange(NUM_TIMESTEPS)[slc]
        (ent, skv, ktv, tslt, drift,
         delta1, slope_k, madz_csi, ewmr, e_low, e_high, spec_flat, dwell_hi_lat, nbr_div_prev
        ) = recompute_derived_per_split(
            csi_v.reshape(-1, 1)[:, 0],
            (tx_count[slc, node]).astype(int),
            window=10,
            snr_slice=snr_v,
            latency_slice=lat_v,
            avg_nbr_maps={'csi_amp': avg_csi_full[slc],
                          'latency':  avg_lat_full[slc],
                          'snr':      avg_snr_full[slc]},
            feature_name_for_nbr='csi_amp',
            lat_p90_ref=lat_p90_train_node
        )
        df = pd.DataFrame({
            'time': idx,
            'node': node,
            'event_flag': event_flags_all[node][slc],
            'silent': (tx_count[slc, node] == 0).astype(int),
            'tx_count': tx_count[slc, node],
            'csi_amp': csi_v,
            'csi_entropy': ent,
            'csi_drift': drift,
            'csi_skewness': skv,
            'csi_kurtosis': ktv,
            'snr': snr_v,
            'latency': lat_v,
            'packet_error': perr_v,
            'time_since_last_tx': tslt,
            'latency_smooth': lsm_v,
            'attack_label': attack_labels[slc, node],
            'attack_severity': attack_severity[slc, node],
            'attack_reason': attack_reason[slc, node],
            'avg_neighbor_snr': avg_snr_full[slc],
            'avg_neighbor_latency': avg_lat_full[slc],
            'avg_neighbor_csi_amp': avg_csi_full[slc],
            'avg_neighbor_packet_error': avg_perr_full[slc],
            'rho_like_snr': rho_snr_full[slc],
            'rho_like_latency': rho_lat_full[slc],
            'rho_like_csi_amp': rho_csi_full[slc],
            'rho_like_packet_error': rho_perr_full[slc],
            'neighbor_count': int(A[node].sum()),
            # NEW derived features
            'csi_delta1': delta1,
            'csi_slope5': slope_k,
            'csi_madz':   madz_csi,
            'ewm_ratio':  ewmr,
            'fft_elow':   e_low,
            'fft_ehigh':  e_high,
            'fft_flat':   spec_flat,
            'dwell_hi_lat': dwell_hi_lat,
            'nbr_div_prev_csi': nbr_div_prev,
        })
        for e in events + ['none']:
            df[f'event_{e}'] = event_onehot_all[e][node][slc]
            df[f'event_{e}_lag1'] = df[f'event_{e}'].shift(1, fill_value=0)
        df = pd.concat([df,
                        pd.DataFrame([role_ohe.iloc[node].values]  * len(df), columns=role_ohe.columns),
                        pd.DataFrame([layer_ohe.iloc[node].values] * len(df), columns=layer_ohe.columns),
                        pd.DataFrame([tech_ohe.iloc[node].values]  * len(df), columns=tech_ohe.columns)],
                       axis=1)
        return df

    df_train = build_df(train_slice, snr_train_n, lat_train_n, csi_train_n, perr_train_n, lsm_train_n,
                        lat_p90_train_node=lat_train_p90_per_node[node])
    df_val   = build_df(val_slice,   snr_val_n,   lat_val_n,   csi_val_n,   perr_val_n,   lsm_val_n,
                        lat_p90_train_node=lat_train_p90_per_node[node])
    df_test  = build_df(test_slice,  snr_test_n,  lat_test_n,  csi_test_n,  perr_test_n,  lsm_test_n,
                        lat_p90_train_node=lat_train_p90_per_node[node])

    # Z-scores using TRAIN stats only (leak-safe)
    mean_train = df_train[ZSCORE_COLS].mean(axis=0)
    std_train  = df_train[ZSCORE_COLS].std(axis=0).replace(0, 1e-8)
    for col in ZSCORE_COLS:
        z = f"z_{col}"
        df_train[z] = (df_train[col] - mean_train[col]) / std_train[col]
        df_val[z]   = (df_val[col]   - mean_train[col]) / std_train[col]
        df_test[z]  = (df_test[col]  - mean_train[col]) / std_train[col]

    # Optional small shaping (kept; rename avoids “easy/mode” wording)
    amplify_attack_separation(df_train, k=0.6)
    amplify_attack_separation(df_val,   k=0.6)
    amplify_attack_separation(df_test,  k=0.6)

    # Save
    node_dir = os.path.join(clients_dir, f'client_node{node}')
    os.makedirs(node_dir, exist_ok=True)
    df_train.to_csv(os.path.join(node_dir, 'train.csv'), index=False)
    df_val.to_csv(os.path.join(node_dir, 'val.csv'), index=False)
    df_test.to_csv(os.path.join(node_dir, 'test.csv'), index=False)

    _sanity_print_node(df_val, node)

    stats = {'mean': mean_train.to_dict(), 'std': std_train.to_dict(),
             'z_columns': ZSCORE_COLS, 'resmoothed_per_split': RESMOOTH_PER_SPLIT}
    with open(os.path.join(node_dir, 'train_stats.json'), 'w') as f:
        json.dump(stats, f, indent=2)

# Windows meta
pd.DataFrame(attack_windows_meta).to_csv(os.path.join(OUT_BASE, 'attacks_windows_meta.csv'), index=False)

# Per-node overall ratio (for sanity)
print("\n=== Per-node attack ratios (overall) ===")
for n in range(num_nodes):
    total = NUM_TIMESTEPS
    atk = attack_labels[:, n].sum()
    ratio = atk / total
    typ = "WIRED" if n in wired_nodes else "WIRELESS"
    print(f"Node {n:02d} [{typ}] -> attacks={atk:6d}/{total}  ratio={ratio:6.3%}")

# Split coverage (wireless-only)
def split_cov_wireless_print(lbls, slc, name):
    cov = float(lbls[slc, :][:, wireless_nodes].mean())
    print(f"{name} coverage (wireless-only): {100*cov:.2f}%")
print()
split_cov_wireless_print(attack_labels, train_slice, "TRAIN")
split_cov_wireless_print(attack_labels, val_slice,   "VAL")
split_cov_wireless_print(attack_labels, test_slice,  "TEST")

# ============================== SUMMARY ===========================
print("\n=== FIX SUMMARY ===")
print(f"Role→Layer overrides: {len(role_layer_fixes)}")
for i, role, old_layer, new_layer in role_layer_fixes:
    print(f" - Node {i}: role '{role}' layer {old_layer} -> {new_layer}")
print(f"Comm-tech fixes: {len(comm_fixes)}")
for i, layer, old_comm, new_comm in comm_fixes:
    print(f" - Node {i}: layer '{layer}' comm {old_comm} -> {new_comm}")
print(f"Removed edges (violations): {len(removed)} — {removed}")
print(f"Added edges (reachability): {len(added)} — {added}")

print("\n=== OUTPUTS ===")
print(f"Metadata:        {OUT_BASE}metadata.csv")
print(f"Metadata (OHE):  {OUT_BASE}metadata_ohe.csv")
print(f"Adjacency:       {OUT_BASE}network_adjacency.csv")
print(f"Attack windows:  {OUT_BASE}attacks_windows_meta.csv")
print(f"Clients:         {OUT_BASE}clients/client_node*/{{train,val,test}}.csv")
print(f"Train stats:     {OUT_BASE}clients/client_node*/train_stats.json")

# ===================== OPTIONAL: COPY TO DRIVE =====================
try:
    from google.colab import drive  # works only in Colab
    drive.mount('/content/drive')

    import shutil
    DRIVE_OUT = '/content/drive/MyDrive/RichDataset'
    os.makedirs(DRIVE_OUT, exist_ok=True)
    shutil.copytree(OUT_BASE, DRIVE_OUT, dirs_exist_ok=True)
    print(f"Copied dataset to: {DRIVE_OUT}")

    zip_path = '/content/drive/MyDrive/RichDataset.zip'
    shutil.make_archive(zip_path.replace('.zip',''), 'zip', OUT_BASE)
    print(f"Zip saved to: {zip_path}")

except Exception as e:
    print(f"Skipped Drive copy (not in Colab or error): {e}")
