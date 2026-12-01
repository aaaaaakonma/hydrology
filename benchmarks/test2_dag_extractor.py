"""Test 2: Direct Polyline/DAG Extraction vs MFD/D8 on real DEMs (Jacksboro, Canyon, Floodplain, Fan)."""
import os
import sys
import time
from collections import deque
import numpy as np
from scipy import ndimage as ndi

_BENCH = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_BENCH)
_EXT = os.path.join(_ROOT, "droplet_extraction_code__1_")
for _p in (_ROOT, _EXT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from droplet_hydrology import sim  # noqa: E402
sys.modules.setdefault("sim", sim)
from diag4 import mfd_field  # noqa: E402
from droplet_hydrology.dem_loader import load_dem_suite  # noqa: E402

NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def d8_and_mfd(zf):
    H, W = zf.shape
    order = np.argsort(-zf.ravel(), kind="stable")

    def accum(mode):
        A = np.ones((H, W), np.float64)
        Af = A.ravel()
        slopes = np.zeros((8, H, W), np.float64)
        targets = np.full((8, H, W), -1, np.int64)
        idx = np.arange(H * W).reshape(H, W)
        for k, (dr, dc) in enumerate(NB):
            r0, r1 = max(0, -dr), H - max(0, dr)
            c0, c1 = max(0, -dc), W - max(0, dc)
            d = np.hypot(dr, dc)
            s = np.zeros((H, W), np.float64)
            s[r0:r1, c0:c1] = np.maximum(
                (zf[r0:r1, c0:c1] - zf[r0 + dr : r1 + dr, c0 + dc : c1 + dc]) / d, 0.0
            )
            slopes[k] = s
            targets[k, r0:r1, c0:c1] = idx[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        if mode == "d8":
            sm = slopes.max(axis=0)
            W8 = np.where((slopes == sm[None]) & (sm[None] > 0), 1.0, 0.0)
        else:
            W8 = slopes**1.1
        ws = W8.sum(axis=0)
        ws[ws == 0] = 1.0
        W8 /= ws[None]
        W8f = W8.reshape(8, -1)
        Tf = targets.reshape(8, -1)
        for f in order:
            af = Af[f]
            for k in range(8):
                w = W8f[k, f]
                if w > 0:
                    Af[Tf[k, f]] += af * w
        return A

    # D8 outlet map via pointer jumping
    best = np.full((H, W), -1)
    bs = np.zeros((H, W))
    for k, (dr, dc) in enumerate(NB):
        sh = np.full((H, W), np.inf)
        r0, r1 = max(0, -dr), H - max(0, dr)
        c0, c1 = max(0, -dc), W - max(0, dc)
        sh[r0:r1, c0:c1] = zf[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        s = (zf - sh) / np.hypot(dr, dc)
        m = s > bs
        bs[m] = s[m]
        best[m] = k
    idx = np.arange(H * W).reshape(H, W)
    dr_ = np.array([n[0] for n in NB] + [0])
    dc_ = np.array([n[1] for n in NB] + [0])
    tr = np.clip(np.arange(H)[:, None] + dr_[best], 0, H - 1)
    tc = np.clip(np.arange(W)[None, :] + dc_[best], 0, W - 1)
    edge = np.zeros((H, W), bool)
    edge[0] = edge[-1] = True
    edge[:, 0] = edge[:, -1] = True
    nxt = np.where(edge | (best < 0), idx, tr * W + tc).ravel()
    for _ in range(20):
        nxt = nxt[nxt]
    return accum("d8"), accum("mfd"), nxt.reshape(H, W)


def run_dag_extraction(zf, p=2.0, step=0.25, S=4, dot_thresh=0.7, maxsteps=20000, seed=0):
    t0 = time.time()
    H, W = zf.shape
    SH, SW = H * S, W * S
    vx, vy = mfd_field(zf, p)
    rng = np.random.default_rng(seed)
    rr, cc = np.mgrid[0:H, 0:W]
    px = np.clip((cc + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0, W - 1)
    py = np.clip((rr + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0, H - 1)
    N = px.size

    def cell(x, y):
        return (
            np.clip(((y + 0.5) * S).astype(np.int64), 0, SH - 1) * SW
            + np.clip(((x + 0.5) * S).astype(np.int64), 0, SW - 1)
        )

    def at_edge(x, y):
        r = np.rint(y)
        c = np.rint(x)
        return (r <= 0) | (r >= H - 1) | (c <= 0) | (c >= W - 1)

    # Dynamic buffers for DAG nodes
    cap = N * 2
    node_x = np.empty(cap, np.float32)
    node_y = np.empty(cap, np.float32)
    node_hx = np.empty(cap, np.float32)
    node_hy = np.empty(cap, np.float32)
    node_next = np.full(cap, -1, np.int32)
    node_w = np.zeros(cap, np.float64)
    node_edge = np.zeros(cap, bool)
    n_nodes = 0

    def ensure_cap(need):
        nonlocal cap, node_x, node_y, node_hx, node_hy, node_next, node_w, node_edge
        if n_nodes + need <= cap:
            return
        new_cap = max(cap * 2, n_nodes + need + 1024)
        for arr_name, val in [
            ("node_x", 0), ("node_y", 0), ("node_hx", 0), ("node_hy", 0),
            ("node_next", -1), ("node_w", 0), ("node_edge", False),
        ]:
            old = locals_map = None
        node_x = np.resize(node_x, new_cap)
        node_y = np.resize(node_y, new_cap)
        node_hx = np.resize(node_hx, new_cap)
        node_hy = np.resize(node_hy, new_cap)
        nn = np.full(new_cap, -1, np.int32)
        nn[:cap] = node_next
        node_next = nn
        nw = np.zeros(new_cap, np.float64)
        nw[:cap] = node_w
        node_w = nw
        ne = np.zeros(new_cap, bool)
        ne[:cap] = node_edge
        node_edge = ne
        cap = new_cap

    subgrid_node = np.full(SH * SW, -1, np.int32)
    droplet_root = np.full(N, -1, np.int32)

    # Initial heading at spawn
    a0 = sim.bilin(vx, px, py)
    b0 = sim.bilin(vy, px, py)
    m0 = np.hypot(a0, b0)
    m0[m0 < 1e-9] = 1.0
    hx0, hy0 = a0 / m0, b0 / m0
    c0 = cell(px, py)
    e0 = at_edge(px, py)

    # Spawn root node per unique sub-cell (or attach to existing if already occupied & aligned)
    _, uniq_i, inv_i = np.unique(c0, return_index=True, return_inverse=True)
    ensure_cap(uniq_i.size)
    r_ids = np.arange(n_nodes, n_nodes + uniq_i.size, dtype=np.int32)
    node_x[r_ids] = px[uniq_i]
    node_y[r_ids] = py[uniq_i]
    node_hx[r_ids] = hx0[uniq_i]
    node_hy[r_ids] = hy0[uniq_i]
    node_edge[r_ids] = e0[uniq_i]
    n_nodes += uniq_i.size
    subgrid_node[c0[uniq_i]] = r_ids
    droplet_root[:] = r_ids[inv_i]
    np.add.at(node_w, droplet_root, 1.0)

    # Only unique interior sub-cell seeds need to keep tracing!
    active_ids = np.where(~e0[uniq_i])[0]
    cur_node = r_ids[active_ids]
    apx = px[uniq_i[active_ids]].copy()
    apy = py[uniq_i[active_ids]].copy()
    alast = c0[uniq_i[active_ids]].copy()
    total_steps = 0

    for t in range(maxsteps):
        if cur_node.size == 0:
            break
        total_steps += cur_node.size
        a = sim.bilin(vx, apx, apy)
        b = sim.bilin(vy, apx, apy)
        m = np.hypot(a, b)
        stall = m < 1e-9
        m[stall] = 1.0
        hx, hy = a / m, b / m
        apx = np.where(stall, apx, apx + step * hx)
        apy = np.where(stall, apy, apy + step * hy)
        out = at_edge(apx, apy)
        c = cell(apx, apy)

        # Entered a new sub-cell?
        moved = (c != alast) & (~stall)
        # Check if entered an already-occupied sub-cell with aligned heading
        ex_node = np.where(moved, subgrid_node[c], -1)
        has_ex = ex_node >= 0
        aligned = np.zeros(cur_node.size, dtype=bool)
        if has_ex.any():
            en = ex_node[has_ex]
            dot = hx[has_ex] * node_hx[en] + hy[has_ex] * node_hy[en]
            aligned[has_ex] = dot > dot_thresh

        # Merge aligned hits onto existing node and retire them!
        merge_mask = moved & aligned
        if merge_mask.any():
            node_next[cur_node[merge_mask]] = ex_node[merge_mask]

        # Droplets that moved into a new sub-cell and did NOT merge onto an existing node
        need_new = moved & (~merge_mask)
        stay = (~moved) & (~out) & (~stall)

        if need_new.any():
            nn_idx = np.where(need_new)[0]
            nc = c[nn_idx]
            # Deduplicate within this step so at most 1 active path continues per newly-claimed sub-cell
            _, u_pos, u_inv = np.unique(nc, return_index=True, return_inverse=True)
            ensure_cap(u_pos.size)
            new_ids = np.arange(n_nodes, n_nodes + u_pos.size, dtype=np.int32)
            src = nn_idx[u_pos]
            node_x[new_ids] = apx[src]
            node_y[new_ids] = apy[src]
            node_hx[new_ids] = hx[src]
            node_hy[new_ids] = hy[src]
            node_edge[new_ids] = out[src]
            n_nodes += u_pos.size
            # Only overwrite subgrid_node if it was empty (preserve original occupant if heading differed)
            empty_c = subgrid_node[nc[u_pos]] < 0
            subgrid_node[nc[u_pos][empty_c]] = new_ids[empty_c]
            # Link all moving droplets in this step to the newly created node
            node_next[cur_node[nn_idx]] = new_ids[u_inv]

            # Continue only the unique non-edge winners + staying droplets
            keep_new = src[~out[src]]
            keep_new_nodes = new_ids[~out[src]]
        else:
            keep_new = np.empty(0, dtype=np.int64)
            keep_new_nodes = np.empty(0, dtype=np.int32)

        # Edge hits for droplets that didn't move to a new sub-cell
        if (out & (~moved)).any():
            node_edge[cur_node[out & (~moved)]] = True

        stay_idx = np.where(stay)[0]
        next_idx = np.concatenate([stay_idx, keep_new])
        cur_node = np.concatenate([cur_node[stay_idx], keep_new_nodes])
        apx = apx[next_idx]
        apy = apy[next_idx]
        alast = c[next_idx]

    # Trim node arrays
    node_x = node_x[:n_nodes]
    node_y = node_y[:n_nodes]
    node_next = node_next[:n_nodes]
    node_w = node_w[:n_nodes]
    node_edge = node_edge[:n_nodes]

    # Topological Q accumulation (Kahn's algorithm; detects any cycles!)
    indeg = np.zeros(n_nodes, np.int32)
    valid_e = node_next >= 0
    np.add.at(indeg, node_next[valid_e], 1)
    q = deque(np.where(indeg == 0)[0].tolist())
    Q = node_w.copy()
    visited = 0
    while q:
        u = q.popleft()
        visited += 1
        v = int(node_next[u])
        if v >= 0:
            Q[v] += Q[u]
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    # Pointer jumping to find outlet of every node (for D8 outlet comparison)
    term = node_next < 0
    nx = np.where(term, np.arange(n_nodes, dtype=np.int32), node_next)
    for _ in range(20):
        nx = nx[nx]
    # Check cycle-free reachability
    reaches_term = term[nx]
    reaches_edge = reaches_term & node_edge[nx]

    elapsed = time.time() - t0
    return dict(
        elapsed=elapsed,
        n_nodes=n_nodes,
        total_steps=total_steps,
        cycle_frac=1.0 - visited / max(n_nodes, 1),
        node_x=node_x,
        node_y=node_y,
        node_next=node_next,
        node_edge=node_edge,
        Q=Q,
        droplet_root=droplet_root,
        nx=nx,
        reaches_term=reaches_term,
        reaches_edge=reaches_edge,
    )


def eval_dem(name, z, dot_thresh=0.7):
    zf = sim.priority_flood_eps(z, eps=1e-3)
    H, W = zf.shape
    d8, mfd, d8_out = d8_and_mfd(zf)
    res = run_dag_extraction(zf, dot_thresh=dot_thresh)
    Q = res["Q"]
    dn = res["node_next"]
    lk = dn >= 0
    r_mono = Q[dn[lk]] / np.maximum(Q[lk], 1e-9)

    # Keep Q >= 100 network
    keep = Q >= 100
    k_idx = np.where(keep)[0]
    dn_k = np.where(dn[k_idx] >= 0, dn[k_idx], -1)
    term_k = dn_k < 0
    bd = np.minimum.reduce(
        [res["node_y"][k_idx], H - 1 - res["node_y"][k_idx], res["node_x"][k_idx], W - 1 - res["node_x"][k_idx]]
    )
    dead_int = int((term_k & (bd > 3)).sum())

    # D8 outlet agreement (within 3 perimeter cells)
    P = 2 * (W - 1) + 2 * (H - 1)

    def perim(r, c):
        return np.where(
            r <= 0,
            c,
            np.where(c >= W - 1, (W - 1) + r, np.where(r >= H - 1, (W - 1) + (H - 1) + ((W - 1) - c), 2 * (W - 1) + (H - 1) + ((H - 1) - r))),
        )

    roots = res["droplet_root"]
    end_nodes = res["nx"][roots]
    ok_d = res["reaches_edge"][roots]
    ex_x = np.clip(np.rint(res["node_x"][end_nodes[ok_d]]), 0, W - 1)
    ex_y = np.clip(np.rint(res["node_y"][end_nodes[ok_d]]), 0, H - 1)
    o8 = d8_out.ravel()[ok_d]
    o8r, o8c = o8 // W, o8 % W
    pd = np.abs(perim(ex_y, ex_x) - perim(o8r, o8c))
    pd = np.minimum(pd, P - pd)
    d8_agree3 = (pd <= 3).mean()

    # Pointwise & max3x3 Q / D8 and Q / MFD for Q >= 100
    ci = np.clip(np.rint(res["node_y"][k_idx]).astype(int), 0, H - 1)
    cj = np.clip(np.rint(res["node_x"][k_idx]).astype(int), 0, W - 1)
    qk = Q[k_idx]
    mfd_3 = ndi.maximum_filter(mfd, 3)[ci, cj]
    d8_3 = ndi.maximum_filter(d8, 3)[ci, cj]
    rm3 = qk / np.maximum(mfd_3, 1.0)
    rd3 = qk / np.maximum(d8_3, 1.0)
    rd1 = qk / np.maximum(d8[ci, cj], 1.0)

    print(
        f"[{name:10s}] dot>{dot_thresh} | {res['elapsed']:4.2f}s | nodes={res['n_nodes']:6d} | steps={res['total_steps']:8d} | "
        f"cycles={res['cycle_frac']*100:.3f}% | reaches_edge={res['reaches_edge'].mean()*100:.2f}% | "
        f"dead_int(Q>=100)={dead_int} | mono<0.9={(r_mono<0.9).mean()*100:.3f}% | D8_agree<=3={d8_agree3*100:.2f}%"
    )
    for lo, hi in [(100, 300), (300, 1000), (1000, 3000), (3000, 10000), (10000, 1e9)]:
        m = (qk >= lo) & (qk < hi)
        if not m.any():
            continue
        print(
            f"    [{lo:>5},{hi:>8.0f}) n={m.sum():6d} | Q/MFD(3x3)={np.median(rm3[m]):.2f} [{np.percentile(rm3[m],10):.2f},{np.percentile(rm3[m],90):.2f}] | "
            f"Q/D8(3x3)={np.median(rd3[m]):.2f} [{np.percentile(rd3[m],10):.2f},{np.percentile(rd3[m],90):.2f}] | "
            f"Q/D8(1x1)={np.median(rd1[m]):.2f}"
        )


if __name__ == "__main__":
    dems = load_dem_suite()
    for dot in (0.5, 0.7, 0.85):
        print(f"\n--- dot_thresh = {dot} ---")
        eval_dem("jacksboro", dems["jacksboro"], dot_thresh=dot)
    print("\n--- All real DEMs at dot_thresh = 0.7 ---")
    for name in ("canyon_az", "meander_ms", "fan_nv"):
        eval_dem(name, dems[name], dot_thresh=0.7)
