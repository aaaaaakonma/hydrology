"""Run the main hydrology-coupled eroder on full 1024x1024 procgen/orogeny_raw.npz."""
import argparse
import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from droplet_hydrology.depression_tree import build_depression_tree  # noqa: E402
from droplet_hydrology.hybrid_eroder import run_hybrid_eroder  # noqa: E402


def make_preview(z0, z1, hydro_final, sea_level, cell_spacing, out_png, label="Hybrid Momentum-Coupled"):
    ls = LightSource(azdeg=315, altdeg=35)
    fig, axes = plt.subplots(2, 2, figsize=(14, 13), dpi=150)

    # 1. Raw hillshade
    hs0 = ls.hillshade(z0, vert_exag=2.0, dx=cell_spacing, dy=cell_spacing)
    axes[0, 0].imshow(hs0, cmap="gray")
    axes[0, 0].contour(z0, levels=[sea_level], colors=["#1f77b4"], linewidths=0.7)
    axes[0, 0].set_title("Raw orogeny_raw.npz (1024x1024)")
    axes[0, 0].axis("off")

    # 2. Eroded hillshade + ocean/lake contours
    hs1 = ls.hillshade(z1, vert_exag=2.0, dx=cell_spacing, dy=cell_spacing)
    axes[0, 1].imshow(hs1, cmap="gray")
    axes[0, 1].contour(z1, levels=[sea_level], colors=["#1f77b4"], linewidths=0.7)
    axes[0, 1].set_title(f"{label} Eroded (k=2.5, zero relaxation)")
    axes[0, 1].axis("off")

    # 3. Elevation difference dz = z1 - z0 (erosion blue, deposition red)
    dz = z1 - z0
    vmax = max(float(np.percentile(np.abs(dz), 99.5)), 0.1)
    im = axes[1, 0].imshow(dz, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    fig.colorbar(im, ax=axes[1, 0], fraction=0.046, pad=0.04, label="dz (m)")
    axes[1, 0].set_title(f"Net Elevation Change dz (min={dz.min():.2f}, max={dz.max():.2f} m)")
    axes[1, 0].axis("off")

    # 4. Coupled log10(Q_grid) + lakes
    Q = hydro_final["Q_grid"]
    lq = np.log10(np.maximum(Q, 1.0))
    lq_masked = np.ma.masked_where(z1 <= sea_level, lq)
    axes[1, 1].imshow(hs1, cmap="gray", alpha=0.55)
    imq = axes[1, 1].imshow(lq_masked, cmap="Blues", vmin=0.0, vmax=max(float(lq.max()), 1.0), alpha=0.85)
    term_lakes = np.ma.masked_where(hydro_final["sink_basin"] < 0, np.ones_like(z1))
    axes[1, 1].imshow(term_lakes, cmap="autumn", alpha=0.7)
    fig.colorbar(imq, ax=axes[1, 1], fraction=0.046, pad=0.04, label="log10(Q)")
    axes[1, 1].set_title("Coupled Discharge Q_grid + Closed Terminal Lakes")
    axes[1, 1].axis("off")

    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Run the hydrology-coupled eroder on orogeny_raw.npz.")
    parser.parse_args()

    t0 = time.time()
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    in_path = os.path.join(root_dir, "procgen", "orogeny_raw.npz")
    out_npz = os.path.join(root_dir, "procgen", "orogeny_eroded_k25.npz")
    out_png = os.path.join(root_dir, "procgen", "orogeny_eroded_preview.png")

    d = np.load(in_path)
    z0 = d["elevation"].astype(np.float64)
    dx = float(d["cell_spacing"])
    sl = float(d["sea_level"])

    print(f"Loaded {in_path}: shape={z0.shape}, dx={dx}, sea_level={sl}", flush=True)
    om0 = z0 <= sl
    tree0 = build_depression_tree(z0, outlet_mask=om0)
    vols0 = np.array([tree0["nodes"][r]["V_exact_spill"] for r in tree0["root_basins"]], dtype=np.float64)
    print(f"Raw roots={len(vols0)}, micro(V<=2)={int((vols0<=2).sum())}, tot_V={vols0.sum():.1f}", flush=True)

    res = run_hybrid_eroder(
        z0,
        cell_spacing=dx,
        sea_level=sl,
        k=2.5,
        c_brune=1.0,
        n_epochs=3,
        batches_per_epoch=12,
        batch_size=20000,
        K_cap=0.035,
        m_q=0.35,
        m_er=-0.5,
        erode_rate=0.28,
        dep_rate=0.15,
        max_erode_step=0.05,
        seed=42,
        verbose=True,
    )
    title_label = "Hybrid Momentum-Coupled"

    z1 = res["z"]
    hf = res["hydro_final"]
    tree1 = hf["tree"]
    vols1 = np.array([tree1["nodes"][r]["V_exact_spill"] for r in tree1["root_basins"]], dtype=np.float64)
    closure = res["history"][-1]["mass_closure_rel"]
    max_ocean = float(z1[om0].max())
    dz = z1 - z0

    print(
        f"\nFinal summary ({time.time()-t0:.1f}s): closure={closure:.2e} | "
        f"roots: {len(vols0)}->{len(vols1)} | micro(V<=2): {int((vols0<=2).sum())}->{int((vols1<=2).sum())} | "
        f"tot_V: {vols0.sum():.1f}->{vols1.sum():.1f} | max_ocean={max_ocean:.4f}",
        flush=True,
    )
    print(
        f"dz range: [{dz.min():.3f}, {dz.max():.3f}] m | "
        f"eroded={res['total_eroded']:.1f}, dep(hill={res['total_hillslope_dep']:.1f}, "
        f"lake={res['total_lake_dep']:.1f}, coast={res['total_coastal_dep']:.1f}), exit={res['total_sed_exited']:.1f}",
        flush=True,
    )

    save_kwargs = dict(
        elevation=z1,
        cell_spacing=np.float64(dx),
        sea_level=np.float64(sl),
        k=np.float64(2.5),
        Q_grid=hf["Q_grid"],
        sink_basin=hf["sink_basin"],
        z_eff=hf["z_eff"],
    )
    if "v_f" in res:
        save_kwargs["v_f"] = res["v_f"]
        save_kwargs["h_f"] = res["h_f"]
        save_kwargs["q_f"] = res["q_f"]
    np.savez_compressed(out_npz, **save_kwargs)
    make_preview(z0, z1, hf, sl, dx, out_png, label=title_label)
    print(f"Saved {out_npz} and {out_png}", flush=True)


if __name__ == "__main__":
    main()
