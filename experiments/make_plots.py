"""Generate publication-grade matplotlib figures from results_idp_fluxcno.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def main():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping PNG generation.")
        return

    res_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "results_idp_fluxcno.json"
    out_dir = res_path.parent / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(res_path.read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.dpi": 160,
    })

    # 1. Wall-Clock Pareto Frontier (H2)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    by_method = {}
    for row in data.get("classical_baselines", []):
        by_method.setdefault(row["method"], []).append((row["total_ms"], row["rel_l2"], row["grid"]))
    for m, pts in by_method.items():
        pts.sort()
        ax.loglog([p[0] for p in pts], [p[1] for p in pts], "o--", label=f"{m} (classical)", alpha=0.85)
    for m_target, marker in [
        ("IDP-FluxCNO", "s"), ("Hybrid-Local-CNO", "D"), ("IDP-FluxUNet", "^"),
        ("IDP-FluxFNO", "v"), ("IDP-FluxCNO-recon", "*"),
    ]:
        pts = [(r["total_ms"], r["rel_l2"], r["grid"]) for r in data.get("neural_eval", []) if r["method"] == m_target and np.isfinite(r["rel_l2"])]
        if pts:
            pts.sort()
            ax.loglog([p[0] for p in pts], [p[1] for p in pts], f"{marker}-", markersize=7, linewidth=2.0, label=m_target)
    ax.set_xlabel("Total GPU Wall-Clock Time per Trajectory (ms)")
    ax.set_ylabel("Relative $L_2$ Error vs WENO5-Z Reference")
    ax.set_title("Wall-Clock Pareto Frontier (2D Compressible Euler, GPU)")
    ax.legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_wallclock_pareto.png")
    plt.close(fig)

    # 2. Zero-Shot Cross-Resolution Generalization (64 -> 128 -> 256)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    res_list = [64, 128, 256]
    for m_target in ["IDP-FluxUNet", "IDP-FluxFNO", "IDP-FluxCNO", "IDP-FluxCNO-unshifted", "Hybrid-Local-CNO", "IDP-FluxCNO-raw", "IDP-FluxCNO-recon"]:
        rows = {r["grid"]: r for r in data.get("neural_eval", []) if r["method"] == m_target}
        ys = [rows[f"{r}x{r}"]["rel_l2"] for r in res_list if f"{r}x{r}" in rows]
        xs = [r for r in res_list if f"{r}x{r}" in rows]
        if xs and all(np.isfinite(y) for y in ys):
            ax1.plot(xs, ys, "o-", label=m_target, linewidth=1.8)
            hfs = [rows[f"{r}x{r}"]["hf_ratio"] for r in xs]
            ax2.plot(xs, hfs, "o-", label=m_target, linewidth=1.8)
    ax1.set_xticks(res_list); ax1.set_xlabel("Evaluation Grid $N$ (trained on $64$)")
    ax1.set_ylabel("Relative $L_2$ Error"); ax1.set_title("Zero-Shot Cross-Resolution Error")
    ax1.set_yscale("log"); ax1.legend(fontsize=7)
    ax2.set_xticks(res_list); ax2.set_xlabel("Evaluation Grid $N$")
    ax2.set_ylabel("High-Freq Energy Ratio ($E_{pred} / E_{GT}$)")
    ax2.axhline(1.0, color="k", linestyle=":", linewidth=1.0)
    ax2.set_title("Aliasing / Spectral Energy Ratio ($k > k_{Nyq}/2$)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_zero_shot_res.png")
    plt.close(fig)

    # 3. Radial Kinetic Energy Spectrum at 256x256
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for m_target in ["IDP-FluxUNet", "IDP-FluxFNO", "IDP-FluxCNO", "IDP-FluxCNO-unshifted", "Hybrid-Local-CNO"]:
        rows = [r for r in data.get("neural_eval", []) if r["method"] == m_target and r["grid"] == "256x256"]
        if rows and rows[0].get("ke_spectrum_sample0"):
            ek = rows[0]["ke_spectrum_sample0"]
            ks = np.arange(1, len(ek) + 1)
            ax.loglog(ks, np.maximum(ek, 1e-12), label=m_target, linewidth=1.6)
    ax.set_xlabel("Radial Wavenumber $k$")
    ax.set_ylabel("Kinetic Energy Spectrum $E(k)$")
    ax.set_title("Zero-Shot 256×256 Radial Kinetic Energy Spectrum")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_ke_spectrum_256.png")
    plt.close(fig)

    print(f"Saved figures to {out_dir}")


if __name__ == "__main__":
    main()
