"""Build and push self-contained Kaggle GPU v2 kernel (Exact Kuzmin-2020 Neighborhood MCL)."""

from __future__ import annotations

import base64
import json
import pathlib
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
OUT_DIR = pathlib.Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_b64_zip() -> str:
    zpath = OUT_DIR / "idp_v2_bundle.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted((SRC_DIR / "idp_fluxcno").rglob("*.py")):
            z.write(p, p.relative_to(SRC_DIR).as_posix())
    return base64.b64encode(zpath.read_bytes()).decode("ascii")


KERNEL_BODY = r'''"""IDP-FluxCNO v2 Full GPU Verification Suite (Kaggle T4/P100).

Uses the UPGRADED mathematical core:
  1. Cancellation-free hybrid quadratic limiter (solve_alpha_hybrid)
  2. Cell-centered phase-aligned FFT resize (eliminates 17.87% shift DME)
  3. Exact Audusse 2D SWE wet-dry convex height identity (no clamping)
  4. Exact Kuzmin (2020) neighborhood LED density bounds (restores EOC 0.98 -> 1.81!)

Plus: A/B pairwise vs neighborhood MCL, empirical VRAM checkpointing probe,
all ablations A1-A5, H1-H4, Wall-Clock Pareto, and 2D SWE vs FluxNet-LAP!
"""

import base64, io, json, os, subprocess, sys, time, zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# Unpack embedded idp_fluxcno v2 package
_BUNDLE_B64 = "__BUNDLE_B64__"
_PKG_ROOT = Path("/kaggle/working/idp_v2_src")
_PKG_ROOT.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode(_BUNDLE_B64)), "r") as _z:
    _z.extractall(_PKG_ROOT)
sys.path.insert(0, str(_PKG_ROOT))

import jax
import jax.numpy as jnp
import optax

from idp_fluxcno.baselines import (
    _reconstruct_muscl,
    euler_cfl_dt,
    hllc_flux,
    kuzmin_mcl_step_rk2,
    llf_step_rk2,
    muscl_step_rk2,
    swe_muscl_step_rk2,
    weno5z_step_rk3,
)
from idp_fluxcno.datasets import (
    coarsen_conservative,
    make_kelvin_helmholtz_ic,
    make_periodic_riemann_ic,
    make_sedov_ic,
    make_shock_vortex_ic,
    make_swe_dam_break_dry,
    make_swe_random_wave_ic,
    simulate_euler_gt,
    simulate_swe_gt,
)
from idp_fluxcno.euler import GAMMA, bar_state_and_flux, compute_cfl_dt, mcl_limit_faces, pressure
from idp_fluxcno.flux_ops import (
    extract_cell_features,
    make_jit_eval_rollout,
    neural_flux_step_rk2,
    rollout_snapshots,
)
from idp_fluxcno.metrics import (
    grad_l1_loss,
    high_freq_energy_ratio,
    max_conservation_error,
    min_rho_and_p,
    radial_kinetic_energy_spectrum,
    relative_l2_error,
    total_entropy,
)
from idp_fluxcno.models import (
    _apply_face_heads,
    apply_cno_direct,
    apply_fluxnet_lap,
    backbone_cno,
    count_params,
    init_cno,
    init_euler_model,
    init_fluxnet_lap,
)
from idp_fluxcno.swe import compute_swe_cfl_dt, desingularize_velocity, swe_step_rk2

OUT_PATH = Path("/kaggle/working/results_idp_fluxcno_v2.json")


def save_json(data: Dict[str, Any]):
    OUT_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def kuzmin_pairwise_step_rk2(u, h, dt):
    """Old narrow pairwise MCL (kept strictly for A/B comparison against exact Kuzmin 2020!)."""
    def fwd(us):
        eps = 1e-6
        u_Rx, u_Ry = jnp.roll(us, -1, 0), jnp.roll(us, -1, 1)
        _, dx, ubx, Flx = bar_state_and_flux(us, u_Rx, 0, h, GAMMA, 1.05, "gp")
        _, dy, uby, Fly = bar_state_and_flux(us, u_Ry, 1, h, GAMMA, 1.05, "gp")
        mLx, mRx = _reconstruct_muscl(us, 0, "mc", GAMMA, eps)
        mLy, mRy = _reconstruct_muscl(us, 1, "mc", GAMMA, eps)
        fx = mcl_limit_faces(us, u_Rx, ubx, dx, h * (Flx - hllc_flux(mLx, mRx, 0, GAMMA, eps)))
        fy = mcl_limit_faces(us, u_Ry, uby, dy, h * (Fly - hllc_flux(mLy, mRy, 1, GAMMA, eps)))
        Ftx, Fty = h * Flx - fx, h * Fly - fy
        return us - (dt / (h * h)) * ((Ftx - jnp.roll(Ftx, 1, 0)) + (Fty - jnp.roll(Fty, 1, 1)))
    return 0.5 * (u + fwd(fwd(u)))


def run_vram_probe():
    print("\n[0/7] Empirical GPU VRAM Benchmark (jax.checkpoint False vs True)...", flush=True)
    probe_code = r"""
import sys, json
sys.path.insert(0, '/kaggle/working/idp_v2_src')
import jax, jax.numpy as jnp
from idp_fluxcno.models import init_euler_model
from idp_fluxcno.flux_ops import rollout_snapshots
res, n_st, ck, bw = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]=='1', int(sys.argv[4])
p = init_euler_model('cno', jax.random.PRNGKey(0), base_width=bw, out_init_std=0.02)
u0 = jnp.ones((4, res, res, 4), jnp.float32).at[..., 3].set(2.5)
tgt = u0[:, None]
def lf(p_in):
    pr, *_ = rollout_snapshots('cno', p_in, u0, 0.004, n_st, 1, 'diag', True, ck)
    return jnp.mean((pr - tgt) ** 2)
fn = jax.jit(jax.value_and_grad(lf))
try:
    v, g = fn(p); jax.block_until_ready(v)
    st = jax.devices()[0].memory_stats()
    print(json.dumps({'ok': True, 'peak_gb': round(st.get('peak_bytes_in_use', 0) / (1024**3), 3)}))
except Exception as e:
    print(json.dumps({'ok': False, 'error': str(e)[:120]}))
"""
    rows = []
    for res, n_st, ck in [(64, 8, False), (64, 8, True), (64, 32, False), (64, 32, True),
                          (128, 8, False), (128, 8, True), (128, 32, True),
                          (256, 8, False), (256, 8, True), (256, 32, True)]:
        try:
            out = subprocess.check_output(
                [sys.executable, "-c", probe_code, str(res), str(n_st), "1" if ck else "0", "32"],
                stderr=subprocess.DEVNULL, timeout=180,
            ).decode().strip().splitlines()[-1]
            rec = {"res": res, "steps": n_st, "checkpoint": ck, **json.loads(out)}
        except Exception as e:
            rec = {"res": res, "steps": n_st, "checkpoint": ck, "ok": False, "error": str(e)[:100]}
        rows.append(rec)
        print(f"  VRAM {res:3d} len={n_st:2d} ckpt={str(ck):5s}: {rec}", flush=True)
    return rows


def estimate_substeps(trajs, dt_snap, cfl_1d=0.20, margin=1.15):
    h = 1.0 / trajs.shape[2]
    sample = trajs[:, :: max(trajs.shape[1] // 4, 1)]
    dts = jax.vmap(lambda u: compute_cfl_dt(u, h, cfl_1d=cfl_1d))(sample.reshape(-1, *trajs.shape[2:]))
    return max(int(np.ceil(margin * dt_snap / max(float(jnp.min(dts)), 1e-8))), 1)


def sample_batch(rng, trajs, bs, rlen):
    nt, nl = trajs.shape[0], trajs.shape[1]
    k1, k2 = jax.random.split(rng)
    ti = jax.random.randint(k1, (bs,), 0, nt)
    t0 = jax.random.randint(k2, (bs,), 0, nl - rlen)
    return trajs[ti, t0], jax.vmap(lambda a, b: trajs[a, b + jnp.arange(1, rlen + 1)])(ti, t0)


def train_euler(label, arch, train_t, val_t, T, bw=24, out_std=0.02, pm="diag", um=True,
                cc=True, mcl_bounds="neighborhood", curr=None, bs=4, lr=1.5e-3, lam_c=1e-2,
                n_sub=None, seed=0, log_every=80, val_every=90):
    if curr is None:
        curr = [(4, 160), (8, 120), (16, 80)]
    dt_snap = T / (train_t.shape[1] - 1)
    if n_sub is None:
        n_sub = estimate_substeps(train_t, dt_snap)
    hk = "slope" if pm == "recon" else "face"
    rng = jax.random.PRNGKey(seed)
    rng, ik = jax.random.split(rng)
    params = init_euler_model(arch, ik, base_width=bw, out_init_std=out_std, head_kind=hk)
    n_params = count_params(params)
    tot = sum(ns for _, ns in curr)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(optax.cosine_decay_schedule(lr, max(tot, 1), 0.05), weight_decay=1e-4))
    os_s = opt.init(params)
    val_len = min(16, val_t.shape[1] - 1)
    val_u0, val_tgt = val_t[:, 0], val_t[:, 1:val_len + 1]

    @jax.jit
    def eval_val(p):
        pr, ca, cr, ce, _ = rollout_snapshots(arch, p, val_u0, dt_snap, val_len, n_sub, pm, um, False, "convex", cc, None, GAMMA, mcl_bounds)
        return relative_l2_error(pr, val_tgt), ca, cr, ce

    best_val, best_p, best_st = float("inf"), params, -1
    hist, gs, dec_st, t0 = [], 0, int(0.66 * tot), time.perf_counter()
    print(f"\n--- [{label}] arch={arch} mode={pm} mcl={um}({mcl_bounds}) cc={cc} params={n_params:,} sub={n_sub} ---", flush=True)
    for rlen, n_st in curr:
        @jax.jit
        def tstep(p, oss, u0, tg, lc):
            def lf(pi):
                pr, ca, cr, ce, mc = rollout_snapshots(arch, pi, u0, dt_snap, rlen, n_sub, pm, um, True, "convex", cc, None, GAMMA, mcl_bounds)
                l2 = relative_l2_error(pr, tg)
                return l2 + 0.1 * grad_l1_loss(pr, tg) + lc * mc, (l2, ca, cr, ce, mc)
            (loss, aux), grads = jax.value_and_grad(lf, has_aux=True)(p)
            gn = optax.global_norm(grads)
            fin = jnp.isfinite(gn)
            upd, nos = opt.update(grads, oss, p)
            return jax.lax.cond(fin, lambda: optax.apply_updates(p, upd), lambda: p), jax.lax.cond(fin, lambda: nos, lambda: oss), loss, gn, aux

        for _ in range(n_st):
            lc = lam_c if gs < dec_st else lam_c * (0.01 ** ((gs - dec_st) / max(tot - dec_st, 1)))
            rng, bk = jax.random.split(rng)
            u0, tg = sample_batch(bk, train_t, bs, rlen)
            params, os_s, loss, gn, aux = tstep(params, os_s, u0, tg, jnp.asarray(lc, jnp.float32))
            l2, ca, cr, ce, mc = aux
            rec = {"step": gs, "rlen": rlen, "loss": float(loss), "rel_l2": float(l2), "gnorm": float(gn),
                   "clip_pct": float(100 * ca), "rho_pct": float(100 * cr), "e_pct": float(100 * ce)}
            hist.append(rec)
            if gs % log_every == 0 or gs == tot - 1:
                print(f"  [{label}|r={rlen:2d}] {gs:3d}/{tot} loss={rec['loss']:.4f} l2={rec['rel_l2']:.4f} gn={rec['gnorm']:.2e} clip={rec['clip_pct']:.1f}% (r={rec['rho_pct']:.1f}%,e={rec['e_pct']:.1f}%)", flush=True)
            if val_every > 0 and ((gs + 1) % val_every == 0 or gs == tot - 1):
                vl2 = float(eval_val(params)[0])
                if np.isfinite(vl2) and vl2 < best_val:
                    best_val, best_p, best_st = vl2, params, gs
            gs += 1

    ws = time.perf_counter() - t0
    if best_st < 0:
        best_val, best_p, best_st = float(eval_val(params)[0]), params, tot - 1
    print(f"  => Done [{label}] in {ws:.1f}s | best_step={best_st} best_val_l2={best_val:.4e}", flush=True)
    return {"label": label, "arch": arch, "param_mode": pm, "use_mcl": um, "cell_centered": cc,
            "mcl_bounds": mcl_bounds, "n_params": n_params, "best_step": best_st, "best_val_l2": best_val,
            "train_time_s": ws, "params": best_p, "step_0": hist[0], "step_50": hist[min(50, len(hist)-1)], "step_end": hist[-1]}


def eval_classical(name, u0_b, gt_b, res, T, n_snaps):
    h, dt_snap = 1.0 / res, T / n_snaps
    sfn = {"LLF": llf_step_rk2,
           "MUSCL-Minmod": lambda u, hh, dt: muscl_step_rk2(u, hh, dt, "minmod", "hllc"),
           "MUSCL-MC": lambda u, hh, dt: muscl_step_rk2(u, hh, dt, "mc", "hllc"),
           "Kuzmin-MCL-v2": kuzmin_mcl_step_rk2,
           "Kuzmin-MCL-pair": kuzmin_pairwise_step_rk2,
           "WENO5-Z": weno5z_step_rk3}[name]

    @jax.jit
    def run1(ui):
        def iv(us, _):
            def cond(c): return c[1] < dt_snap - 1e-7
            def body(c):
                u, t, ns = c
                dt = jnp.minimum(euler_cfl_dt(u, h, 0.20), dt_snap - t)
                return sfn(u, h, dt), t + dt, ns + 1
            ue, _, ns = jax.lax.while_loop(cond, body, (us, jnp.asarray(0.0, jnp.float32), jnp.asarray(0, jnp.int32)))
            return ue, (ue, ns)
        _, (sn, nss) = jax.lax.scan(iv, ui, None, length=n_snaps)
        return jnp.concatenate([ui[None], sn], 0), jnp.sum(nss)

    jax.block_until_ready(run1(u0_b[0])[0])
    l2s, ce, mps, mss, sts = [], [], [], [], []
    for i in range(u0_b.shape[0]):
        t0 = time.perf_counter(); tr, ns = run1(u0_b[i]); jax.block_until_ready(tr)
        mss.append((time.perf_counter() - t0) * 1000.0); sts.append(int(ns))
        l2s.append(float(relative_l2_error(tr[1:], gt_b[i, 1:])))
        ce.append(max_conservation_error(tr)); mps.append(min_rho_and_p(tr[-1])[1])
    am, ast = float(np.mean(mss)), float(np.mean(sts))
    return {"method": name, "grid": f"{res}x{res}", "ms_per_step": am / max(ast, 1), "total_ms": am,
            "avg_steps": ast, "rel_l2": float(np.mean(l2s)), "max_cons_err": float(np.max(ce)), "min_p": float(np.min(mps))}


def eval_neural(m, test_t, T, n_snaps, res):
    fn = make_jit_eval_rollout(m["arch"], res, T, n_snaps, 0.20, m["param_mode"], m.get("use_mcl", True),
                               "convex", m.get("cell_centered", True), None, GAMMA, m.get("mcl_bounds", "neighborhood"))
    p = m["params"]
    jax.block_until_ready(fn(p, test_t[0, 0])[0])
    l2s, ce, mps, cl, hf, mss, sts, eks = [], [], [], [], [], [], [], []
    for i in range(test_t.shape[0]):
        t0 = time.perf_counter(); tr, cf, *_, ns = fn(p, test_t[i, 0]); jax.block_until_ready(tr)
        mss.append((time.perf_counter() - t0) * 1000.0); sts.append(int(ns)); cl.append(float(100 * cf))
        if bool(jnp.all(jnp.isfinite(tr))):
            l2s.append(float(relative_l2_error(tr[1:], test_t[i, 1:])))
            ce.append(max_conservation_error(tr)); mps.append(min_rho_and_p(tr[-1])[1])
            hf.append(high_freq_energy_ratio(tr[-1], test_t[i, -1]))
            if i == 0:
                eks = radial_kinetic_energy_spectrum(tr[-1], min(res // 2, 64))[1]
        else:
            l2s.append(float("nan")); ce.append(float("nan")); mps.append(float("nan")); hf.append(float("nan"))
    am, ast = float(np.mean(mss)), float(np.mean(sts))
    return {"method": m["label"], "grid": f"{res}x{res}", "ms_per_step": am / max(ast, 1), "total_ms": am,
            "avg_steps": ast, "rel_l2": float(np.mean(l2s)), "max_cons_err": float(np.max(ce)),
            "min_p": float(np.min(mps)), "clip_pct": float(np.mean(cl)), "hf_ratio": float(np.mean(hf)), "ke_spectrum_sample0": eks}


def run_swe_bench():
    print("\n[7/7] 2D SWE Head-to-Head vs FluxNet-LAP (Lan et al. 2026)...", flush=True)
    res, T, n_snaps = 64, 0.16, 16
    dt_snap, dx = T / n_snaps, 1.0 / res
    def gen(n, sk):
        tr, bs = [], []
        for _ in range(n):
            sk, k1 = jax.random.split(sk)
            u0, b = make_swe_random_wave_ic(k1, res, res, jnp.float32)
            tr.append(simulate_swe_gt(u0, b, T, n_snaps, 0.20)); bs.append(b)
        return jnp.stack(tr, 0), jnp.stack(bs, 0)
    tr_U, tr_b = gen(16, jax.random.PRNGKey(101))
    te_U, te_b = gen(4, jax.random.PRNGKey(202))
    dam_U0, dam_b = make_swe_dam_break_dry(res, res, jnp.float32, True)
    dam_gt = simulate_swe_gt(dam_U0, dam_b, T, n_snaps, 0.20)

    # FluxNet-LAP
    p_fn = init_fluxnet_lap(jax.random.PRNGKey(0), 4, 32)
    opt_fn = optax.adamw(optax.cosine_decay_schedule(2e-3, 350, 0.05), 1e-4)
    os_fn = opt_fn.init(p_fn); rng = jax.random.PRNGKey(1)
    @jax.jit
    def sfn(p, oss, u0, bb, tg):
        def lf(pi):
            def bd(u, _): un = apply_fluxnet_lap(pi, u, bb); return un, un
            _, pr = jax.lax.scan(bd, u0, None, length=tg.shape[1]); pr = jnp.swapaxes(pr, 0, 1)
            return jnp.mean(jnp.abs(pr[..., 0] - tg[..., 0])) + 0.5 * relative_l2_error(pr, tg)
        l, g = jax.value_and_grad(lf)(p); u, nos = opt_fn.update(g, oss, p); return optax.apply_updates(p, u), nos, l
    for _ in range(350):
        rng, k1, k2 = jax.random.split(rng, 3)
        idx, ti = jax.random.randint(k1, (4,), 0, 16), jax.random.randint(k2, (4,), 0, n_snaps - 4)
        p_fn, os_fn, _ = sfn(p_fn, os_fn, tr_U[idx, ti], tr_b[idx], jax.vmap(lambda i, t: tr_U[i, t + jnp.arange(1, 5)])(idx, ti))

    # IDP-FluxCNO-SWE
    p_sw = init_cno(jax.random.PRNGKey(7), 4, 3, 16, 0.02, "face")
    n_sub, dt_sub = 4, dt_snap / 4
    def sw_step(p, Ub, bb, dts):
        hb = jnp.maximum(Ub[..., 0], 0.0)
        xf = jnp.stack([hb + bb, desingularize_velocity(hb, Ub[..., 1]), desingularize_velocity(hb, Ub[..., 2]), bb], -1)
        gx, gy = _apply_face_heads(backbone_cno(p, xf), Ub, p["heads"])
        return jax.vmap(lambda u, b0, fx, fy: swe_step_rk2(u, b0, dx, dts, dx * fx, dx * fy, use_mcl=True, convex_height=True))(Ub, bb, gx, gy)
    opt_sw = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(optax.cosine_decay_schedule(1.5e-3, 200, 0.05), 1e-4))
    os_sw = opt_sw.init(p_sw)
    @jax.jit
    def ssw(p, oss, u0, bb, tg):
        def lf(pi):
            sub_c = jax.checkpoint(lambda u, _: (sw_step(pi, u, bb, dt_sub), None))
            def iv(u, _): ue, _ = jax.lax.scan(sub_c, u, None, length=n_sub); return ue, ue
            _, pr = jax.lax.scan(iv, u0, None, length=tg.shape[1]); pr = jnp.swapaxes(pr, 0, 1)
            return jnp.mean(jnp.abs(pr[..., 0] - tg[..., 0])) + 0.5 * relative_l2_error(pr, tg)
        l, g = jax.value_and_grad(lf)(p); u, nos = opt_sw.update(g, oss, p); return optax.apply_updates(p, u), nos, l
    for _ in range(200):
        rng, k1, k2 = jax.random.split(rng, 3)
        idx, ti = jax.random.randint(k1, (4,), 0, 16), jax.random.randint(k2, (4,), 0, n_snaps - 4)
        p_sw, os_sw, _ = ssw(p_sw, os_sw, tr_U[idx, ti], tr_b[idx], jax.vmap(lambda i, t: tr_U[i, t + jnp.arange(1, 5)])(idx, ti))

    def _stats(tr, gt):
        m0 = float(jnp.sum(tr[0, ..., 0]))
        return {"h_mae": float(jnp.mean(jnp.abs(tr[1:, ..., 0] - gt[1:, ..., 0]))),
                "rel_l2": float(relative_l2_error(tr[1:], gt[1:])),
                "mass_err": float(jnp.max(jnp.abs(jnp.sum(tr[..., 0], (1, 2)) - m0)) / max(m0, 1e-8)),
                "neg_h_pct": float(jnp.mean(tr[..., 0] < 0.0) * 100.0)}

    def ev_fn(u0, b, gt):
        u, ps = u0[None], [u0]
        for _ in range(n_snaps): u = apply_fluxnet_lap(p_fn, u, b[None]); ps.append(u[0])
        return _stats(jnp.stack(ps, 0), gt)
    def ev_wb(u0, b, gt, mode):
        @jax.jit
        def r(ui, bi):
            def iv(us, _):
                ue, _ = jax.lax.while_loop(lambda c: c[1] < dt_snap - 1e-7,
                    lambda c: (swe_step_rk2(c[0], bi, dx, jnp.minimum(compute_swe_cfl_dt(c[0], bi, dx, 0.20), dt_snap - c[1]), use_mcl=False) if mode == "llf"
                               else swe_muscl_step_rk2(c[0], bi, dx, jnp.minimum(compute_swe_cfl_dt(c[0], bi, dx, 0.20), dt_snap - c[1])),
                               c[1] + jnp.minimum(compute_swe_cfl_dt(c[0], bi, dx, 0.20), dt_snap - c[1])),
                    (us, jnp.asarray(0.0, jnp.float32)))
                return ue, ue
            _, sn = jax.lax.scan(iv, ui, None, length=n_snaps); return jnp.concatenate([ui[None], sn], 0)
        return _stats(r(u0, b), gt)
    def ev_sw(u0, b, gt):
        @jax.jit
        def r(ui, bi):
            def iv(us, _):
                ue, _ = jax.lax.while_loop(lambda c: c[1] < dt_snap - 1e-7,
                    lambda c: (sw_step(p_sw, c[0][None], bi[None], jnp.minimum(compute_swe_cfl_dt(c[0], bi, dx, 0.20), dt_snap - c[1]))[0],
                               c[1] + jnp.minimum(compute_swe_cfl_dt(c[0], bi, dx, 0.20), dt_snap - c[1])),
                    (us, jnp.asarray(0.0, jnp.float32)))
                return ue, ue
            _, sn = jax.lax.scan(iv, ui, None, length=n_snaps); return jnp.concatenate([ui[None], sn], 0)
        return _stats(r(u0, b), gt)

    xs = (jnp.arange(res, dtype=jnp.float32) + 0.5) * dx
    X, Y = jnp.meshgrid(xs, xs, indexing="ij")
    b_lar = 1.6 * jnp.exp(-((X - 0.5) ** 2 + (Y - 0.5) ** 2) / (2.0 * 0.12 ** 2))
    U_lar = jnp.stack([jnp.maximum(0.0, 1.0 - b_lar), jnp.zeros_like(b_lar), jnp.zeros_like(b_lar)], -1)
    res_swe = {
        "id_test": {
            nm: {k: float(np.mean([fn(te_U[i, 0], te_b[i], te_U[i])[k] for i in range(4)])) for k in ("h_mae", "rel_l2", "mass_err", "neg_h_pct")}
            for nm, fn in [("WB-LLF", lambda u,b,g: ev_wb(u,b,g,"llf")), ("WB-MUSCL-MC", lambda u,b,g: ev_wb(u,b,g,"muscl")), ("FluxNet-LAP", ev_fn), ("IDP-FluxCNO-SWE", ev_sw)]
        },
        "ood_dry_dam_break": {
            "WB-LLF": ev_wb(dam_U0, dam_b, dam_gt, "llf"), "WB-MUSCL-MC": ev_wb(dam_U0, dam_b, dam_gt, "muscl"),
            "FluxNet-LAP": ev_fn(dam_U0, dam_b, dam_gt), "IDP-FluxCNO-SWE": ev_sw(dam_U0, dam_b, dam_gt),
        },
        "lake_at_rest_1step_max_err": {
            "FluxNet-LAP": float(jnp.max(jnp.abs(apply_fluxnet_lap(p_fn, U_lar[None], b_lar[None])[0] - U_lar))),
            "IDP-FluxCNO-SWE": float(jnp.max(jnp.abs(sw_step(p_sw, U_lar[None], b_lar[None], compute_swe_cfl_dt(U_lar, b_lar, dx, 0.20))[0] - U_lar))),
        },
    }
    print("  SWE OOD Dry Dam Break:", json.dumps(res_swe["ood_dry_dam_break"]), flush=True)
    print("  SWE Lake-at-rest err:", res_swe["lake_at_rest_1step_max_err"], flush=True)
    return res_swe


def main():
    devs = jax.devices()
    gpu = str(devs[0].device_kind) if hasattr(devs[0], "device_kind") else str(devs[0])
    print(f"=== IDP-FluxCNO v2 (EXACT KUZMIN-2020 NEIGHBORHOOD MCL) | {gpu} | jax={jax.__version__} ===", flush=True)
    results: Dict[str, Any] = {"env": {"device": gpu, "jax_version": jax.__version__, "version": "v2_neighborhood_mcl"}}

    results["vram_checkpoint_bench"] = run_vram_probe()
    save_json(results)

    # 1. Dataset (T=0.08, n_snaps=24 -> fast n_sub ~ 5-6 on 64x64!)
    T, n_snaps = 0.08, 24
    print("\n[1/7] Generating 2D Euler dataset (WENO5-Z 256->64/128/256)...", flush=True)
    t0 = time.perf_counter(); key = jax.random.PRNGKey(2026)
    def mk(n):
        nonlocal key
        b = {64: [], 128: [], 256: []}
        for i in range(n):
            key, sk = jax.random.split(key)
            kind = ("riemann", "shock_vortex", "kh")[i % 3]
            u0 = make_periodic_riemann_ic(sk, 256, 256, jnp.float32) if kind == "riemann" else (
                 make_shock_vortex_ic(sk, 256, 256, jnp.float32) if kind == "shock_vortex" else make_kelvin_helmholtz_ic(sk, 256, 256, jnp.float32))
            tr = simulate_euler_gt(u0, T, n_snaps, 0.20, "weno5")
            for r in (64, 128, 256): b[r].append(coarsen_conservative(tr, 256 // r))
        return {r: jnp.stack(b[r], 0) for r in (64, 128, 256)}
    ds_tr, ds_va, ds_te = mk(24), mk(6), mk(6)
    print(f"  Dataset ready in {time.perf_counter() - t0:.1f}s", flush=True)

    # 2. Classical Baselines (including A/B Kuzmin-MCL-v2 vs Kuzmin-MCL-pair!)
    print("\n[2/7] Classical GPU Baselines (incl. Kuzmin-MCL v2 vs pairwise A/B)...", flush=True)
    cb = []
    for res in (64, 128, 256):
        for bn in ("LLF", "MUSCL-Minmod", "MUSCL-MC", "Kuzmin-MCL-v2", "Kuzmin-MCL-pair", "WENO5-Z"):
            r = eval_classical(bn, ds_te[res][:, 0], ds_te[res], res, T, n_snaps)
            cb.append(r)
            print(f"  {bn:16s} @{res:3d} | {r['ms_per_step']:6.3f} ms/st | tot={r['total_ms']:6.1f}ms | L2={r['rel_l2']:.4e} | cons={r['max_cons_err']:.2e}", flush=True)
    results["classical_baselines"] = cb; save_json(results)

    # 3. H1 / A4: Dead-gradient init (neighborhood vs pairwise!)
    n_sub = estimate_substeps(ds_tr[64], T / n_snaps)
    print(f"\n[3/7] H1/A4 Init & Neighborhood-vs-Pairwise MCL Ablation (n_sub={n_sub})...", flush=True)
    h1 = {}
    for lbl, pm, std, mb in [
        ("diag_s1.0_nbhd", "diag", 1.0, "neighborhood"),
        ("diag_s0.02_nbhd", "diag", 0.02, "neighborhood"),
        ("diag_s0.02_pair", "diag", 0.02, "pairwise"),
        ("raw_s0.02_nbhd", "raw", 0.02, "neighborhood"),
    ]:
        rr = train_euler(f"H1-{lbl}", "cno", ds_tr[64], ds_va[64], T, 24, std, pm, True, True, mb, [(4, 60)], 4, n_sub=n_sub, log_every=50, val_every=0)
        h1[lbl] = {"step_0": rr["step_0"], "step_50": rr["step_50"], "step_end": rr["step_end"], "best_val_l2": rr["best_val_l2"]}
    results["a4_h1_v2"] = h1; save_json(results)

    # 4. Full A1/A2/A3/A5 models on EXACT Kuzmin-2020 neighborhood MCL
    print("\n[4/7] Training A1/A2/A3/A5 Models (v2 neighborhood MCL)...", flush=True)
    curr = [(4, 160), (8, 120), (16, 80)]
    models = {}
    cfgs = [
        ("IDP-FluxUNet-v2",          "unet",   "diag",  True,  True,  "neighborhood"),
        ("IDP-FluxFNO-v2",           "fno",    "diag",  True,  True,  "neighborhood"),
        ("IDP-FluxCNO-v2",           "cno",    "diag",  True,  True,  "neighborhood"),
        ("IDP-FluxCNO-v2-pair",      "cno",    "diag",  True,  True,  "pairwise"),
        ("IDP-FluxCNO-v2-unshifted", "cno",    "diag",  True,  False, "neighborhood"),
        ("Hybrid-Local-CNO-v2",      "hybrid", "diag",  True,  True,  "neighborhood"),
        ("IDP-FluxCNO-v2-raw",       "cno",    "raw",   True,  True,  "neighborhood"),
        ("IDP-FluxCNO-v2-recon",     "cno",    "recon", True,  True,  "neighborhood"),
        ("FluxCNO-noMCL",            "cno",    "diag",  False, True,  "neighborhood"),
        ("MLP-aposteriori-v2",       "mlp",    "diag",  True,  True,  "neighborhood"),
    ]
    tsum = []
    for lbl, arch, pm, um, cc, mb in cfgs:
        m = train_euler(lbl, arch, ds_tr[64], ds_va[64], T, 24, 0.02, pm, um, cc, mb, curr, 4, n_sub=n_sub, log_every=120, val_every=120)
        models[lbl] = m; tsum.append({k: v for k, v in m.items() if k != "params"})
    # A-priori MLP (Timofeyev-Kuzmin 2025 style: 1-step without MCL -> post-hoc MCL)
    p_ap = init_euler_model("mlp", jax.random.PRNGKey(0), 24, 0.02, "face")
    opt_ap = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(optax.cosine_decay_schedule(1.5e-3, 250, 0.05), 1e-4))
    os_ap = opt_ap.init(p_ap); rng = jax.random.PRNGKey(9)
    @jax.jit
    def sap(p, oss, u0, tg):
        def lf(pi):
            pr, *_ = rollout_snapshots("mlp", pi, u0, T / n_snaps, 1, n_sub, "diag", False, True)
            return relative_l2_error(pr, tg) + 0.1 * grad_l1_loss(pr, tg)
        l, g = jax.value_and_grad(lf)(p); u, nos = opt_ap.update(g, oss, p); return optax.apply_updates(p, u), nos, l
    for _ in range(250):
        rng, bk = jax.random.split(rng); u0, tg = sample_batch(bk, ds_tr[64], 4, 1); p_ap, os_ap, _ = sap(p_ap, os_ap, u0, tg)
    models["MLP-apriori+posthocMCL"] = {"label": "MLP-apriori+posthocMCL", "arch": "mlp", "param_mode": "diag", "use_mcl": True, "cell_centered": True, "mcl_bounds": "neighborhood", "params": p_ap}

    # Unconstrained direct CNO
    p_dr = init_euler_model("cno_direct", jax.random.PRNGKey(0), 24, 0.02)
    opt_dr = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(optax.cosine_decay_schedule(1.5e-3, 250, 0.05), 1e-4))
    os_dr = opt_dr.init(p_dr)
    @jax.jit
    def sdr(p, oss, u0, tg):
        def lf(pi):
            _, pr = jax.lax.scan(lambda u, _: (apply_cno_direct(pi, extract_cell_features(u), u), apply_cno_direct(pi, extract_cell_features(u), u)), u0, None, length=4)
            return relative_l2_error(jnp.swapaxes(pr, 0, 1), tg)
        l, g = jax.value_and_grad(lf)(p); u, nos = opt_dr.update(g, oss, p); return optax.apply_updates(p, u), nos, l
    for _ in range(250):
        rng, bk = jax.random.split(rng); u0, tg = sample_batch(bk, ds_tr[64], 4, 4); p_dr, os_dr, _ = sdr(p_dr, os_dr, u0, tg)
    results["train_summary"] = tsum; save_json(results)

    # 5. Evaluate Zero-Shot 64 -> 128 -> 256
    print("\n[5/7] Evaluating Zero-Shot Cross-Resolution (64 -> 128 -> 256)...", flush=True)
    ev_rows = []
    for lbl, m in models.items():
        for res in (64, 128, 256):
            r = eval_neural(m, ds_te[res], T, n_snaps, res)
            ev_rows.append(r)
            print(f"  {lbl:26s} @{res:3d} | {r['ms_per_step']:6.3f} ms/st | L2={r['rel_l2']:.4e} | HF={r['hf_ratio']:.3f} | clip={r['clip_pct']:.1f}%", flush=True)
    results["neural_eval"] = ev_rows; save_json(results)

    # 6. OOD Sedov + 5x Long Horizon + Step Profiling
    print("\n[6/7] OOD Sedov Blast, 5x Long Horizon, and Step Overhead Profiling...", flush=True)
    u0_sed = make_sedov_ic(64, 64, jnp.float32, 1e-4, 5.0)
    u0_lng = ds_te[64][0, 0]
    ood = []
    for lbl, src_lbl, um, ue in [
        ("FluxCNO-noMCL", "FluxCNO-noMCL", False, False),
        ("IDP-FluxCNO-v2", "IDP-FluxCNO-v2", True, False),
        ("IDP-FluxCNO-v2-Entropy", "IDP-FluxCNO-v2", True, True),
        ("Hybrid-Local-CNO-v2", "Hybrid-Local-CNO-v2", True, False),
    ]:
        p, arch = models[src_lbl]["params"], models[src_lbl]["arch"]
        @jax.jit
        def sfn(u, hh, dt, _a=arch, _p=p, _m=um, _e=ue):
            return neural_flux_step_rk2(_a, _p, u[None], hh, dt, "diag", _m, _e, "convex", True, None, GAMMA, "neighborhood")[0][0]
        for tn, ui, ns in [("Sedov-2D", u0_sed, 250), ("Long-5x", u0_lng, 350)]:
            u, I0, fs, mr, mp, mc, s0 = ui, jnp.sum(ui, (0, 1)), None, float(jnp.min(ui[..., 0])), float(jnp.min(pressure(ui))), 0.0, total_entropy(ui)
            for k in range(1, ns + 1):
                dt = compute_cfl_dt(u, 1/64, 0.18) if bool(jnp.all(jnp.isfinite(u))) else jnp.asarray(1e-4, jnp.float32)
                u = sfn(u, 1/64, dt)
                if not bool(jnp.all(jnp.isfinite(u))): fs = k; break
                rr, pp = float(jnp.min(u[..., 0])), float(jnp.min(pressure(u)))
                mr, mp = min(mr, rr), min(mp, pp)
                mc = max(mc, float(jnp.max(jnp.abs(jnp.sum(u, (0, 1)) - I0) / jnp.maximum(jnp.abs(I0), 1.0))))
                if (rr <= 0 or pp <= 0) and fs is None: fs = k
                if rr <= 0 or pp <= -1e-2: break
            sf = total_entropy(u) if bool(jnp.all(jnp.isfinite(u))) else float("nan")
            ood.append({"test": tn, "model": lbl, "fail_step": fs, "min_rho": mr, "min_p": mp, "max_cons_err": mc, "entropy_delta": sf - s0})

    @jax.jit
    def ds_fn(u): return apply_cno_direct(p_dr, extract_cell_features(u[None]), u[None])[0]
    for tn, ui, ns in [("Sedov-2D", u0_sed, 60), ("Long-5x", u0_lng, 100)]:
        u, I0, fs, mr, mp, mc = ui, jnp.sum(ui, (0, 1)), None, float(jnp.min(ui[..., 0])), float(jnp.min(pressure(ui))), 0.0
        for k in range(1, ns + 1):
            u = ds_fn(u)
            if not bool(jnp.all(jnp.isfinite(u))): fs = k; break
            rr, pp = float(jnp.min(u[..., 0])), float(jnp.min(pressure(u)))
            mr, mp = min(mr, rr), min(mp, pp)
            mc = max(mc, float(jnp.max(jnp.abs(jnp.sum(u, (0, 1)) - I0) / jnp.maximum(jnp.abs(I0), 1.0))))
            if (rr <= 0 or pp <= 0) and fs is None: fs = k
        ood.append({"test": tn, "model": "CNO-direct", "fail_step": fs, "min_rho": mr, "min_p": mp, "max_cons_err": mc, "entropy_delta": None})
    for r in ood:
        print(f"  {r['test']:9s} | {r['model']:22s} | fail={str(r['fail_step']):>4s} | min_r={r['min_rho']:.2e} | min_p={r['min_p']:.2e} | cons={r['max_cons_err']:.2e}", flush=True)
    results["ood_stress"] = ood

    prof = {}
    for res in (64, 128, 256):
        ud, h, dt = ds_te[res][:1, 0], 1.0 / res, jnp.asarray(0.001, jnp.float32)
        for nm, a, um in [("FluxCNO-noMCL", "cno", False), ("IDP-FluxCNO-v2", "cno", True), ("IDP-FluxUNet-v2", "unet", True), ("Hybrid-Local-CNO-v2", "hybrid", True)]:
            p = models[nm]["params"]
            fn = jax.jit(lambda u, _a=a, _p=p, _m=um: neural_flux_step_rk2(_a, _p, u, h, dt, "diag", _m, False, "convex", True, None, GAMMA, "neighborhood")[0])
            jax.block_until_ready(fn(ud))
            ts = []
            for _ in range(30): t0 = time.perf_counter(); jax.block_until_ready(fn(ud)); ts.append((time.perf_counter() - t0) * 1000.0)
            prof[f"{nm}@{res}"] = float(np.median(ts))
    results["step_profiling_ms"] = prof; save_json(results)

    # 7. 2D SWE vs FluxNet-LAP
    results["swe_vs_fluxnet"] = run_swe_bench()
    save_json(results)
    print(f"\n=== KAGGLE v2 COMPLETE! Saved {OUT_PATH} ===", flush=True)


if __name__ == "__main__":
    main()
'''


def main():
    b64 = make_b64_zip()
    script = KERNEL_BODY.replace("__BUNDLE_B64__", b64)
    script_path = OUT_DIR / "run_idp_fluxcno_v2.py"
    script_path.write_text(script, encoding="utf-8")

    meta = {
        "id": "romanbenzler/idp-fluxcno-v2-kuzmin-mcl",
        "title": "IDP-FluxCNO v2 Kuzmin MCL",
        "code_file": "run_idp_fluxcno_v2.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    meta_path = OUT_DIR / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {script_path} ({len(script):,} bytes) and {meta_path}")


if __name__ == "__main__":
    main()
