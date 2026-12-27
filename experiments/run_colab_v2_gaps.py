"""Focused Colab T4 v2 Verification Suite — closes ALL remaining research gaps cleanly.

1. Empirical GPU VRAM benchmark: jax.checkpoint False vs True (64/128/256, len=8/32)
2. Exact Kuzmin (2020) neighborhood MCL A/B vs pairwise v1 + Wall-Clock Pareto (H2):
   - Classical: LLF, MUSCL-Minmod, MUSCL-MC, Kuzmin-MCL-v2, Kuzmin-MCL-pair, WENO5-Z
   - Neural (T=0.08, 360 steps):
       * IDP-FluxCNO-recon-v2    (best v1 model upgraded to neighborhood MCL)
       * IDP-FluxCNO-diag-v2     (direct A/B vs v1 diag)
       * Hybrid-Local-CNO-recon-v2 (fast Pareto candidate!)
       * MLP-aposteriori-recon-v2  (40k-param baseline check!)
   - Evaluates 64 -> 128 -> 256 zero-shot, HF ratio, radial KE spectrum, 1D shock slice, Sedov survival!
3. Corrected 2D SWE Benchmark with TRUE high-res WB-MUSCL-MC 256x256 -> 64x64 reference:
   - WB-LLF vs WB-MUSCL-MC vs FluxNet-LAP (Lan et al. 2026) vs IDP-FluxCNO-SWE
   - In-dist wet-to-dry waves, OOD circular dry dam break + dry island, 1D dry-front slice,
     and 100-step Lake-at-Rest with protruding dry island!
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

for cand in [Path("/content/idp_fluxcno/src")]:
    if cand.exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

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
)
from idp_fluxcno.euler import GAMMA, bar_state_and_flux, compute_cfl_dt, mcl_limit_faces, pressure
from idp_fluxcno.flux_ops import make_jit_eval_rollout, neural_flux_step_rk2, rollout_snapshots
from idp_fluxcno.metrics import (
    grad_l1_loss,
    high_freq_energy_ratio,
    max_conservation_error,
    min_rho_and_p,
    radial_kinetic_energy_spectrum,
    relative_l2_error,
)
from idp_fluxcno.models import (
    _apply_face_heads,
    apply_fluxnet_lap,
    backbone_cno,
    count_params,
    init_cno,
    init_euler_model,
    init_fluxnet_lap,
)
from idp_fluxcno.swe import compute_swe_cfl_dt, desingularize_velocity, swe_step_rk2

OUT_PATH = Path("/content/results_v2_gaps.json")


def save_json(d: Dict[str, Any]):
    OUT_PATH.write_text(json.dumps(d, indent=2), encoding="utf-8")


def kuzmin_pairwise_step_rk2(u, h, dt):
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


def run_vram_probe() -> List[Dict[str, Any]]:
    print("\n=== [1/4] Empirical GPU VRAM Benchmark (jax.checkpoint False vs True) ===", flush=True)
    probe_code = r"""
import sys, json
sys.path.insert(0, '/content/idp_fluxcno/src')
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
    print(json.dumps({'ok': True, 'peak_gb': round(st.get('peak_bytes_in_use', 0) / (1024**3), 3),
                      'bytes_limit_gb': round(st.get('bytes_limit', 0) / (1024**3), 3)}))
except Exception as e:
    print(json.dumps({'ok': False, 'error': str(e)[:140]}))
"""
    rows = []
    for res, n_st, ck in [
        (64, 8, False), (64, 8, True), (64, 32, False), (64, 32, True),
        (128, 8, False), (128, 8, True), (128, 32, False), (128, 32, True),
        (256, 8, False), (256, 8, True), (256, 32, True),
    ]:
        try:
            out = subprocess.check_output(
                [sys.executable, "-c", probe_code, str(res), str(n_st), "1" if ck else "0", "32"],
                stderr=subprocess.DEVNULL, timeout=180,
            ).decode().strip().splitlines()[-1]
            rec = {"res": res, "steps": n_st, "checkpoint": ck, "base_w": 32, **json.loads(out)}
        except Exception as e:
            rec = {"res": res, "steps": n_st, "checkpoint": ck, "base_w": 32, "ok": False, "error": str(e)[:100]}
        rows.append(rec)
        print(f"  VRAM {res:3d}x{res:3d} len={n_st:2d} ckpt={str(ck):5s}: {rec}", flush=True)
    return rows


def simulate_swe_muscl_gt(U0, b, T, n_snaps, cfl_1d=0.18):
    dx = 1.0 / U0.shape[0]
    dt_snap = T / n_snaps

    @jax.jit
    def run(ui, bi):
        def iv(us, _):
            def cond(c): return c[1] < dt_snap - 1e-7
            def body(c):
                u, t = c
                dt = jnp.minimum(compute_swe_cfl_dt(u, bi, dx, cfl_1d=cfl_1d), dt_snap - t)
                un = swe_muscl_step_rk2(u, bi, dx, dt)
                return un, t + dt
            ue, _ = jax.lax.while_loop(cond, body, (us, jnp.asarray(0.0, jnp.float32)))
            return ue, ue
        _, sn = jax.lax.scan(iv, ui, None, length=n_snaps)
        return jnp.concatenate([ui[None], sn], 0)

    return run(U0, b)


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


def train_euler_v2(label, arch, pm, train_t, val_t, T, bw=24, curr=None, n_sub=None, seed=0):
    if curr is None:
        curr = [(4, 150), (8, 120), (16, 90)]
    dt_snap = T / (train_t.shape[1] - 1)
    if n_sub is None:
        n_sub = estimate_substeps(train_t, dt_snap)
    hk = "slope" if pm == "recon" else "face"
    rng = jax.random.PRNGKey(seed)
    rng, ik = jax.random.split(rng)
    params = init_euler_model(arch, ik, base_width=bw, out_init_std=0.02, head_kind=hk)
    n_params = count_params(params)
    tot = sum(ns for _, ns in curr)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(optax.cosine_decay_schedule(1.5e-3, tot, 0.05), weight_decay=1e-4))
    os_s = opt.init(params)
    val_len = min(16, val_t.shape[1] - 1)
    val_u0, val_tgt = val_t[:, 0], val_t[:, 1:val_len + 1]

    @jax.jit
    def eval_val(p):
        pr, ca, cr, ce, _ = rollout_snapshots(arch, p, val_u0, dt_snap, val_len, n_sub, pm, True, False, "convex", True, None, GAMMA, "neighborhood")
        return relative_l2_error(pr, val_tgt), ca, cr, ce

    best_val, best_p, best_st = float("inf"), params, -1
    gs, dec_st, t0 = 0, int(0.66 * tot), time.perf_counter()
    print(f"\n--- [{label}] arch={arch} mode={pm} nbhd-MCL params={n_params:,} sub={n_sub} ---", flush=True)
    hist = []
    for rlen, n_st in curr:
        @jax.jit
        def tstep(p, oss, u0, tg, lc):
            def lf(pi):
                pr, ca, cr, ce, mc = rollout_snapshots(arch, pi, u0, dt_snap, rlen, n_sub, pm, True, True, "convex", True, None, GAMMA, "neighborhood")
                l2 = relative_l2_error(pr, tg)
                return l2 + 0.1 * grad_l1_loss(pr, tg) + lc * mc, (l2, ca, cr, ce)
            (loss, aux), grads = jax.value_and_grad(lf, has_aux=True)(p)
            gn = optax.global_norm(grads)
            fin = jnp.isfinite(gn)
            upd, nos = opt.update(grads, oss, p)
            return jax.lax.cond(fin, lambda: optax.apply_updates(p, upd), lambda: p), jax.lax.cond(fin, lambda: nos, lambda: oss), loss, gn, aux

        for _ in range(n_st):
            lc = 1e-2 if gs < dec_st else 1e-2 * (0.01 ** ((gs - dec_st) / max(tot - dec_st, 1)))
            rng, bk = jax.random.split(rng)
            u0, tg = sample_batch(bk, train_t, 4, rlen)
            params, os_s, loss, gn, aux = tstep(params, os_s, u0, tg, jnp.asarray(lc, jnp.float32))
            l2, ca, cr, ce = aux
            rec = {"step": gs, "rlen": rlen, "loss": float(loss), "rel_l2": float(l2), "gnorm": float(gn),
                   "clip_pct": float(100 * ca), "rho_pct": float(100 * cr), "e_pct": float(100 * ce)}
            hist.append(rec)
            if gs % 120 == 0 or gs == tot - 1:
                print(f"  [{label}|r={rlen:2d}] {gs:3d}/{tot} loss={rec['loss']:.4f} l2={rec['rel_l2']:.4f} "
                      f"gn={rec['gnorm']:.2e} clip={rec['clip_pct']:.1f}% (r={rec['rho_pct']:.1f}%,e={rec['e_pct']:.1f}%)", flush=True)
            if (gs + 1) % 120 == 0 or gs == tot - 1:
                vl2 = float(eval_val(params)[0])
                if np.isfinite(vl2) and vl2 < best_val:
                    best_val, best_p, best_st = vl2, params, gs
            gs += 1

    ws = time.perf_counter() - t0
    print(f"  => Done [{label}] in {ws:.1f}s | best_val_l2={best_val:.4e} (step {best_st})", flush=True)
    return {"label": label, "arch": arch, "param_mode": pm, "n_params": n_params,
            "best_val_l2": best_val, "best_step": best_st, "train_time_s": ws,
            "params": best_p, "step_0": hist[0], "step_end": hist[-1]}


def main():
    devs = jax.devices()
    gpu = str(devs[0].device_kind) if hasattr(devs[0], "device_kind") else str(devs[0])
    print(f"=== IDP-FluxCNO v2 GAPS SUITE | {gpu} | jax={jax.__version__} ===", flush=True)
    res_all: Dict[str, Any] = {"env": {"device": gpu, "jax_version": jax.__version__}}

    # 1. Empirical VRAM checkpoint benchmark
    res_all["vram_checkpoint_bench"] = run_vram_probe()
    save_json(res_all)

    # 2. Euler v2 (Exact Kuzmin 2020 Neighborhood MCL) vs Classical Baselines
    print("\n=== [2/4] 2D Euler v2 Dataset & Classical A/B (Neighborhood vs Pairwise MCL) ===", flush=True)
    T, n_snaps = 0.08, 24
    key = jax.random.PRNGKey(2026)

    def mk_split(n):
        nonlocal key
        b = {64: [], 128: [], 256: []}
        for i in range(n):
            key, sk = jax.random.split(key)
            kind = ("riemann", "shock_vortex", "kh")[i % 3]
            u0 = make_periodic_riemann_ic(sk, 256, 256, jnp.float32) if kind == "riemann" else (
                 make_shock_vortex_ic(sk, 256, 256, jnp.float32) if kind == "shock_vortex" else
                 make_kelvin_helmholtz_ic(sk, 256, 256, jnp.float32))
            tr = simulate_euler_gt(u0, T, n_snaps, 0.20, "weno5")
            for r in (64, 128, 256):
                b[r].append(coarsen_conservative(tr, 256 // r))
        return {r: jnp.stack(b[r], 0) for r in (64, 128, 256)}

    ds_tr, ds_va, ds_te = mk_split(24), mk_split(6), mk_split(6)
    n_sub = estimate_substeps(ds_tr[64], T / n_snaps)
    print(f"  Euler dataset ready (n_sub={n_sub} on 64x64)", flush=True)

    # Classical baselines (incl. exact A/B Kuzmin-MCL-v2 vs pairwise!)
    cb = []
    dt_snap = T / n_snaps
    for res in (64, 128, 256):
        h = 1.0 / res
        for bn, sfn in [
            ("LLF", llf_step_rk2),
            ("MUSCL-Minmod", lambda u, hh, dt: muscl_step_rk2(u, hh, dt, "minmod", "hllc")),
            ("MUSCL-MC", lambda u, hh, dt: muscl_step_rk2(u, hh, dt, "mc", "hllc")),
            ("Kuzmin-MCL-pair", kuzmin_pairwise_step_rk2),
            ("Kuzmin-MCL-v2", kuzmin_mcl_step_rk2),
            ("WENO5-Z", weno5z_step_rk3),
        ]:
            @jax.jit
            def run1(ui, _sfn=sfn, _h=h):
                def iv(us, _):
                    ue, _, ns = jax.lax.while_loop(
                        lambda c: c[1] < dt_snap - 1e-7,
                        lambda c: (_sfn(c[0], _h, jnp.minimum(euler_cfl_dt(c[0], _h, 0.20), dt_snap - c[1])),
                                   c[1] + jnp.minimum(euler_cfl_dt(c[0], _h, 0.20), dt_snap - c[1]), c[2] + 1),
                        (us, jnp.asarray(0.0, jnp.float32), jnp.asarray(0, jnp.int32)),
                    )
                    return ue, (ue, ns)
                _, (sn, nss) = jax.lax.scan(iv, ui, None, length=n_snaps)
                return jnp.concatenate([ui[None], sn], 0), jnp.sum(nss)

            jax.block_until_ready(run1(ds_te[res][0, 0])[0])
            l2s, ce, mps, mss, sts = [], [], [], [], []
            for i in range(ds_te[res].shape[0]):
                t0 = time.perf_counter(); tr, ns = run1(ds_te[res][i, 0]); jax.block_until_ready(tr)
                mss.append((time.perf_counter() - t0) * 1000.0); sts.append(int(ns))
                l2s.append(float(relative_l2_error(tr[1:], ds_te[res][i, 1:])))
                ce.append(max_conservation_error(tr)); mps.append(min_rho_and_p(tr[-1])[1])
            am, ast = float(np.mean(mss)), float(np.mean(sts))
            row = {"method": bn, "grid": f"{res}x{res}", "ms_per_step": am / max(ast, 1),
                   "total_ms": am, "rel_l2": float(np.mean(l2s)), "max_cons_err": float(np.max(ce)), "min_p": float(np.min(mps))}
            cb.append(row)
            print(f"  {bn:16s} @{res:3d} | {row['ms_per_step']:6.3f} ms/st | tot={row['total_ms']:6.1f}ms | L2={row['rel_l2']:.4e} | min_p={row['min_p']:.2e}", flush=True)
    res_all["classical_baselines_v2"] = cb
    save_json(res_all)

    # 3. Neural v2 models (exact Kuzmin-2020 neighborhood MCL!)
    print("\n=== [3/4] Training & Evaluating Neural v2 (Exact Neighborhood MCL) ===", flush=True)
    trained = []
    neval = []
    u0_sed = make_sedov_ic(64, 64, jnp.float32, 1e-4, 5.0)
    slices_euler = {"gt_64_riemann_rho": [float(x) for x in ds_te[64][0, -1, :, 32, 0]],
                    "gt_256_riemann_rho": [float(x) for x in ds_te[256][0, -1, :, 128, 0]]}
    sedov_rows = []
    for lbl, arch, pm in [
        ("MLP-aposteriori-recon-v2", "mlp", "recon"),
        ("Hybrid-Local-CNO-recon-v2", "hybrid", "recon"),
        ("IDP-FluxCNO-diag-v2", "cno", "diag"),
        ("IDP-FluxCNO-recon-v2", "cno", "recon"),
    ]:
        m = train_euler_v2(lbl, arch, pm, ds_tr[64], ds_va[64], T, bw=24, n_sub=n_sub)
        trained.append({k: v for k, v in m.items() if k != "params"})
        for res in (64, 128, 256):
            fn = make_jit_eval_rollout(arch, res, T, n_snaps, 0.20, pm, True, "convex", True, None, GAMMA, "neighborhood")
            jax.block_until_ready(fn(m["params"], ds_te[res][0, 0])[0])
            l2s, ce, mps, cl, hf, mss, sts, eks = [], [], [], [], [], [], [], []
            for i in range(ds_te[res].shape[0]):
                t0 = time.perf_counter(); tr, cf, *_, ns = fn(m["params"], ds_te[res][i, 0]); jax.block_until_ready(tr)
                mss.append((time.perf_counter() - t0) * 1000.0); sts.append(int(ns)); cl.append(float(100 * cf))
                l2s.append(float(relative_l2_error(tr[1:], ds_te[res][i, 1:])))
                ce.append(max_conservation_error(tr)); mps.append(min_rho_and_p(tr[-1])[1])
                hf.append(high_freq_energy_ratio(tr[-1], ds_te[res][i, -1]))
                if i == 0 and res in (64, 256):
                    slices_euler[f"{lbl}_{res}_rho"] = [float(x) for x in tr[-1, :, res // 2, 0]]
                    if res == 256:
                        eks = radial_kinetic_energy_spectrum(tr[-1], 64)[1]
            am, ast = float(np.mean(mss)), float(np.mean(sts))
            row = {"method": lbl, "grid": f"{res}x{res}", "n_params": m["n_params"], "ms_per_step": am / max(ast, 1),
                   "total_ms": am, "rel_l2": float(np.mean(l2s)), "max_cons_err": float(np.max(ce)),
                   "min_p": float(np.min(mps)), "clip_pct": float(np.mean(cl)), "hf_ratio": float(np.mean(hf)), "ke_spectrum_256": eks}
            neval.append(row)
            print(f"  EVAL {lbl:26s} @{res:3d} | {row['ms_per_step']:6.3f} ms/st | tot={row['total_ms']:6.1f}ms | L2={row['rel_l2']:.4e} | HF={row['hf_ratio']:.3f} | clip={row['clip_pct']:.1f}%", flush=True)

        # Sedov survival check
        @jax.jit
        def sfn(u, hh, dt, _a=arch, _p=m["params"], _pm=pm):
            return neural_flux_step_rk2(_a, _p, u[None], hh, dt, _pm, True, False, "convex", True, None, GAMMA, "neighborhood")[0][0]
        u = u0_sed; mr, mp, fail_s = float(jnp.min(u[..., 0])), float(jnp.min(pressure(u))), None
        for k in range(1, 251):
            dt = compute_cfl_dt(u, 1/64, 0.18)
            u = sfn(u, 1/64, dt)
            rr, pp = float(jnp.min(u[..., 0])), float(jnp.min(pressure(u)))
            mr, mp = min(mr, rr), min(mp, pp)
            if not bool(jnp.all(jnp.isfinite(u))) or rr <= 0 or pp <= 0:
                fail_s = k; break
        sedov_rows.append({"model": lbl, "fail_step": fail_s, "min_rho": mr, "min_p": mp})
        print(f"  SEDOV {lbl:26s}: fail={fail_s} min_rho={mr:.2e} min_p={mp:.2e}", flush=True)

    # Also save GT 256 KE spectrum
    slices_euler["gt_256_ke_spectrum"] = radial_kinetic_energy_spectrum(ds_te[256][0, -1], 64)[1]
    res_all["neural_train_v2"] = trained
    res_all["neural_eval_v2"] = neval
    res_all["sedov_v2"] = sedov_rows
    res_all["slices_euler"] = slices_euler
    save_json(res_all)

    # 4. CORRECTED 2D SWE Benchmark (TRUE high-res WB-MUSCL-MC 256x256 -> 64x64 reference!)
    print("\n=== [4/4] Corrected 2D SWE Benchmark (WB-MUSCL-MC 256x256 -> 64x64 GT!) ===", flush=True)
    res_swe, res_hi, T_swe, n_sn_swe = 64, 256, 0.16, 16
    dt_snap_s, dx = T_swe / n_sn_swe, 1.0 / res_swe

    def gen_swe_split(n, sk):
        tr64, b64s = [], []
        for i in range(n):
            sk, k1 = jax.random.split(sk)
            u0_hi, b_hi = make_swe_random_wave_ic(k1, res_hi, res_hi, jnp.float32)
            tr_hi = simulate_swe_muscl_gt(u0_hi, b_hi, T_swe, n_sn_swe, 0.18)
            tr64.append(coarsen_conservative(tr_hi, res_hi // res_swe))
            b64s.append(b_hi.reshape(res_swe, res_hi // res_swe, res_swe, res_hi // res_swe).mean(axis=(1, 3)))
        return jnp.stack(tr64, 0), jnp.stack(b64s, 0)

    t_sw0 = time.perf_counter()
    tr_U, tr_b = gen_swe_split(12, jax.random.PRNGKey(101))
    te_U, te_b = gen_swe_split(4, jax.random.PRNGKey(202))
    dam_u0_hi, dam_b_hi = make_swe_dam_break_dry(res_hi, res_hi, jnp.float32, True)
    dam_gt = coarsen_conservative(simulate_swe_muscl_gt(dam_u0_hi, dam_b_hi, T_swe, n_sn_swe, 0.18), res_hi // res_swe)
    dam_b = dam_b_hi.reshape(res_swe, res_hi // res_swe, res_swe, res_hi // res_swe).mean(axis=(1, 3))
    dam_U0 = dam_gt[0]
    print(f"  SWE 256->64 WB-MUSCL-MC reference ready in {time.perf_counter() - t_sw0:.1f}s", flush=True)

    # Train FluxNet-LAP (Lan et al. 2026)
    p_fn = init_fluxnet_lap(jax.random.PRNGKey(0), 4, 32)
    opt_fn = optax.adamw(optax.cosine_decay_schedule(2e-3, 400, 0.05), 1e-4)
    os_fn = opt_fn.init(p_fn); rng = jax.random.PRNGKey(1)
    @jax.jit
    def sfn_tr(p, oss, u0, bb, tg):
        def lf(pi):
            def bd(u, _): un = apply_fluxnet_lap(pi, u, bb); return un, un
            _, pr = jax.lax.scan(bd, u0, None, length=tg.shape[1]); pr = jnp.swapaxes(pr, 0, 1)
            return jnp.mean(jnp.abs(pr[..., 0] - tg[..., 0])) + 0.5 * relative_l2_error(pr, tg)
        l, g = jax.value_and_grad(lf)(p); u, nos = opt_fn.update(g, oss, p); return optax.apply_updates(p, u), nos, l
    for _ in range(400):
        rng, k1, k2 = jax.random.split(rng, 3)
        idx, ti = jax.random.randint(k1, (4,), 0, tr_U.shape[0]), jax.random.randint(k2, (4,), 0, n_sn_swe - 4)
        p_fn, os_fn, _ = sfn_tr(p_fn, os_fn, tr_U[idx, ti], tr_b[idx], jax.vmap(lambda i, t: tr_U[i, t + jnp.arange(1, 5)])(idx, ti))

    # Train IDP-FluxCNO-SWE
    p_sw = init_cno(jax.random.PRNGKey(7), 4, 3, 16, 0.02, "face")
    n_sub_s, dt_sub_s = 4, dt_snap_s / 4
    def sw_step(p, Ub, bb, dts):
        hb = jnp.maximum(Ub[..., 0], 0.0)
        xf = jnp.stack([hb + bb, desingularize_velocity(hb, Ub[..., 1]), desingularize_velocity(hb, Ub[..., 2]), bb], -1)
        gx, gy = _apply_face_heads(backbone_cno(p, xf), Ub, p["heads"])
        return jax.vmap(lambda u, b0, fx, fy: swe_step_rk2(u, b0, dx, dts, dx * fx, dx * fy, use_mcl=True, convex_height=True))(Ub, bb, gx, gy)
    opt_sw = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(optax.cosine_decay_schedule(1.5e-3, 250, 0.05), 1e-4))
    os_sw = opt_sw.init(p_sw)
    @jax.jit
    def ssw_tr(p, oss, u0, bb, tg):
        def lf(pi):
            sub_c = jax.checkpoint(lambda u, _: (sw_step(pi, u, bb, dt_sub_s), None))
            def iv(u, _): ue, _ = jax.lax.scan(sub_c, u, None, length=n_sub_s); return ue, ue
            _, pr = jax.lax.scan(iv, u0, None, length=tg.shape[1]); pr = jnp.swapaxes(pr, 0, 1)
            return jnp.mean(jnp.abs(pr[..., 0] - tg[..., 0])) + 0.5 * relative_l2_error(pr, tg)
        l, g = jax.value_and_grad(lf)(p); u, nos = opt_sw.update(g, oss, p); return optax.apply_updates(p, u), nos, l
    for _ in range(250):
        rng, k1, k2 = jax.random.split(rng, 3)
        idx, ti = jax.random.randint(k1, (4,), 0, tr_U.shape[0]), jax.random.randint(k2, (4,), 0, n_sn_swe - 4)
        p_sw, os_sw, _ = ssw_tr(p_sw, os_sw, tr_U[idx, ti], tr_b[idx], jax.vmap(lambda i, t: tr_U[i, t + jnp.arange(1, 5)])(idx, ti))

    def _stats(tr, gt):
        m0 = float(jnp.sum(tr[0, ..., 0]))
        return {"h_mae": float(jnp.mean(jnp.abs(tr[1:, ..., 0] - gt[1:, ..., 0]))),
                "rel_l2": float(relative_l2_error(tr[1:], gt[1:])),
                "mass_err": float(jnp.max(jnp.abs(jnp.sum(tr[..., 0], (1, 2)) - m0)) / max(m0, 1e-8)),
                "neg_h_pct": float(jnp.mean(tr[..., 0] < 0.0) * 100.0)}

    def ev_fn(u0, b, gt):
        u, ps = u0[None], [u0]
        for _ in range(n_sn_swe): u = apply_fluxnet_lap(p_fn, u, b[None]); ps.append(u[0])
        tr = jnp.stack(ps, 0); return _stats(tr, gt), tr
    def ev_wb(u0, b, gt, mode):
        @jax.jit
        def r(ui, bi):
            def iv(us, _):
                ue, _ = jax.lax.while_loop(lambda c: c[1] < dt_snap_s - 1e-7,
                    lambda c: (swe_step_rk2(c[0], bi, dx, jnp.minimum(compute_swe_cfl_dt(c[0], bi, dx, 0.18), dt_snap_s - c[1]), use_mcl=False) if mode == "llf"
                               else swe_muscl_step_rk2(c[0], bi, dx, jnp.minimum(compute_swe_cfl_dt(c[0], bi, dx, 0.18), dt_snap_s - c[1])),
                               c[1] + jnp.minimum(compute_swe_cfl_dt(c[0], bi, dx, 0.18), dt_snap_s - c[1])),
                    (us, jnp.asarray(0.0, jnp.float32)))
                return ue, ue
            _, sn = jax.lax.scan(iv, ui, None, length=n_sn_swe); return jnp.concatenate([ui[None], sn], 0)
        tr = r(u0, b); return _stats(tr, gt), tr
    def ev_sw(u0, b, gt):
        @jax.jit
        def r(ui, bi):
            def iv(us, _):
                ue, _ = jax.lax.while_loop(lambda c: c[1] < dt_snap_s - 1e-7,
                    lambda c: (sw_step(p_sw, c[0][None], bi[None], jnp.minimum(compute_swe_cfl_dt(c[0], bi, dx, 0.18), dt_snap_s - c[1]))[0],
                               c[1] + jnp.minimum(compute_swe_cfl_dt(c[0], bi, dx, 0.18), dt_snap_s - c[1])),
                    (us, jnp.asarray(0.0, jnp.float32)))
                return ue, ue
            _, sn = jax.lax.scan(iv, ui, None, length=n_sn_swe); return jnp.concatenate([ui[None], sn], 0)
        tr = r(u0, b); return _stats(tr, gt), tr

    id_out = {}
    for nm, f in [("WB-LLF", lambda u, b, g: ev_wb(u, b, g, "llf")),
                  ("WB-MUSCL-MC", lambda u, b, g: ev_wb(u, b, g, "muscl")),
                  ("FluxNet-LAP", ev_fn),
                  ("IDP-FluxCNO-SWE", ev_sw)]:
        ms = [f(te_U[i, 0], te_b[i], te_U[i])[0] for i in range(4)]
        id_out[nm] = {k: float(np.mean([x[k] for x in ms])) for k in ("h_mae", "rel_l2", "mass_err", "neg_h_pct")}

    ood_out, dam_slices = {}, {"b": [float(x) for x in dam_b[:, 32]], "gt_h": [float(x) for x in dam_gt[-1, :, 32, 0]]}
    for nm, f in [("WB-LLF", lambda u, b, g: ev_wb(u, b, g, "llf")),
                  ("WB-MUSCL-MC", lambda u, b, g: ev_wb(u, b, g, "muscl")),
                  ("FluxNet-LAP", ev_fn),
                  ("IDP-FluxCNO-SWE", ev_sw)]:
        st, tr = f(dam_U0, dam_b, dam_gt)
        ood_out[nm] = st
        dam_slices[nm] = [float(x) for x in tr[-1, :, 32, 0]]

    # 100-step Lake-at-rest with protruding dry island
    xs = (jnp.arange(res_swe, dtype=jnp.float32) + 0.5) * dx
    X, Y = jnp.meshgrid(xs, xs, indexing="ij")
    b_lar = 1.6 * jnp.exp(-((X - 0.5) ** 2 + (Y - 0.5) ** 2) / (2.0 * 0.12 ** 2))
    U_lar = jnp.stack([jnp.maximum(0.0, 1.0 - b_lar), jnp.zeros_like(b_lar), jnp.zeros_like(b_lar)], -1)
    dt_lar = compute_swe_cfl_dt(U_lar, b_lar, dx, 0.18)
    uf_fn = U_lar
    for _ in range(100):
        uf_fn = apply_fluxnet_lap(p_fn, uf_fn[None], b_lar[None])[0]
    uf_sw = jax.lax.fori_loop(0, 100, lambda i, s: sw_step(p_sw, s[None], b_lar[None], dt_lar)[0], U_lar)
    lar_out = {
        "FluxNet-LAP_100step_max_err": float(jnp.max(jnp.abs(uf_fn - U_lar))),
        "IDP-FluxCNO-SWE_100step_max_err": float(jnp.max(jnp.abs(uf_sw - U_lar))),
    }
    res_all["swe_corrected_256gt"] = {
        "id_test": id_out, "ood_dry_dam_break": ood_out,
        "lake_at_rest_100step": lar_out, "dam_1d_slices": dam_slices,
    }
    print("  SWE ID (vs 256->64 MUSCL-MC):", json.dumps(id_out), flush=True)
    print("  SWE OOD Dry Dam Break (vs 256->64 MUSCL-MC):", json.dumps(ood_out), flush=True)
    print("  SWE Lake-at-rest 100 steps:", lar_out, flush=True)

    save_json(res_all)
    print(f"\n=== ALL v2 GAPS COMPLETE! Saved {OUT_PATH} ===", flush=True)


if __name__ == "__main__":
    main()
