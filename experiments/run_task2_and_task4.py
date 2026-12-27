"""Fast, surgical GPU run on Colab T4 (idp3):
  1. TASK 4: Repaired 2D SWE (Kuzmin-2020 neighborhood MCL + recon slope head on eta,vx,vy)
             vs WB-LLF, WB-MUSCL-MC, FluxNet-LAP against WB-MUSCL-MC 256->64 GT.
  2. TASK 2: Long turbulent horizon 2D Kelvin-Helmholtz (T=0.60, n_snaps=60 -> small n_sub~10!),
             3 seeds (0, 1, 2) for MLP-recon-v2, IDP-FluxUNet-recon-v2, IDP-FluxCNO-recon-v2
             vs WENO5-Z (64, 128) & Kuzmin-MCL-v2 (64, 128) + KE spectrum error!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

sys.path.insert(0, "/content/idp_fluxcno/src")

import jax
import jax.numpy as jnp
import optax

from idp_fluxcno.baselines import (
    euler_cfl_dt,
    kuzmin_mcl_step_rk2,
    muscl_step_rk2,
    swe_muscl_step_rk2,
    weno5z_step_rk3,
)
from idp_fluxcno.datasets import (
    coarsen_conservative,
    make_kelvin_helmholtz_ic,
    make_swe_dam_break_dry,
    make_swe_random_wave_ic,
    simulate_euler_gt,
)
from idp_fluxcno.euler import GAMMA, compute_cfl_dt
from idp_fluxcno.flux_ops import make_jit_eval_rollout, rollout_snapshots
from idp_fluxcno.metrics import grad_l1_loss, radial_kinetic_energy_spectrum, relative_l2_error
from idp_fluxcno.models import (
    _apply_slope_head,
    apply_fluxnet_lap,
    backbone_cno,
    count_params,
    init_cno,
    init_euler_model,
    init_fluxnet_lap,
)
from idp_fluxcno.swe import (
    compute_swe_cfl_dt,
    desingularize_velocity,
    swe_step_recon_mcl_rk2,
    swe_step_rk2,
)

OUT_PATH = Path("/content/task2_and_task4.json")


def save_json(d: Dict[str, Any]):
    OUT_PATH.write_text(json.dumps(d, indent=2), encoding="utf-8")


def sample_batch(rng, trajs, bs, rlen):
    nt, nl = trajs.shape[0], trajs.shape[1]
    k1, k2 = jax.random.split(rng)
    ti = jax.random.randint(k1, (bs,), 0, nt)
    t0 = jax.random.randint(k2, (bs,), 0, nl - rlen)
    return trajs[ti, t0], jax.vmap(lambda a, b: trajs[a, b + jnp.arange(1, rlen + 1)])(ti, t0)


def run_task4_swe() -> Dict[str, Any]:
    print("\n=== TASK 4: Repaired 2D SWE (Kuzmin-2020 Neighborhood MCL + Recon Head) ===", flush=True)
    res_swe, res_hi, T_swe, n_sn_swe = 64, 256, 0.16, 16
    dt_snap_s, dx = T_swe / n_sn_swe, 1.0 / res_swe

    def sim_swe_muscl(u0, b):
        d = 1.0 / u0.shape[0]
        @jax.jit
        def run(ui, bi):
            def iv(us, _):
                ue, _ = jax.lax.while_loop(
                    lambda c: c[1] < dt_snap_s - 1e-7,
                    lambda c: (swe_muscl_step_rk2(c[0], bi, d, jnp.minimum(compute_swe_cfl_dt(c[0], bi, d, 0.18), dt_snap_s - c[1])),
                               c[1] + jnp.minimum(compute_swe_cfl_dt(c[0], bi, d, 0.18), dt_snap_s - c[1])),
                    (us, jnp.asarray(0.0, jnp.float32)),
                )
                return ue, ue
            _, sn = jax.lax.scan(iv, ui, None, length=n_sn_swe)
            return jnp.concatenate([ui[None], sn], 0)
        return run(u0, b)

    def gen_swe(n, sk):
        t64, b64 = [], []
        for _ in range(n):
            sk, k1 = jax.random.split(sk)
            uh, bh = make_swe_random_wave_ic(k1, res_hi, res_hi, jnp.float32)
            trh = sim_swe_muscl(uh, bh)
            t64.append(coarsen_conservative(trh, 4))
            b64.append(bh.reshape(64, 4, 64, 4).mean(axis=(1, 3)))
        return jnp.stack(t64, 0), jnp.stack(b64, 0)

    t0 = time.perf_counter()
    tr_U, tr_b = gen_swe(12, jax.random.PRNGKey(101))
    te_U, te_b = gen_swe(4, jax.random.PRNGKey(202))
    du_h, db_h = make_swe_dam_break_dry(res_hi, res_hi, jnp.float32, True)
    dam_gt = coarsen_conservative(sim_swe_muscl(du_h, db_h), 4)
    dam_b = db_h.reshape(64, 4, 64, 4).mean(axis=(1, 3))
    dam_U0 = dam_gt[0]
    print(f"  SWE 256->64 WB-MUSCL-MC GT ready in {time.perf_counter()-t0:.1f}s", flush=True)

    # FluxNet-LAP
    p_fn = init_fluxnet_lap(jax.random.PRNGKey(0), 4, 32)
    opt_fn = optax.adamw(optax.cosine_decay_schedule(2e-3, 400, 0.05), 1e-4)
    os_fn = opt_fn.init(p_fn); rng = jax.random.PRNGKey(1)
    @jax.jit
    def sfn_tr(p, oss, u0, bb, tg):
        def lf(pi):
            _, pr = jax.lax.scan(lambda u, _: (apply_fluxnet_lap(pi, u, bb), apply_fluxnet_lap(pi, u, bb)), u0, None, length=tg.shape[1])
            pr = jnp.swapaxes(pr, 0, 1)
            return jnp.mean(jnp.abs(pr[..., 0] - tg[..., 0])) + 0.5 * relative_l2_error(pr, tg)
        l, g = jax.value_and_grad(lf)(p); u, nos = opt_fn.update(g, oss, p); return optax.apply_updates(p, u), nos, l
    for _ in range(400):
        rng, k1, k2 = jax.random.split(rng, 3)
        idx, ti = jax.random.randint(k1, (4,), 0, 12), jax.random.randint(k2, (4,), 0, n_sn_swe - 4)
        p_fn, os_fn, _ = sfn_tr(p_fn, os_fn, tr_U[idx, ti], tr_b[idx], jax.vmap(lambda i, t: tr_U[i, t + jnp.arange(1, 5)])(idx, ti))

    # REPAIRED IDP-FluxCNO-SWE-v2 (CNO slope head + Audusse recon + Kuzmin-2020 neighborhood MCL!)
    p_sw = init_cno(jax.random.PRNGKey(7), in_c=4, out_c=3, base_w=16, out_init_std=0.02, head_kind="slope")
    n_sub_s, dt_sub_s = 4, dt_snap_s / 4
    def sw_v2_step(p, Ub, bb, dts):
        hb = jnp.maximum(Ub[..., 0], 0.0)
        xf = jnp.stack([hb + bb, desingularize_velocity(hb, Ub[..., 1]), desingularize_velocity(hb, Ub[..., 2]), bb], -1)
        px, py = _apply_slope_head(backbone_cno(p, xf), p["heads"], out_c=3)
        return jax.vmap(lambda u, b0, a, c: swe_step_recon_mcl_rk2(u, b0, dx, dts, a, c, use_mcl=True))(Ub, bb, px, py)

    opt_sw = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(optax.cosine_decay_schedule(1.5e-3, 350, 0.05), 1e-4))
    os_sw = opt_sw.init(p_sw)
    @jax.jit
    def ssw_tr(p, oss, u0, bb, tg):
        def lf(pi):
            sub_c = jax.checkpoint(lambda u, _: (sw_v2_step(pi, u, bb, dt_sub_s), None))
            def iv(u, _): ue, _ = jax.lax.scan(sub_c, u, None, length=n_sub_s); return ue, ue
            _, pr = jax.lax.scan(iv, u0, None, length=tg.shape[1]); pr = jnp.swapaxes(pr, 0, 1)
            return jnp.mean(jnp.abs(pr[..., 0] - tg[..., 0])) + 0.5 * relative_l2_error(pr, tg)
        l, g = jax.value_and_grad(lf)(p); u, nos = opt_sw.update(g, oss, p); return optax.apply_updates(p, u), nos, l
    t_tr = time.perf_counter()
    for s in range(350):
        rng, k1, k2 = jax.random.split(rng, 3)
        idx, ti = jax.random.randint(k1, (4,), 0, 12), jax.random.randint(k2, (4,), 0, n_sn_swe - 4)
        p_sw, os_sw, l = ssw_tr(p_sw, os_sw, tr_U[idx, ti], tr_b[idx], jax.vmap(lambda i, t: tr_U[i, t + jnp.arange(1, 5)])(idx, ti))
        if s % 100 == 0 or s == 349:
            print(f"  [IDP-FluxCNO-SWE-v2] {s:3d}/350 loss={float(l):.5f} ({time.perf_counter()-t_tr:.1f}s)", flush=True)

    def _st(tr, gt):
        m0 = float(jnp.sum(tr[0, ..., 0]))
        return {"h_mae": float(jnp.mean(jnp.abs(tr[1:, ..., 0] - gt[1:, ..., 0]))),
                "rel_l2": float(relative_l2_error(tr[1:], gt[1:])),
                "mass_err": float(jnp.max(jnp.abs(jnp.sum(tr[..., 0], (1, 2)) - m0)) / max(m0, 1e-8)),
                "neg_h_pct": float(jnp.mean(tr[..., 0] < 0.0) * 100.0)}

    def ev_fn(u0, b, gt):
        u, ps = u0[None], [u0]
        for _ in range(n_sn_swe): u = apply_fluxnet_lap(p_fn, u, b[None]); ps.append(u[0])
        return _st(jnp.stack(ps, 0), gt)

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
        return _st(r(u0, b), gt)

    def ev_sw(u0, b, gt):
        @jax.jit
        def r(ui, bi):
            def iv(us, _):
                ue, _ = jax.lax.while_loop(lambda c: c[1] < dt_snap_s - 1e-7,
                    lambda c: (sw_v2_step(p_sw, c[0][None], bi[None], jnp.minimum(compute_swe_cfl_dt(c[0], bi, dx, 0.18), dt_snap_s - c[1]))[0],
                               c[1] + jnp.minimum(compute_swe_cfl_dt(c[0], bi, dx, 0.18), dt_snap_s - c[1])),
                    (us, jnp.asarray(0.0, jnp.float32)))
                return ue, ue
            _, sn = jax.lax.scan(iv, ui, None, length=n_sn_swe); return jnp.concatenate([ui[None], sn], 0)
        return _st(r(u0, b), gt)

    xs = (jnp.arange(64, dtype=jnp.float32) + 0.5) * dx
    X, Y = jnp.meshgrid(xs, xs, indexing="ij")
    b_lar = 1.6 * jnp.exp(-((X - 0.5) ** 2 + (Y - 0.5) ** 2) / (2.0 * 0.12 ** 2))
    U_lar = jnp.stack([jnp.maximum(0.0, 1.0 - b_lar), jnp.zeros_like(b_lar), jnp.zeros_like(b_lar)], -1)
    dt_lar = compute_swe_cfl_dt(U_lar, b_lar, dx, 0.18)
    uf_fn = U_lar
    for _ in range(100): uf_fn = apply_fluxnet_lap(p_fn, uf_fn[None], b_lar[None])[0]
    uf_sw = jax.lax.fori_loop(0, 100, lambda i, s: sw_v2_step(p_sw, s[None], b_lar[None], dt_lar)[0], U_lar)

    t4 = {
        "id_test": {nm: {k: float(np.mean([f(te_U[i, 0], te_b[i], te_U[i])[k] for i in range(4)])) for k in ("h_mae", "rel_l2", "mass_err", "neg_h_pct")}
                    for nm, f in [("WB-LLF", lambda u,b,g: ev_wb(u,b,g,"llf")), ("WB-MUSCL-MC", lambda u,b,g: ev_wb(u,b,g,"muscl")), ("FluxNet-LAP", ev_fn), ("IDP-FluxCNO-SWE-v2", ev_sw)]},
        "ood_dam_break": {"WB-LLF": ev_wb(dam_U0, dam_b, dam_gt, "llf"), "WB-MUSCL-MC": ev_wb(dam_U0, dam_b, dam_gt, "muscl"),
                          "FluxNet-LAP": ev_fn(dam_U0, dam_b, dam_gt), "IDP-FluxCNO-SWE-v2": ev_sw(dam_U0, dam_b, dam_gt)},
        "lake_at_rest_100step": {"FluxNet-LAP": float(jnp.max(jnp.abs(uf_fn - U_lar))), "IDP-FluxCNO-SWE-v2": float(jnp.max(jnp.abs(uf_sw - U_lar)))},
    }
    print("  TASK 4 ID :", json.dumps(t4["id_test"]), flush=True)
    print("  TASK 4 OOD:", json.dumps(t4["ood_dam_break"]), flush=True)
    print("  TASK 4 LAR:", t4["lake_at_rest_100step"], flush=True)
    return t4


def run_task2_kh() -> Dict[str, Any]:
    print("\n=== TASK 2: Long Turbulent Horizon 2D KH (T=0.60, n_sn=60, 3 seeds!) ===", flush=True)
    T_kh, n_sn_kh = 0.60, 60
    dt_snap = T_kh / n_sn_kh
    kh_tr, kh_va, kh_te = {64: [], 128: []}, {64: [], 128: []}, {64: [], 128: []}
    k_kh = jax.random.PRNGKey(777)
    for split, n_tr in [(kh_tr, 6), (kh_va, 2), (kh_te, 3)]:
        for _ in range(n_tr):
            k_kh, sk = jax.random.split(k_kh)
            u0 = make_kelvin_helmholtz_ic(sk, 256, 256, jnp.float32)
            tr = simulate_euler_gt(u0, T_kh, n_sn_kh, 0.20, "weno5")
            split[64].append(coarsen_conservative(tr, 4))
            split[128].append(coarsen_conservative(tr, 2))
    kh_tr = {r: jnp.stack(v, 0) for r, v in kh_tr.items()}
    kh_va = {r: jnp.stack(v, 0) for r, v in kh_va.items()}
    kh_te = {r: jnp.stack(v, 0) for r, v in kh_te.items()}
    # Exact substeps per snapshot (dt_snap = 0.01 -> ~10 substeps instead of 25!)
    dts = jax.vmap(lambda u: compute_cfl_dt(u, 1/64, 0.20))(kh_tr[64][:, ::15].reshape(-1, 64, 64, 4))
    n_sub = max(int(np.ceil(1.10 * dt_snap / float(jnp.min(dts)))), 1)
    print(f"  KH T=0.60 dataset ready (dt_snap={dt_snap:.3f}, n_sub={n_sub})", flush=True)

    def eval_cl(sfn, test_t, res):
        h = 1.0 / res
        @jax.jit
        def r1(ui):
            def iv(us, _):
                ue, _, ns = jax.lax.while_loop(
                    lambda c: c[1] < dt_snap - 1e-7,
                    lambda c: (sfn(c[0], h, jnp.minimum(euler_cfl_dt(c[0], h, 0.20), dt_snap - c[1])),
                               c[1] + jnp.minimum(euler_cfl_dt(c[0], h, 0.20), dt_snap - c[1]), c[2] + 1),
                    (us, jnp.asarray(0.0, jnp.float32), jnp.asarray(0, jnp.int32)),
                )
                return ue, (ue, ns)
            _, (sn, nss) = jax.lax.scan(iv, ui, None, length=n_sn_kh)
            return jnp.concatenate([ui[None], sn], 0), jnp.sum(nss)
        jax.block_until_ready(r1(test_t[0, 0])[0])
        l2s, l2_end, kes, mss, sts = [], [], [], [], []
        for i in range(test_t.shape[0]):
            t0 = time.perf_counter(); tr, ns = r1(test_t[i, 0]); jax.block_until_ready(tr)
            mss.append((time.perf_counter() - t0) * 1000.0); sts.append(int(ns))
            l2s.append(float(relative_l2_error(tr[1:], test_t[i, 1:])))
            l2_end.append(float(relative_l2_error(tr[-1:], test_t[i, -1:])))
            _, ek_p = radial_kinetic_energy_spectrum(tr[-1], 32)
            _, ek_g = radial_kinetic_energy_spectrum(test_t[i, -1], 32)
            kes.append(float(np.linalg.norm(np.array(ek_p) - np.array(ek_g)) / max(np.linalg.norm(ek_g), 1e-12)))
        am, ast = float(np.mean(mss)), float(np.mean(sts))
        return {"rel_l2": float(np.mean(l2s)), "rel_l2_final": float(np.mean(l2_end)), "ke_rel_err": float(np.mean(kes)), "ms_per_step": am / max(ast, 1)}

    t2_cl = {}
    for res in (64, 128):
        for bn, sfn in [("WENO5-Z", weno5z_step_rk3), ("Kuzmin-MCL-v2", kuzmin_mcl_step_rk2), ("MUSCL-MC", lambda u, h, dt: muscl_step_rk2(u, h, dt, "mc", "hllc"))]:
            r = eval_cl(sfn, kh_te[res], res)
            t2_cl[f"{bn}@{res}"] = r
            print(f"  CLASSICAL {bn:14s} @{res:3d} | L2={r['rel_l2']:.4e} (final={r['rel_l2_final']:.4e}) | KE={r['ke_rel_err']:.4e} | {r['ms_per_step']:.3f} ms/st", flush=True)

    t2_nn = {}
    curr = [(2, 70), (4, 50)]
    for arch, bw, lbl in [("mlp", 24, "MLP-recon-v2"), ("unet", 24, "IDP-FluxUNet-recon-v2"), ("cno", 24, "IDP-FluxCNO-recon-v2")]:
        seeds_out = []
        for seed in (0, 1, 2):
            rng = jax.random.PRNGKey(seed)
            rng, ik = jax.random.split(rng)
            params = init_euler_model(arch, ik, base_width=bw, out_init_std=0.02, head_kind="slope")
            np_cnt = count_params(params)
            tot = sum(ns for _, ns in curr)
            opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(optax.cosine_decay_schedule(1.5e-3, tot, 0.05), 1e-4))
            os_s = opt.init(params)
            t_tr = time.perf_counter()
            for rlen, n_st in curr:
                @jax.jit
                def tstep(p, oss, u0, tg):
                    def lf(pi):
                        pr, _, _, _, mc = rollout_snapshots(arch, pi, u0, dt_snap, rlen, n_sub, "recon", True, True, "convex", True, None, GAMMA, "neighborhood")
                        return relative_l2_error(pr, tg) + 0.1 * grad_l1_loss(pr, tg) + 1e-3 * mc
                    l, g = jax.value_and_grad(lf)(p); upd, nos = opt.update(g, oss, p); return optax.apply_updates(p, upd), nos, l
                for _ in range(n_st):
                    rng, bk = jax.random.split(rng)
                    u0, tg = sample_batch(bk, kh_tr[64], 4, rlen)
                    params, os_s, _ = tstep(params, os_s, u0, tg)

            row_s = {"seed": seed, "n_params": np_cnt, "train_s": time.perf_counter() - t_tr}
            for res in (64, 128):
                fn = make_jit_eval_rollout(arch, res, T_kh, n_sn_kh, 0.20, "recon", True, "convex", True, None, GAMMA, "neighborhood")
                jax.block_until_ready(fn(params, kh_te[res][0, 0])[0])
                l2s, l2e, kes, mss, sts = [], [], [], [], []
                for i in range(kh_te[res].shape[0]):
                    t0 = time.perf_counter(); tr, *_, ns = fn(params, kh_te[res][i, 0]); jax.block_until_ready(tr)
                    mss.append((time.perf_counter() - t0) * 1000.0); sts.append(int(ns))
                    l2s.append(float(relative_l2_error(tr[1:], kh_te[res][i, 1:])))
                    l2e.append(float(relative_l2_error(tr[-1:], kh_te[res][i, -1:])))
                    _, ek_p = radial_kinetic_energy_spectrum(tr[-1], 32)
                    _, ek_g = radial_kinetic_energy_spectrum(kh_te[res][i, -1], 32)
                    kes.append(float(np.linalg.norm(np.array(ek_p) - np.array(ek_g)) / max(np.linalg.norm(ek_g), 1e-12)))
                am, ast = float(np.mean(mss)), float(np.mean(sts))
                row_s[str(res)] = {"rel_l2": float(np.mean(l2s)), "rel_l2_final": float(np.mean(l2e)), "ke_rel_err": float(np.mean(kes)), "ms_per_step": am / max(ast, 1)}
            seeds_out.append(row_s)
            print(f"  {lbl:22s} s={seed} ({row_s['train_s']:4.0f}s) | @64 L2={row_s['64']['rel_l2']:.4e} KE={row_s['64']['ke_rel_err']:.4e} | @128 L2={row_s['128']['rel_l2']:.4e} KE={row_s['128']['ke_rel_err']:.4e}", flush=True)
        t2_nn[lbl] = seeds_out
    return {"classical": t2_cl, "neural_3seed": t2_nn}


def main():
    out = {}
    out["task4_swe_repaired"] = run_task4_swe()
    save_json(out)
    out["task2_kh_long_T060"] = run_task2_kh()
    save_json(out)
    print("\n=== TASK 4 + TASK 2 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
