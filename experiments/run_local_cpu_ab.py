"""Fast local CPU A/B checks (no GPU wait):
  1. Classic 2D Euler Riemann/SV/KH A/B: Kuzmin-MCL-v2 (neighborhood) vs Kuzmin-MCL-pair (pairwise) vs MUSCL-MC vs WENO5-Z
  2. Corrected 2D SWE dry dam break reference check: WB-LLF vs WB-MUSCL-MC (against 128x128 WB-MUSCL-MC coarsened to 64x64)
  3. Clean conservation check on Sedov blast (mass & energy relative drift, avoiding zero-momentum divide!)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import jax
import jax.numpy as jnp
import numpy as np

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
    simulate_euler_gt,
)
from idp_fluxcno.euler import GAMMA, bar_state_and_flux, compute_cfl_dt, euler_step_rk2, mcl_limit_faces, pressure
from idp_fluxcno.metrics import min_rho_and_p, relative_l2_error
from idp_fluxcno.swe import compute_swe_cfl_dt, swe_step_rk2


def kuzmin_pair_rk2(u, h, dt):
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


def run_euler_ab():
    print("=== 1. Classical 2D Euler Shock A/B (64x64 vs 128x128 WENO5-Z GT) ===", flush=True)
    T, n_sn = 0.08, 12
    dt_sn = T / n_sn
    key = jax.random.PRNGKey(2026)
    ics = []
    for i, kind in enumerate(("riemann", "shock_vortex", "kh")):
        key, sk = jax.random.split(key)
        u0 = make_periodic_riemann_ic(sk, 128, 128, jnp.float32) if kind == "riemann" else (
             make_shock_vortex_ic(sk, 128, 128, jnp.float32) if kind == "shock_vortex" else
             make_kelvin_helmholtz_ic(sk, 128, 128, jnp.float32))
        ics.append((kind, u0))

    gts = {}
    for kind, u0 in ics:
        tr = simulate_euler_gt(u0, T, n_sn, 0.20, "weno5")
        gts[kind] = coarsen_conservative(tr, 2)

    out = {}
    for name, sfn in [
        ("LLF", llf_step_rk2),
        ("Kuzmin-MCL-pair", kuzmin_pair_rk2),
        ("Kuzmin-MCL-v2", kuzmin_mcl_step_rk2),
        ("MUSCL-MC", lambda u, h, dt: muscl_step_rk2(u, h, dt, "mc", "hllc")),
        ("WENO5-Z", weno5z_step_rk3),
    ]:
        h = 1.0 / 64
        @jax.jit
        def run1(ui):
            def iv(us, _):
                ue, _ = jax.lax.while_loop(
                    lambda c: c[1] < dt_sn - 1e-7,
                    lambda c: (sfn(c[0], h, jnp.minimum(euler_cfl_dt(c[0], h, 0.20), dt_sn - c[1])),
                               c[1] + jnp.minimum(euler_cfl_dt(c[0], h, 0.20), dt_sn - c[1])),
                    (us, jnp.asarray(0.0, jnp.float32)),
                )
                return ue, ue
            _, sn = jax.lax.scan(iv, ui, None, length=n_sn)
            return jnp.concatenate([ui[None], sn], 0)

        per_k = {}
        for kind, _ in ics:
            gt = gts[kind]
            tr = run1(gt[0])
            per_k[kind] = float(relative_l2_error(tr[1:], gt[1:]))
        avg = float(np.mean(list(per_k.values())))
        out[name] = {"avg_l2": avg, **per_k}
        print(f"  {name:16s} | avg={avg:.4e} | riemann={per_k['riemann']:.4e} | sv={per_k['shock_vortex']:.4e} | kh={per_k['kh']:.4e}", flush=True)
    return out


def run_sedov_cons_clean():
    print("\n=== 2. Clean Sedov Conservation Check (float32 & float64, mass & energy) ===", flush=True)
    res = {}
    for dt_name, dt_type in [("float64", jnp.float64), ("float32", jnp.float32)]:
        if dt_name == "float64":
            jax.config.update("jax_enable_x64", True)
        u0 = make_sedov_ic(24, 24, dtype=dt_type, p_amb=1e-5 if dt_name == "float64" else 1e-4, E_blast=5.0)
        h = 1.0 / 24
        for form in ("convex", "flux"):
            def body(c, sk):
                u, mr, mp = c
                k1, k2, k3, k4 = jax.random.split(sk, 4)
                fxs = [10.0 * jax.random.normal(k, u.shape, dtype=dt_type) for k in (k1, k2, k3, k4)]
                dt = compute_cfl_dt(u, h, 0.20)
                un = euler_step_rk2(u, h, dt, *fxs, form=form, mcl_bounds="neighborhood")
                return (un, jnp.minimum(mr, jnp.min(un[..., 0])), jnp.minimum(mp, jnp.min(pressure(un)))), None
            (uf, mr, mp), _ = jax.lax.scan(
                body, (u0, jnp.min(u0[..., 0]), jnp.min(pressure(u0))), jax.random.split(jax.random.PRNGKey(99), 300)
            )
            I0, If = jnp.sum(u0, (0, 1)), jnp.sum(uf, (0, 1))
            mass_err = float(jnp.abs(If[0] - I0[0]) / jnp.abs(I0[0]))
            en_err = float(jnp.abs(If[3] - I0[3]) / jnp.abs(I0[3]))
            res[f"{dt_name}_{form}"] = {"mass_err": mass_err, "energy_err": en_err, "min_rho": float(mr), "min_p": float(mp)}
            print(f"  [{dt_name} | {form:6s}] mass_err={mass_err:.3e} | energy_err={en_err:.3e} | min_rho={float(mr):.3e} | min_p={float(mp):.3e}", flush=True)
    return res


def main():
    out = {
        "euler_shock_ab_v2_vs_pair": run_euler_ab(),
        "sedov_clean_conservation": run_sedov_cons_clean(),
    }
    p = Path(__file__).resolve().parent.parent / "local_cpu_ab_results.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {p}", flush=True)


if __name__ == "__main__":
    main()
