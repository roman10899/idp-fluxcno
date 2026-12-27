"""Physics-aware neural flux parameterizations & checkpointed SSP-RK2 + MCL rollouts.

Three parameterizations (for Ablation A2):
  - "raw"   : f_raw_ij = g_theta(u)_ij                         (dimensional, NOT scale-invariant!)
  - "diag"  : f_raw_ij = 2*d_ij * (g_theta(u)_ij * (u_R - u_L)) (scale-invariant diagonal antidiffusion)
  - "recon" : cell-wise neural slope limiter psi_i in [0, 2] producing reconstructed
              face states (u_hat_L, u_hat_R) and f_raw_ij = s_ij*(F_LLF - F_HLLC(u_hat_L, u_hat_R))
              (scale-invariant, exact 2nd-order dispersion & cross-variable coupling!)
"""

from __future__ import annotations

from typing import Any, Dict, Literal, Tuple

import jax
import jax.numpy as jnp

from .baselines import _cons_to_prim, _minmod, _prim_to_cons, hllc_flux
from .euler import (
    GAMMA,
    bar_state_and_flux,
    compute_cfl_dt,
    compute_neighborhood_rho_bounds,
    mcl_limit_faces_with_stats,
    pressure,
)
from .models import apply_euler_model

ParamMode = Literal["raw", "diag", "recon"]


def extract_cell_features(u: jax.Array, gamma: float = GAMMA) -> jax.Array:
    eps = jnp.asarray(1e-6 if u.dtype == jnp.float32 else 1e-12, dtype=u.dtype)
    rho = jnp.maximum(u[..., 0], eps)
    vx = u[..., 1] / rho
    vy = u[..., 2] / rho
    p = jnp.maximum(pressure(u, gamma=gamma), eps)
    return jnp.stack([jnp.log(rho), vx, vy, jnp.log(p)], axis=-1)


def _recon_face_flux(
    u: jax.Array, psi_x: jax.Array, psi_y: jax.Array, gamma: float = GAMMA
) -> Tuple[jax.Array, jax.Array]:
    """Reconstruct face states using neural slope limiters psi in [0, 2] and evaluate HLLC."""
    eps = 1e-6 if u.dtype == jnp.float32 else 1e-10
    w = _cons_to_prim(u, gamma=gamma, eps=eps)

    def _dir(axis: int, psi: jax.Array):
        dm = w - jnp.roll(w, 1, axis=axis)
        dp = jnp.roll(w, -1, axis=axis) - w
        # Smooth centered/minmod base slope modulated by neural limiter psi in [0, 2]
        same_sign = (dm * dp) > 0.0
        mm = _minmod(dm, dp)
        # Neural limiter blends smoothly between 0 and up to 2*minmod (covers full Sweby region!)
        slope = jnp.where(same_sign, psi * mm, 0.0)
        wl, wr = w - 0.5 * slope, w + 0.5 * slope
        bad = (wl[..., 0] <= eps) | (wr[..., 0] <= eps) | (wl[..., 3] <= eps) | (wr[..., 3] <= eps)
        slope = jnp.where(bad[..., None], 0.0, slope)
        w_L = w + 0.5 * slope
        w_R = jnp.roll(w - 0.5 * slope, -1, axis=axis)
        return hllc_flux(_prim_to_cons(w_L, gamma), _prim_to_cons(w_R, gamma), axis, gamma=gamma, eps=eps)

    return _dir(0, psi_x), _dir(1, psi_y)


def _neural_euler_stage(
    arch: str,
    params: Dict[str, Any],
    u: jax.Array,
    h: float,
    dt: jax.Array,
    param_mode: ParamMode = "diag",
    use_mcl: bool = True,
    use_entropy_fix: bool = False,
    form: Literal["convex", "flux"] = "convex",
    cell_centered: bool = True,
    max_mode: int | None = None,
    gamma: float = GAMMA,
    safety_factor: float = 1.05,
    mcl_bounds: Literal["neighborhood", "pairwise"] = "neighborhood",
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    x_feat = extract_cell_features(u, gamma=gamma)
    head_kind = "slope" if param_mode == "recon" else "face"
    gx, gy = apply_euler_model(
        arch, params, x_feat, u, head_kind=head_kind,
        cell_centered=cell_centered, max_mode=max_mode,
    )

    def _single(u_s, gx_s, gy_s):
        u_Rx = jnp.roll(u_s, -1, axis=0)
        u_Ry = jnp.roll(u_s, -1, axis=1)
        lam_x, d_x, ub_x, F_llf_x = bar_state_and_flux(u_s, u_Rx, 0, h, gamma, safety_factor, "gp")
        lam_y, d_y, ub_y, F_llf_y = bar_state_and_flux(u_s, u_Ry, 1, h, gamma, safety_factor, "gp")

        if param_mode == "diag":
            f_raw_x = (2.0 * d_x)[..., None] * (gx_s * (u_Rx - u_s))
            f_raw_y = (2.0 * d_y)[..., None] * (gy_s * (u_Ry - u_s))
        elif param_mode == "recon":
            F_ho_x, F_ho_y = _recon_face_flux(u_s, gx_s, gy_s, gamma=gamma)
            f_raw_x = h * (F_llf_x - F_ho_x)
            f_raw_y = h * (F_llf_y - F_ho_y)
        elif param_mode == "raw":
            f_raw_x = gx_s
            f_raw_y = gy_s
        else:
            raise ValueError(f"Unknown param_mode: {param_mode!r}")

        if use_mcl:
            if mcl_bounds == "neighborhood":
                rmin_i, rmax_i = compute_neighborhood_rho_bounds(u_s, ub_x, ub_y, bc="periodic")
                rx_mL, rx_pL = rmin_i, rmax_i
                rx_mR, rx_pR = jnp.roll(rmin_i, -1, axis=0), jnp.roll(rmax_i, -1, axis=0)
                ry_mL, ry_pL = rmin_i, rmax_i
                ry_mR, ry_pR = jnp.roll(rmin_i, -1, axis=1), jnp.roll(rmax_i, -1, axis=1)
            else:
                rx_mL = rx_pL = rx_mR = rx_pR = None
                ry_mL = ry_pL = ry_mR = ry_pR = None
            f_sx, cr_x, ce_x = mcl_limit_faces_with_stats(
                u_s, u_Rx, ub_x, d_x, f_raw_x,
                use_entropy_fix=use_entropy_fix, normal_axis=0, face_len=h, gamma=gamma,
                rmin_L=rx_mL, rmax_L=rx_pL, rmin_R=rx_mR, rmax_R=rx_pR,
            )
            f_sy, cr_y, ce_y = mcl_limit_faces_with_stats(
                u_s, u_Ry, ub_y, d_y, f_raw_y,
                use_entropy_fix=use_entropy_fix, normal_axis=1, face_len=h, gamma=gamma,
                rmin_L=ry_mL, rmax_L=ry_pL, rmin_R=ry_mR, rmax_R=ry_pR,
            )
        else:
            f_sx, f_sy = f_raw_x, f_raw_y
            z = jnp.zeros(u_s.shape[:2], dtype=jnp.bool_)
            cr_x = cr_y = ce_x = ce_y = z

        dx_d = f_raw_x - f_sx
        dy_d = f_raw_y - f_sy
        clip_rho = 0.5 * (jnp.mean(cr_x.astype(u_s.dtype)) + jnp.mean(cr_y.astype(u_s.dtype)))
        clip_e = 0.5 * (jnp.mean(ce_x.astype(u_s.dtype)) + jnp.mean(ce_y.astype(u_s.dtype)))
        clip_any = 0.5 * (
            jnp.mean((cr_x | ce_x).astype(u_s.dtype)) + jnp.mean((cr_y | ce_y).astype(u_s.dtype))
        )
        mse_clip = 0.5 * (jnp.mean(dx_d * dx_d) + jnp.mean(dy_d * dy_d))

        if form == "flux":
            F_tot_x = h * F_llf_x - f_sx
            F_tot_y = h * F_llf_y - f_sy
            div_F = (F_tot_x - jnp.roll(F_tot_x, 1, axis=0)) + (F_tot_y - jnp.roll(F_tot_y, 1, axis=1))
            u_next = u_s - (dt / (h * h)) * div_F
        else:
            inv_2dx = 0.5 / d_x[..., None]
            inv_2dy = 0.5 / d_y[..., None]
            ub_xL = ub_x + f_sx * inv_2dx
            ub_xR = ub_x - f_sx * inv_2dx
            ub_yL = ub_y + f_sy * inv_2dy
            ub_yR = ub_y - f_sy * inv_2dy
            c = dt / h
            wxp = c * lam_x
            wxm = jnp.roll(wxp, 1, axis=0)
            wyp = c * lam_y
            wym = jnp.roll(wyp, 1, axis=1)
            w_sum = wxp + wxm + wyp + wym
            u_next = (
                (1.0 - w_sum)[..., None] * u_s
                + wxp[..., None] * ub_xL
                + wxm[..., None] * jnp.roll(ub_xR, 1, axis=0)
                + wyp[..., None] * ub_yL
                + wym[..., None] * jnp.roll(ub_yR, 1, axis=1)
            )
        return u_next, clip_any, clip_rho, clip_e, mse_clip

    u_next, ca, cr, ce, mc = jax.vmap(_single)(u, gx, gy)
    return u_next, jnp.mean(ca), jnp.mean(cr), jnp.mean(ce), jnp.mean(mc)


def neural_flux_step_rk2(
    arch: str,
    params: Dict[str, Any],
    u: jax.Array,
    h: float,
    dt: jax.Array | float,
    param_mode: ParamMode = "diag",
    use_mcl: bool = True,
    use_entropy_fix: bool = False,
    form: Literal["convex", "flux"] = "convex",
    cell_centered: bool = True,
    max_mode: int | None = None,
    gamma: float = GAMMA,
    mcl_bounds: Literal["neighborhood", "pairwise"] = "neighborhood",
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    dt_a = jnp.asarray(dt, dtype=u.dtype)
    u1, c1, r1, e1, m1 = _neural_euler_stage(
        arch, params, u, h, dt_a, param_mode, use_mcl, use_entropy_fix, form, cell_centered, max_mode, gamma, 1.05, mcl_bounds
    )
    u2, c2, r2, e2, m2 = _neural_euler_stage(
        arch, params, u1, h, dt_a, param_mode, use_mcl, use_entropy_fix, form, cell_centered, max_mode, gamma, 1.05, mcl_bounds
    )
    return 0.5 * (u + u2), 0.5 * (c1 + c2), 0.5 * (r1 + r2), 0.5 * (e1 + e2), 0.5 * (m1 + m2)


def rollout_snapshots(
    arch: str,
    params: Dict[str, Any],
    u0: jax.Array,
    dt_snap: float,
    n_snaps: int,
    n_substeps: int,
    param_mode: ParamMode = "diag",
    use_mcl: bool = True,
    use_checkpoint: bool = True,
    form: Literal["convex", "flux"] = "convex",
    cell_centered: bool = True,
    max_mode: int | None = None,
    gamma: float = GAMMA,
    mcl_bounds: Literal["neighborhood", "pairwise"] = "neighborhood",
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    h = 1.0 / u0.shape[1]
    dt_sub = jnp.asarray(dt_snap / n_substeps, dtype=u0.dtype)

    def _step(u, _):
        un, cf, cr, ce, mc = neural_flux_step_rk2(
            arch, params, u, h, dt_sub, param_mode, use_mcl, False, form, cell_centered, max_mode, gamma, mcl_bounds
        )
        return un, (cf, cr, ce, mc)

    if use_checkpoint:
        _step = jax.checkpoint(_step)

    def _interval(u, _):
        ue, (cs, rs, es, ms) = jax.lax.scan(_step, u, None, length=n_substeps)
        return ue, (ue, jnp.mean(cs), jnp.mean(rs), jnp.mean(es), jnp.mean(ms))

    _, (preds, cs, rs, es, ms) = jax.lax.scan(_interval, u0, None, length=n_snaps)
    return jnp.swapaxes(preds, 0, 1), jnp.mean(cs), jnp.mean(rs), jnp.mean(es), jnp.mean(ms)


def make_jit_eval_rollout(
    arch: str,
    res: int,
    T: float,
    n_snaps: int,
    cfl_1d: float = 0.20,
    param_mode: ParamMode = "diag",
    use_mcl: bool = True,
    form: Literal["convex", "flux"] = "convex",
    cell_centered: bool = True,
    max_mode: int | None = None,
    gamma: float = GAMMA,
    mcl_bounds: Literal["neighborhood", "pairwise"] = "neighborhood",
):
    h = 1.0 / res
    dt_snap = T / n_snaps

    @jax.jit
    def _run(params, u0):
        dtype = u0.dtype
        eps_t = jnp.asarray(1e-12 if dtype == jnp.float64 else 1e-7, dtype=dtype)

        def _interval(u_start, _):
            def cond(c): return c[1] < dt_snap - eps_t
            def body(c):
                u, t, ca, ra, ea, ma, ns = c
                dt_cfl = jax.lax.stop_gradient(compute_cfl_dt(u[0], h, cfl_1d=cfl_1d, gamma=gamma))
                dt = jnp.minimum(dt_cfl, dt_snap - t)
                un, cf, cr, ce, mc = neural_flux_step_rk2(
                    arch, params, u, h, dt, param_mode, use_mcl, False, form, cell_centered, max_mode, gamma, mcl_bounds
                )
                return un, t + dt, ca + cf, ra + cr, ea + ce, ma + mc, ns + 1
            init = (
                u_start, jnp.asarray(0.0, dtype=dtype),
                jnp.asarray(0.0, dtype=dtype), jnp.asarray(0.0, dtype=dtype),
                jnp.asarray(0.0, dtype=dtype), jnp.asarray(0.0, dtype=dtype),
                jnp.asarray(0, dtype=jnp.int32),
            )
            ue, _, ca, ra, ea, ma, ns = jax.lax.while_loop(cond, body, init)
            nsf = jnp.maximum(ns.astype(dtype), 1.0)
            return ue, (ue[0], ca / nsf, ra / nsf, ea / nsf, ma / nsf, ns)

        _, (snaps, cs, rs, es, ms, nss) = jax.lax.scan(_interval, u0[None], None, length=n_snaps)
        return jnp.concatenate([u0[None], snaps], axis=0), jnp.mean(cs), jnp.mean(rs), jnp.mean(es), jnp.mean(ms), jnp.sum(nss)

    return _run
