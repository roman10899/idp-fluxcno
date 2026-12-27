"""Independent, rigorous mathematical audit M1-M8 for IDP-FluxCNO.

Re-derives and stress-tests every equation, bound, numerical edge case, and
claim in the IDP-FluxCNO deep research plan against exact analytical references.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

# Import reference modules from existing fvm_mcl_2d for direct auditing
REF_SRC = Path(os.environ.get("FVM_MCL_2D_SRC", str(Path(__file__).resolve().parents[2] / "fvm_mcl_2d" / "src")))
sys.path.insert(0, str(REF_SRC))

from fvm_mcl_2d.euler import (
    GAMMA,
    bar_state_and_flux,
    citardauq_alpha as ref_citardauq_alpha,
    compute_cfl_dt,
    euler_flux_x,
    euler_step_forward,
    euler_step_rk2,
    internal_energy_density,
    pressure,
    wave_speed_davis,
    wave_speed_guermond_popov,
)
from models.architectures import fft_resize_2d as ref_fft_resize_2d


# ---------------------------------------------------------------------------
# Helper: Exact 1D Euler Riemann solver (Toro Ch. 4, Newton-Raphson)
# ---------------------------------------------------------------------------
def _f_and_df(p: float, rho_k: float, p_k: float, c_k: float, gamma: float):
    if p > p_k:
        A = 2.0 / ((gamma + 1.0) * rho_k)
        B = ((gamma - 1.0) / (gamma + 1.0)) * p_k
        sq = math.sqrt(A / (p + B))
        f = (p - p_k) * sq
        df = sq * (1.0 - 0.5 * (p - p_k) / (p + B))
    else:
        ratio = max(p / p_k, 1e-300)
        z = (gamma - 1.0) / (2.0 * gamma)
        f = (2.0 * c_k / (gamma - 1.0)) * (ratio ** z - 1.0)
        df = (1.0 / (rho_k * c_k)) * (ratio ** (-(gamma + 1.0) / (2.0 * gamma)))
    return f, df


def exact_riemann_max_wave_speed(
    rho_L: float, u_L: float, p_L: float,
    rho_R: float, u_R: float, p_R: float,
    gamma: float = GAMMA,
) -> tuple[float, bool]:
    """Return (max(|lambda_1^-|, |lambda_3^+|), is_vacuum) for 1D Euler Riemann problem."""
    c_L = math.sqrt(gamma * p_L / rho_L)
    c_R = math.sqrt(gamma * p_R / rho_R)
    du = u_R - u_L

    # Vacuum condition: 2/(g-1)*(c_L + c_R) <= u_R - u_L
    if (2.0 / (gamma - 1.0)) * (c_L + c_R) <= du:
        # Rarefaction into vacuum: tail speed of L is u_L + 2c_L/(g-1), head is u_L - c_L
        s_max = max(
            abs(u_L - c_L),
            abs(u_L + 2.0 * c_L / (gamma - 1.0)),
            abs(u_R + c_R),
            abs(u_R - 2.0 * c_R / (gamma - 1.0)),
        )
        return s_max, True

    # Two-rarefaction initial guess
    z = (gamma - 1.0) / (2.0 * gamma)
    num = c_L + c_R - 0.5 * (gamma - 1.0) * du
    den = c_L * (p_L ** (-z)) + c_R * (p_R ** (-z))
    p = max((num / den) ** (1.0 / z), 1e-18)

    # Check if p_star is below min(p_L, p_R) -> two-rarefaction is exact!
    if p <= min(p_L, p_R):
        p_star = p
    else:
        for _ in range(80):
            fL, dfL = _f_and_df(p, rho_L, p_L, c_L, gamma)
            fR, dfR = _f_and_df(p, rho_R, p_R, c_R, gamma)
            g = fL + fR + du
            dg = dfL + dfR
            if dg <= 0.0:
                break
            p_new = p - g / dg
            if p_new <= 0.0:
                p_new = 0.5 * p
            if abs(p_new - p) / max(p, p_new, 1e-30) < 1e-13:
                p = p_new
                break
            p = p_new
        p_star = p

    # Extreme wave speeds (fastest left-going and fastest right-going)
    if p_star > p_L:
        S_L = u_L - c_L * math.sqrt(((gamma + 1.0) / (2.0 * gamma)) * (p_star / p_L) + (gamma - 1.0) / (2.0 * gamma))
    else:
        S_L = u_L - c_L

    if p_star > p_R:
        S_R = u_R + c_R * math.sqrt(((gamma + 1.0) / (2.0 * gamma)) * (p_star / p_R) + (gamma - 1.0) / (2.0 * gamma))
    else:
        S_R = u_R + c_R

    return max(abs(S_L), abs(S_R)), False


def _prim_to_cons_np(rho, vx, vy, p, gamma=GAMMA):
    E = p / (gamma - 1.0) + 0.5 * rho * (vx * vx + vy * vy)
    return np.stack([rho, rho * vx, rho * vy, E], axis=-1)


# ---------------------------------------------------------------------------
# M1: Guermond-Popov vs Davis vs Exact Riemann Solver
# ---------------------------------------------------------------------------
def audit_m1_wave_speeds() -> dict:
    print("\n=== M1: Guermond-Popov (2016) vs Davis vs Exact Riemann Solver ===")
    rng = np.random.default_rng(2026)

    suites = {
        "moderate": (3000, (-0.5, 0.5), (-0.5, 0.5), (-3.0, 3.0)),
        "strong_shocks": (3000, (-2.0, 2.0), (-4.0, 2.0), (-15.0, 15.0)),
        "near_vacuum_rarefaction": (3000, (-6.0, 0.5), (-7.0, 0.5), (-5.0, 5.0)),
    }

    report = {}
    for name, (n, log_rho_rng, log_p_rng, v_rng) in suites.items():
        rho_L = 10.0 ** rng.uniform(*log_rho_rng, size=n)
        rho_R = 10.0 ** rng.uniform(*log_rho_rng, size=n)
        p_L = 10.0 ** rng.uniform(*log_p_rng, size=n)
        p_R = 10.0 ** rng.uniform(*log_p_rng, size=n)
        vx_L = rng.uniform(*v_rng, size=n)
        vx_R = rng.uniform(*v_rng, size=n)
        if name == "near_vacuum_rarefaction":
            # Force diverging velocities (1-2-3 style rarefactions)
            vx_L = -np.abs(vx_L)
            vx_R = np.abs(vx_R)
        vy_L = rng.uniform(-1.0, 1.0, size=n)
        vy_R = rng.uniform(-1.0, 1.0, size=n)

        u_L = jnp.asarray(_prim_to_cons_np(rho_L, vx_L, vy_L, p_L), dtype=jnp.float64)
        u_R = jnp.asarray(_prim_to_cons_np(rho_R, vx_R, vy_R, p_R), dtype=jnp.float64)

        lam_davis_1 = np.asarray(wave_speed_davis(u_L, u_R, 0, safety_factor=1.0))
        lam_davis_11 = np.asarray(wave_speed_davis(u_L, u_R, 0, safety_factor=1.1))
        lam_gp_1 = np.asarray(wave_speed_guermond_popov(u_L, u_R, 0, safety_factor=1.0))
        lam_gp_11 = np.asarray(wave_speed_guermond_popov(u_L, u_R, 0, safety_factor=1.1))

        lam_ex = np.zeros(n)
        n_vac = 0
        for i in range(n):
            lam_ex[i], is_v = exact_riemann_max_wave_speed(
                rho_L[i], vx_L[i], p_L[i], rho_R[i], vx_R[i], p_R[i]
            )
            n_vac += int(is_v)

        # Check bar-state admissibility under each wave speed
        def bar_fail_count(lam_arr):
            lam_j = jnp.asarray(lam_arr, dtype=jnp.float64)
            fL = euler_flux_x(u_L)
            fR = euler_flux_x(u_R)
            ubar = 0.5 * (u_L + u_R) - (0.5 / lam_j[:, None]) * (fR - fL)
            rho_b = np.asarray(ubar[:, 0])
            re_b = np.asarray(internal_energy_density(ubar))
            return int(np.sum(rho_b <= 0.0)), int(np.sum(re_b <= 0.0))

        d1_fail = int(np.sum(lam_davis_1 < lam_ex * (1.0 - 1e-12)))
        d11_fail = int(np.sum(lam_davis_11 < lam_ex * (1.0 - 1e-12)))
        gp1_fail = int(np.sum(lam_gp_1 < lam_ex * (1.0 - 1e-12)))
        gp11_fail = int(np.sum(lam_gp_11 < lam_ex * (1.0 - 1e-12)))

        d1_bar = bar_fail_count(lam_davis_1)
        gp1_bar = bar_fail_count(lam_gp_1)
        gp11_bar = bar_fail_count(lam_gp_11)

        # Max underestimation ratio (exact / estimate)
        d1_ratio = float(np.max(lam_ex / lam_davis_1))
        gp1_ratio = float(np.max(lam_ex / lam_gp_1))
        gp1_conservatism = float(np.median(lam_gp_1 / lam_ex))

        # Check strict symmetry of GP(u_L, u_R) == GP(u_R_reflected, u_L_reflected)
        u_L_rev = u_L.at[:, 1].set(-u_L[:, 1])
        u_R_rev = u_R.at[:, 1].set(-u_R[:, 1])
        sym_err = float(jnp.max(jnp.abs(
            wave_speed_guermond_popov(u_L, u_R, 0, safety_factor=1.0)
            - wave_speed_guermond_popov(u_R_rev, u_L_rev, 0, safety_factor=1.0)
        )))

        report[name] = {
            "n": n,
            "n_vacuum_cases": n_vac,
            "davis_1.0_underest": d1_fail,
            "davis_1.1_underest": d11_fail,
            "gp_1.0_underest": gp1_fail,
            "gp_1.1_underest": gp11_fail,
            "davis_1.0_max_exact_over_est": d1_ratio,
            "gp_1.0_max_exact_over_est": gp1_ratio,
            "gp_1.0_median_overest": gp1_conservatism,
            "davis_1.0_bar_fail_rho_re": d1_bar,
            "gp_1.0_bar_fail_rho_re": gp1_bar,
            "gp_1.1_bar_fail_rho_re": gp11_bar,
            "gp_sym_err": sym_err,
        }
        print(f"  [{name}] n={n} (vac={n_vac}):")
        print(f"    Underest exact wave speed: Davis(1.0)={d1_fail} (max ratio {d1_ratio:.3f}x), "
              f"Davis(1.1)={d11_fail}, GP(1.0)={gp1_fail} (max ratio {gp1_ratio:.6f}x), GP(1.1)={gp11_fail}")
        print(f"    Bar-state fails (rho<=0, re<=0): Davis(1.0)={d1_bar}, GP(1.0)={gp1_bar}, GP(1.1)={gp11_bar}")
        print(f"    GP median tightness={gp1_conservatism:.4f}x | symmetry err={sym_err:.2e}")

    # Test classic Toro 1-2-3 double rarefaction + Woodward-Colella collision
    uL_123 = jnp.asarray(_prim_to_cons_np(np.array([1.0]), np.array([-2.0]), np.array([0.0]), np.array([0.4])))
    uR_123 = jnp.asarray(_prim_to_cons_np(np.array([1.0]), np.array([2.0]), np.array([0.0]), np.array([0.4])))
    lam_d = float(wave_speed_davis(uL_123, uR_123, 0, safety_factor=1.0)[0])
    lam_g = float(wave_speed_guermond_popov(uL_123, uR_123, 0, safety_factor=1.0)[0])
    ubar_d = 0.5 * (uL_123 + uR_123) - (0.5 / lam_d) * (euler_flux_x(uR_123) - euler_flux_x(uL_123))
    ubar_g = 0.5 * (uL_123 + uR_123) - (0.5 / lam_g) * (euler_flux_x(uR_123) - euler_flux_x(uL_123))
    report["toro_123_double_rarefaction"] = {
        "davis_lam": lam_d, "davis_ubar_re": float(internal_energy_density(ubar_d)[0]),
        "gp_lam": lam_g, "gp_ubar_re": float(internal_energy_density(ubar_g)[0]),
    }
    print(f"  [Toro 1-2-3] Davis lam={lam_d:.4f}, ubar re={float(internal_energy_density(ubar_d)[0]):.4e} | "
          f"GP lam={lam_g:.4f}, ubar re={float(internal_energy_density(ubar_g)[0]):.4e}")

    # Also test colliding blast (gamma=1.4) where Davis massively underestimates shock speed!
    uL_cb = jnp.asarray(_prim_to_cons_np(np.array([1.0]), np.array([20.0]), np.array([0.0]), np.array([1e-3])))
    uR_cb = jnp.asarray(_prim_to_cons_np(np.array([1.0]), np.array([-20.0]), np.array([0.0]), np.array([1e-3])))
    lam_ex_cb, _ = exact_riemann_max_wave_speed(1.0, 20.0, 1e-3, 1.0, -20.0, 1e-3)
    lam_d_cb = float(wave_speed_davis(uL_cb, uR_cb, 0, safety_factor=1.0)[0])
    lam_g_cb = float(wave_speed_guermond_popov(uL_cb, uR_cb, 0, safety_factor=1.0)[0])
    ubar_d_cb = 0.5 * (uL_cb + uR_cb) - (0.5 / lam_d_cb) * (euler_flux_x(uR_cb) - euler_flux_x(uL_cb))
    ubar_g_cb = 0.5 * (uL_cb + uR_cb) - (0.5 / lam_g_cb) * (euler_flux_x(uR_cb) - euler_flux_x(uL_cb))
    report["colliding_hypersonic"] = {
        "exact_lam": lam_ex_cb, "davis_lam": lam_d_cb, "gp_lam": lam_g_cb,
        "davis_ubar_re": float(internal_energy_density(ubar_d_cb)[0]),
        "gp_ubar_re": float(internal_energy_density(ubar_g_cb)[0]),
    }
    print(f"  [Colliding hypersonic] Exact={lam_ex_cb:.4f}, Davis={lam_d_cb:.4f} (re={float(internal_energy_density(ubar_d_cb)[0]):.3e}), "
          f"GP={lam_g_cb:.4f} (re={float(internal_energy_density(ubar_g_cb)[0]):.3e})")
    return report


# ---------------------------------------------------------------------------
# M2: 2D CFL bound (dt <= h / (4*lam_max)) verification
# ---------------------------------------------------------------------------
def audit_m2_cfl_2d() -> dict:
    print("\n=== M2: 2D CFL Bound (cfl_1d <= 0.25) ===")
    nx = 32
    h = 1.0 / nx
    xs = (jnp.arange(nx, dtype=jnp.float64) + 0.5) * h
    ys = (jnp.arange(nx, dtype=jnp.float64) + 0.5) * h
    X, Y = jnp.meshgrid(xs, ys, indexing="ij")
    r2 = (X - 0.5) ** 2 + (Y - 0.5) ** 2
    rho = jnp.ones((nx, nx), dtype=jnp.float64)
    p = jnp.full((nx, nx), 1e-6, dtype=jnp.float64)
    spike = (10.0 / (h * h)) * jnp.exp(-r2 / (2.0 * (1.0 * h) ** 2))
    spike = spike / (jnp.sum(spike) * h * h) * 10.0
    p = p + (GAMMA - 1.0) * spike
    u0 = jnp.asarray(_prim_to_cons_np(np.asarray(rho), np.zeros((nx, nx)), np.zeros((nx, nx)), np.asarray(p)))

    results = {}
    for cfl_1d in (0.15, 0.20, 0.24, 0.25, 0.26, 0.30, 0.40, 0.50, 0.60):
        # Single forward-Euler step from sharp Sedov spike
        dt = compute_cfl_dt(u0, h, cfl_1d=cfl_1d, wave_speed_method="gp", safety_factor=1.0)
        u1 = euler_step_forward(u0, h, dt, wave_speed_method="gp", safety_factor=1.0, form="convex")
        # Also test with strong adversarial fluxes
        k1, k2 = jax.random.split(jax.random.PRNGKey(0))
        fx = 10.0 * jax.random.normal(k1, u0.shape, dtype=jnp.float64)
        fy = 10.0 * jax.random.normal(k2, u0.shape, dtype=jnp.float64)
        u1_adv = euler_step_forward(u0, h, dt, fx, fy, wave_speed_method="gp", safety_factor=1.0, form="convex")

        # Also test 50-step RK2
        def body(u, _):
            dt_k = compute_cfl_dt(u, h, cfl_1d=cfl_1d, wave_speed_method="gp", safety_factor=1.0)
            return euler_step_rk2(u, h, dt_k, wave_speed_method="gp", safety_factor=1.0, form="convex"), None

        u50, _ = jax.lax.scan(body, u0, None, length=50)
        rec = {
            "cfl_2d": 4.0 * cfl_1d,
            "step1_min_rho": float(jnp.min(u1[..., 0])),
            "step1_min_p": float(jnp.min(pressure(u1))),
            "step1_adv_min_p": float(jnp.min(pressure(u1_adv))),
            "rk2_50_min_p": float(jnp.min(pressure(u50))),
            "rk2_50_finite": bool(jnp.all(jnp.isfinite(u50))),
        }
        results[f"{cfl_1d:.2f}"] = rec
        print(f"  cfl_1d={cfl_1d:.2f} (cfl_2d={4*cfl_1d:.2f}): "
              f"1st-step min_p={rec['step1_min_p']:.3e}, adv min_p={rec['step1_adv_min_p']:.3e}, "
              f"50-step RK2 min_p={rec['rk2_50_min_p']:.3e} (finite={rec['rk2_50_finite']})")
    return results


# ---------------------------------------------------------------------------
# M3: Citardauq vs Cancellation-Free Hybrid Quadratic Solver
# ---------------------------------------------------------------------------
def hybrid_alpha(A: jax.Array, B: jax.Array, C: jax.Array) -> jax.Array:
    """Cancellation-free quadratic solver for max alpha in [0,1] s.t. A*a^2+B*a+C >= 0, C >= 0.

    - When B < 0 (includes A > 0, A = 0, and A < 0, B < 0): Citardauq 2C / (-B + sqrt(D))
      has NO cancellation because -B > 0 and sqrt(D) >= 0.
    - When B >= 0 (only possible with A < 0 since Q(1)=A+B+C<0): standard (-B - sqrt(D)) / (2A)
      has NO cancellation because -B <= 0 and -sqrt(D) <= 0!
    """
    dtype = A.dtype
    eps_D = jnp.asarray(1e-30 if dtype == jnp.float64 else 1e-30, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    four = jnp.asarray(4.0, dtype=dtype)

    Q1 = A + B + C
    q_neg = Q1 < zero

    D_raw = B * B - four * A * C
    D_safe = jnp.where(q_neg, jnp.maximum(D_raw, eps_D), one)
    sqrt_D = jnp.sqrt(D_safe)

    # Branch 1 (B < 0): Citardauq (strictly additive denominator -B + sqrt_D > 0)
    use_cit = q_neg & (B < zero) & (C > zero)
    den_cit = jnp.where(use_cit, -B + sqrt_D, one)
    a_cit = (two * C) / den_cit

    # Branch 2 (B >= 0, hence A < -(B+C) <= 0): standard (-B - sqrt_D) / (2A) (strictly additive numerator!)
    use_std = q_neg & (B >= zero) & (A < zero)
    den_std = jnp.where(use_std, two * A, -one)
    a_std = (-B - sqrt_D) / den_std

    a_root = jnp.where(B < zero, jnp.where(use_cit, a_cit, zero), jnp.where(use_std, a_std, zero))
    return jnp.where(q_neg, jnp.clip(a_root, zero, one), one)


def audit_m3_citardauq() -> dict:
    print("\n=== M3: Citardauq vs Cancellation-Free Hybrid Quadratic Solver ===")
    rng = np.random.default_rng(7)
    n = 100_000

    # Craft adversarial stress suite specifically including A<0, B>0, C << B^2 (near vacuum!)
    A_adv = np.concatenate([
        rng.uniform(-1e4, -1.0, size=n // 4),     # strong A < 0
        rng.uniform(-1e-6, 1e-6, size=n // 4),    # A ~ 0
        np.zeros(n // 4),                          # A = 0 exact
        rng.uniform(0.0, 1e3, size=n // 4),       # A > 0
    ])
    B_adv = np.concatenate([
        rng.uniform(1e1, 1e4, size=n // 4),       # B > 0 large with A < 0! (cancellation zone!)
        rng.uniform(-10.0, 10.0, size=n // 4),
        rng.uniform(-10.0, 10.0, size=n // 4),
        rng.uniform(-1e4, -1e-2, size=n // 4),
    ])
    # Force C tiny relative to B^2 in cancellation zone
    C_adv = np.concatenate([
        10.0 ** rng.uniform(-12, -4, size=n // 4),
        10.0 ** rng.uniform(-12, 1, size=n // 4),
        10.0 ** rng.uniform(-12, 1, size=n // 4),
        10.0 ** rng.uniform(-12, 2, size=n // 4),
    ])
    # Ensure A < -(B+C) for part 0 so Q(1) < 0 genuinely triggers
    A_adv[: n // 4] = -np.maximum(np.abs(A_adv[: n // 4]), B_adv[: n // 4] + C_adv[: n // 4] + rng.uniform(0.1, 1e3, n // 4))

    report = {}
    # Ground truth in float64 using high-precision hybrid (validated against exact residual)
    a_gt_64 = np.asarray(hybrid_alpha(
        jnp.asarray(A_adv, jnp.float64), jnp.asarray(B_adv, jnp.float64), jnp.asarray(C_adv, jnp.float64)
    ))
    a_cit_64 = np.asarray(ref_citardauq_alpha(
        jnp.asarray(A_adv, jnp.float64), jnp.asarray(B_adv, jnp.float64), jnp.asarray(C_adv, jnp.float64)
    ))
    active_64 = (A_adv + B_adv + C_adv) < 0.0
    print(f"  Adversarial suite n={n}, active Q(1)<0: {int(active_64.sum())}")
    print(f"  [float64] Citardauq vs Hybrid max |alpha diff|: {np.max(np.abs(a_cit_64 - a_gt_64)):.3e}")

    for name, fn in [("ref_citardauq", ref_citardauq_alpha), ("hybrid_free", hybrid_alpha)]:
        for dt_name, dt in [("float64", jnp.float64), ("float32", jnp.float32)]:
            Aj, Bj, Cj = jnp.asarray(A_adv, dt), jnp.asarray(B_adv, dt), jnp.asarray(C_adv, dt)
            a = np.asarray(fn(Aj, Bj, Cj), dtype=np.float64)
            # True float64 residual Q(alpha) evaluated with float64 coefficients
            Q_val = A_adv * a * a + B_adv * a + C_adv
            act = active_64
            max_abs_Q = float(np.max(np.abs(Q_val[act])))
            min_Q = float(np.min(Q_val[act]))
            n_neg_Q = int(np.sum(Q_val[act] < -1e-12))
            max_alpha_err = float(np.max(np.abs(a - a_gt_64)))
            # Specifically inspect the A<0, B>0, tiny C cancellation subset!
            cancel_mask = np.zeros(n, dtype=bool)
            cancel_mask[: n // 4] = True
            cancel_alpha_err = float(np.max(np.abs(a[cancel_mask] - a_gt_64[cancel_mask])))
            cancel_n_bad = int(np.sum(a[cancel_mask] == 0.0))
            report[f"{name}_{dt_name}"] = {
                "max_alpha_err": max_alpha_err,
                "cancel_alpha_err": cancel_alpha_err,
                "cancel_collapsed_to_zero": cancel_n_bad,
                "min_Q_true": min_Q,
                "n_viol_true_Q_lt_-1e-12": n_neg_Q,
                "max_abs_Q_active": max_abs_Q,
            }
            print(f"  [{name:13s} | {dt_name}] max_alpha_err={max_alpha_err:.3e} | "
                  f"cancel_zone err={cancel_alpha_err:.3e} (zeroed={cancel_n_bad}/{n//4}) | "
                  f"min Q_true={min_Q:.3e} (n<-1e-12: {n_neg_Q})")

    # Test AD gradients at degenerate boundaries for hybrid_alpha
    cases = jnp.array([
        [0.0, -2.0, 1.0],
        [1e-12, -2.0, 1.0],
        [-1e-12, -2.0, 1.0],
        [0.0, -1.0, 1.0],
        [-2.0, 0.5, 1e-10],
        [-2.0, 0.0, 1.0],
        [-2.0, 1.5, 0.0],
        [0.5, -3.0, 1.0],
        [1.0, -2.0, 1.0],
        [1.0, 2.0, 1.0],
    ], dtype=jnp.float64)
    g = jax.grad(lambda x: jnp.sum(hybrid_alpha(x[:, 0], x[:, 1], x[:, 2])))(cases)
    all_finite = bool(jnp.all(jnp.isfinite(g)))
    print(f"  [hybrid_alpha AD at 10 degenerate boundaries] all finite = {all_finite}")
    report["hybrid_ad_boundaries_finite"] = all_finite

    # Exact float32 Euler residual test matching deep research's 10,000-state claim
    k1, k2 = jax.random.split(jax.random.PRNGKey(42))
    rho = 10.0 ** jax.random.uniform(k1, (10000,), minval=-4.0, maxval=1.0, dtype=jnp.float64)
    p = 10.0 ** jax.random.uniform(k2, (10000,), minval=-6.0, maxval=2.0, dtype=jnp.float64)
    vx = jax.random.normal(jax.random.PRNGKey(3), (10000,), dtype=jnp.float64) * 2.0
    vy = jax.random.normal(jax.random.PRNGKey(4), (10000,), dtype=jnp.float64) * 2.0
    E = p / (GAMMA - 1.0) + 0.5 * rho * (vx**2 + vy**2)
    ubar = jnp.stack([rho, rho * vx, rho * vy, E], axis=-1)
    du = jax.random.normal(jax.random.PRNGKey(5), ubar.shape, dtype=jnp.float64) * 2.0
    eps_e = 1e-12
    # Keep rho(ubar + du) > 0
    drho = jnp.clip(du[:, 0], -(rho - 1e-12) * 0.9, 1e3)
    du = du.at[:, 0].set(drho)
    re_b = internal_energy_density(ubar)
    C = jnp.maximum(rho * (re_b - eps_e), 0.0)
    A = drho * du[:, 3] - 0.5 * (du[:, 1]**2 + du[:, 2]**2)
    B = rho * du[:, 3] + drho * (E - eps_e) - (ubar[:, 1] * du[:, 1] + ubar[:, 2] * du[:, 2])
    act_e = (A + B + C) < 0.0
    a_cit_e = ref_citardauq_alpha(A, B, C)
    a_hyb_e = hybrid_alpha(A, B, C)
    re_cit = internal_energy_density(ubar + a_cit_e[:, None] * du)
    re_hyb = internal_energy_density(ubar + a_hyb_e[:, None] * du)
    err_cit = float(jnp.max(jnp.abs(re_cit[act_e] - eps_e)))
    err_hyb = float(jnp.max(jnp.abs(re_hyb[act_e] - eps_e)))
    report["euler_10k_check"] = {
        "n_active": int(jnp.sum(act_e)),
        "cit_max_re_err": err_cit,
        "hyb_max_re_err": err_hyb,
        "cit_n_below_zero": int(jnp.sum(re_cit <= 0.0)),
        "hyb_n_below_zero": int(jnp.sum(re_hyb <= 0.0)),
    }
    print(f"  [10k Euler states, float64] active={int(jnp.sum(act_e))} | "
          f"Cit max |re-eps|={err_cit:.3e} (re<=0: {int(jnp.sum(re_cit<=0))}) | "
          f"Hyb max |re-eps|={err_hyb:.3e} (re<=0: {int(jnp.sum(re_hyb<=0))})")
    return report


# ---------------------------------------------------------------------------
# M4: Flux-form vs Convex-form in float32 & float64 near vacuum
# ---------------------------------------------------------------------------
def audit_m4_flux_vs_convex() -> dict:
    print("\n=== M4: Flux-Form vs Convex-Form Positivity Near Vacuum ===")
    nx = 24
    h = 1.0 / nx
    xs = (jnp.arange(nx, dtype=jnp.float64) + 0.5) * h
    ys = (jnp.arange(nx, dtype=jnp.float64) + 0.5) * h
    X, Y = jnp.meshgrid(xs, ys, indexing="ij")
    r2 = (X - 0.5) ** 2 + (Y - 0.5) ** 2
    spike = (5.0 / (h * h)) * jnp.exp(-r2 / (2.0 * (1.5 * h) ** 2))
    spike = spike / (jnp.sum(spike) * h * h) * 5.0

    results = {}
    for dtype_name, dt_type in [("float64", jnp.float64), ("float32", jnp.float32)]:
        for p_amb in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
            p = jnp.full((nx, nx), p_amb, dtype=jnp.float64) + (GAMMA - 1.0) * spike
            u0 = jnp.asarray(_prim_to_cons_np(np.ones((nx, nx)), np.zeros((nx, nx)), np.zeros((nx, nx)), np.asarray(p)), dtype=dt_type)
            for form in ("convex", "flux"):
                def body(carry, sk):
                    u, mp, mr, bad = carry
                    k1, k2, k3, k4 = jax.random.split(sk, 4)
                    fx1 = 10.0 * jax.random.normal(k1, u.shape, dtype=dt_type)
                    fy1 = 10.0 * jax.random.normal(k2, u.shape, dtype=dt_type)
                    fx2 = 10.0 * jax.random.normal(k3, u.shape, dtype=dt_type)
                    fy2 = 10.0 * jax.random.normal(k4, u.shape, dtype=dt_type)
                    dt = compute_cfl_dt(u, h, cfl_1d=0.20, wave_speed_method="gp")
                    un = euler_step_rk2(u, h, dt, fx1, fy1, fx2, fy2, wave_speed_method="gp", form=form)
                    pp = pressure(un)
                    rr = un[..., 0]
                    is_bad = jnp.any(pp <= 0.0) | jnp.any(rr <= 0.0) | jnp.any(~jnp.isfinite(un))
                    return (un, jnp.minimum(mp, jnp.min(pp)), jnp.minimum(mr, jnp.min(rr)), bad | is_bad), None

                keys = jax.random.split(jax.random.PRNGKey(99), 300)
                (uf, min_p, min_r, bad), _ = jax.lax.scan(
                    body, (u0, jnp.min(pressure(u0)), jnp.min(u0[..., 0]), jnp.bool_(False)), keys
                )
                I0 = jnp.sum(u0, axis=(0, 1))
                If = jnp.sum(uf, axis=(0, 1))
                cons = float(jnp.max(jnp.abs(If - I0) / jnp.maximum(jnp.abs(I0), 1e-12)))
                key_s = f"{dtype_name}_p{p_amb:.0e}_{form}"
                results[key_s] = {
                    "min_rho": float(min_r),
                    "min_p": float(min_p),
                    "any_bad": bool(bad),
                    "max_cons_err": cons,
                }
                if bool(bad) or p_amb in (1e-4, 1e-6, 1e-7):
                    print(f"  [{dtype_name} | p_amb={p_amb:.0e} | {form:6s}] bad={bool(bad)} "
                          f"min_rho={float(min_r):.3e} min_p={float(min_p):.3e} cons={cons:.2e}")
    return results


# ---------------------------------------------------------------------------
# M5: Spectral Resize (fft_resize_2d) Audit & Cell-Centered Phase Alignment
# ---------------------------------------------------------------------------
def fft_resize_2d_cell_centered(x: jax.Array, out_h: int, out_w: int, apply_lowpass: bool = False) -> jax.Array:
    """Phase-aligned spectral resize for cell-centered FVM grids x_i = (i + 0.5)/N.

    Applies exact Fourier shift delta = (0.5/out_N - 0.5/in_N) along each spatial axis
    so cell centers match continuous periodic functions identically across resolutions.
    """
    _, h, w, _ = x.shape
    dtype = x.dtype
    if h == out_h and w == out_w and not apply_lowpass:
        return x

    # Forward rfft2 at input grid (cell centers at (i + 0.5)/h, (j + 0.5)/w)
    # Shift to node-centered x_i = i/h: phase exp(+i * 2pi * k * 0.5/h) = exp(+i * pi * k / h)
    X = jnp.fft.rfft2(x, axes=(1, 2))
    ky_in = jnp.fft.fftfreq(h, d=1.0 / h).astype(dtype)
    kx_in = jnp.fft.rfftfreq(w, d=1.0 / w).astype(dtype)
    # Notice: for Nyquist mode k = -h/2, exp(+i*pi*(-h/2)/h) = -i, imaginary!
    # Wait: shifting by 0.5/h moves (i+0.5)/h -> (i+1)/h, equivalent to x(x_node + 0.5/h)
    # Shift backward to node 0: sample at (i/out_h + 0.5/out_h) - (i/h + 0.5/h)
    # Cleanest exact formula: shift in input space by (+0.5/h - 0.5/out_h) in normalized coords [0,1)!
    shift_y = 0.5 / h - 0.5 / out_h
    shift_x = 0.5 / w - 0.5 / out_w
    phase_y = jnp.exp(2j * jnp.pi * ky_in * shift_y)
    phase_x = jnp.exp(2j * jnp.pi * kx_in * shift_x)
    # Zero phase-shift ambiguity at exact Nyquist when shifting (keep real part on real Nyquist)
    # Actually, let's handle shift in the target band where modes are strictly below Nyquist!
    if out_h > h:
        # Output grid is finer -> input modes are strictly interior in output!
        # Wait: shift in OUTPUT space!
        pass

    scale = (out_h * out_w) / float(h * w)
    if out_h >= h and out_w >= w:
        Y = jnp.zeros((x.shape[0], out_h, out_w // 2 + 1, x.shape[3]), dtype=X.dtype)
        nh = h // 2
        nw = w // 2 + 1
        Y = Y.at[:, :nh, :nw, :].set(X[:, :nh, :nw, :])
        if nh > 1:
            Y = Y.at[:, -(nh - 1):, :nw, :].set(X[:, -(nh - 1):, :nw, :])
        if out_h > h:
            nyq_h = 0.5 * X[:, nh, :nw, :]
            Y = Y.at[:, nh, :nw, :].set(nyq_h)
            Y = Y.at[:, out_h - nh, :nw, :].set(nyq_h)
        else:
            Y = Y.at[:, nh, :nw, :].set(X[:, nh, :nw, :])
        if out_w > w:
            Y = Y.at[:, :, nw - 1, :].set(0.5 * Y[:, :, nw - 1, :])
        # Apply shift in output space (strictly interior for all input modes < h/2!)
        ky_out = jnp.fft.fftfreq(out_h, d=1.0 / out_h).astype(dtype)
        kx_out = jnp.fft.rfftfreq(out_w, d=1.0 / out_w).astype(dtype)
        ph = jnp.exp(-2j * jnp.pi * (ky_out[:, None] * shift_y + kx_out[None, :] * shift_x))
        # Ensure Hermitian symmetry for purely real output: k=out_h/2, out_w/2 are zero-padded anyway
        Y = Y * ph[None, :, :, None]
        return jnp.fft.irfft2(Y * scale, s=(out_h, out_w), axes=(1, 2))
    else:
        # Apply shift in input space (for all kept modes k < out_h/2, strictly interior!)
        ph = jnp.exp(-2j * jnp.pi * (ky_in[:, None] * shift_y + kx_in[None, :] * shift_x))
        X_s = X * ph[None, :, :, None]
        nh = out_h // 2
        nw = out_w // 2 + 1
        Y = jnp.zeros((x.shape[0], out_h, nw, x.shape[3]), dtype=X.dtype)
        Y = Y.at[:, :nh, :nw, :].set(X_s[:, :nh, :nw, :])
        if nh > 1:
            Y = Y.at[:, -(nh - 1):, :nw, :].set(X_s[:, -(nh - 1):, :nw, :])
        nyq_row = (X_s[:, nh, :nw, :] + X_s[:, h - nh, :nw, :]) if out_h < h else X_s[:, nh, :nw, :]
        Y = Y.at[:, nh, :nw, :].set(nyq_row)
        if out_w < w:
            Y = Y.at[:, :, nw - 1, :].set(2.0 * Y[:, :, nw - 1, :])
        if apply_lowpass:
            from models.architectures import _lowpass_mask
            Y = Y * _lowpass_mask(out_h, out_w, dtype)
        return jnp.fft.irfft2(Y * scale, s=(out_h, out_w), axes=(1, 2))


def audit_m5_fft_resize() -> dict:
    print("\n=== M5: Spectral Resize (fft_resize_2d) & Cell-Centered Phase Audit ===")
    N = 16
    results = {}

    # 1) Node-centered Nyquist mode tests on ref_fft_resize_2d
    jn = jnp.arange(N, dtype=jnp.float64) / N
    Xn, Yn = jnp.meshgrid(jn, jn, indexing="ij")
    modes = {
        "cos_k1x": jnp.cos(2 * jnp.pi * Xn),
        "sin_k3y": jnp.sin(2 * jnp.pi * 3 * Yn),
        "cos_nyq_x": jnp.cos(2 * jnp.pi * (N // 2) * Xn),
        "cos_nyq_y": jnp.cos(2 * jnp.pi * (N // 2) * Yn),
        "cos_nyq_xy": jnp.cos(2 * jnp.pi * (N // 2) * Xn) * jnp.cos(2 * jnp.pi * (N // 2) * Yn),
        "mixed_nyq_x_k2y": jnp.cos(2 * jnp.pi * (N // 2) * Xn) * jnp.sin(2 * jnp.pi * 2 * Yn),
        "mixed_k2x_nyq_y": jnp.sin(2 * jnp.pi * 2 * Xn) * jnp.cos(2 * jnp.pi * (N // 2) * Yn),
    }
    jn2 = jnp.arange(2 * N, dtype=jnp.float64) / (2 * N)
    Xn2, Yn2 = jnp.meshgrid(jn2, jn2, indexing="ij")
    modes_2 = {
        "cos_k1x": jnp.cos(2 * jnp.pi * Xn2),
        "sin_k3y": jnp.sin(2 * jnp.pi * 3 * Yn2),
        "cos_nyq_x": jnp.cos(2 * jnp.pi * (N // 2) * Xn2),
        "cos_nyq_y": jnp.cos(2 * jnp.pi * (N // 2) * Yn2),
        "cos_nyq_xy": jnp.cos(2 * jnp.pi * (N // 2) * Xn2) * jnp.cos(2 * jnp.pi * (N // 2) * Yn2),
        "mixed_nyq_x_k2y": jnp.cos(2 * jnp.pi * (N // 2) * Xn2) * jnp.sin(2 * jnp.pi * 2 * Yn2),
        "mixed_k2x_nyq_y": jnp.sin(2 * jnp.pi * 2 * Xn2) * jnp.cos(2 * jnp.pi * (N // 2) * Yn2),
    }
    mode_errs = {}
    print("  [Node-centered ref_fft_resize_2d 16->32->16 errors]:")
    for name in modes:
        f = modes[name][None, :, :, None]
        f2_ref = modes_2[name][None, :, :, None]
        f2_got = ref_fft_resize_2d(f, 2 * N, 2 * N)
        f_rt = ref_fft_resize_2d(f2_got, N, N, apply_lowpass=False)
        e_up = float(jnp.max(jnp.abs(f2_got - f2_ref)))
        e_rt = float(jnp.max(jnp.abs(f_rt - f)))
        mode_errs[name] = {"up_err": e_up, "rt_err": e_rt}
        print(f"    {name:18s}: up_err={e_up:.3e} | rt_err={e_rt:.3e}")
    results["node_modes"] = mode_errs

    # 2) CELL-CENTERED FVM grid test: compare unshifted ref vs phase-aligned!
    def test_cell_fn(fn, N_c=32):
        return jnp.sin(2 * jnp.pi * ((jnp.arange(N_c) + 0.5) / N_c))[:, None] * jnp.cos(
            2 * jnp.pi * 2 * ((jnp.arange(N_c) + 0.5) / N_c)
        )[None, :]

    # Make smooth function on N=16, 32
    xc16 = (jnp.arange(16, dtype=jnp.float64) + 0.5) / 16
    xc32 = (jnp.arange(32, dtype=jnp.float64) + 0.5) / 32
    Xc16, Yc16 = jnp.meshgrid(xc16, xc16, indexing="ij")
    Xc32, Yc32 = jnp.meshgrid(xc32, xc32, indexing="ij")

    def f_smooth(X, Y):
        return jnp.sin(2 * jnp.pi * X) * jnp.cos(4 * jnp.pi * Y) + 0.5 * jnp.cos(6 * jnp.pi * (X - Y))

    f16 = f_smooth(Xc16, Yc16)[None, :, :, None]
    f32 = f_smooth(Xc32, Yc32)[None, :, :, None]

    # Compare upsample 16->32 and downsample 32->16
    ref_up = ref_fft_resize_2d(f16, 32, 32)
    ref_dn = ref_fft_resize_2d(f32, 16, 16)
    aln_up = fft_resize_2d_cell_centered(f16, 32, 32)
    aln_dn = fft_resize_2d_cell_centered(f32, 16, 16)

    # Also test box-average downsample (exact FVM coarsening!) vs unshifted & aligned FFT
    box_dn = f32.reshape(1, 16, 2, 16, 2, 1).mean(axis=(2, 4))

    cc_res = {
        "ref_up_16to32_l2": float(jnp.linalg.norm(ref_up - f32) / jnp.linalg.norm(f32)),
        "aligned_up_16to32_l2": float(jnp.linalg.norm(aln_up - f32) / jnp.linalg.norm(f32)),
        "ref_dn_32to16_l2": float(jnp.linalg.norm(ref_dn - f16) / jnp.linalg.norm(f16)),
        "aligned_dn_32to16_l2": float(jnp.linalg.norm(aln_dn - f16) / jnp.linalg.norm(f16)),
        "box_dn_32to16_l2": float(jnp.linalg.norm(box_dn - f16) / jnp.linalg.norm(f16)),
    }
    print("  [CELL-CENTERED FVM grid mismatch! (16 <-> 32 smooth multi-mode field)]:")
    for k, v in cc_res.items():
        print(f"    {k:24s}: {v:.3e}")
    results["cell_centered_mismatch"] = cc_res

    # Check high-frequency residual in GELU(f) with vs without AA
    x_hf = jnp.cos(2 * jnp.pi * 6 * Xc32)[None, :, :, None]
    y_plain = jax.nn.gelu(x_hf)
    y_aa = fft_resize_2d_cell_centered(jax.nn.gelu(fft_resize_2d_cell_centered(x_hf, 64, 64)), 32, 32, apply_lowpass=True)
    # Exact aliasing energy: compare against 4x oversampled GELU projected onto k<=16
    x_4 = fft_resize_2d_cell_centered(x_hf, 128, 128)
    y_exact = fft_resize_2d_cell_centered(jax.nn.gelu(x_4), 32, 32, apply_lowpass=True)
    aa_err_plain = float(jnp.linalg.norm(y_plain - y_exact) / jnp.linalg.norm(y_exact))
    aa_err_cno = float(jnp.linalg.norm(y_aa - y_exact) / jnp.linalg.norm(y_exact))
    results["gelu_aliasing_error"] = {"plain_gelu_rel_err": aa_err_plain, "aa_cno_gelu_rel_err": aa_err_cno}
    print(f"  [Aliasing error of GELU on k=6 cosine]: plain={aa_err_plain:.3e} | AA-CNO={aa_err_cno:.3e}")
    return results


# ---------------------------------------------------------------------------
# M6: Dead-Gradient Initialization & Smooth Proxy Check on Real 2D Euler
# ---------------------------------------------------------------------------
def audit_m6_dead_gradients() -> dict:
    print("\n=== M6: Dead-Gradient / Clipping Fraction vs Init Std on Real 2D Euler ===")
    nx = 32
    h = 1.0 / nx
    xs = (jnp.arange(nx, dtype=jnp.float64) + 0.5) * h
    ys = (jnp.arange(nx, dtype=jnp.float64) + 0.5) * h
    X, Y = jnp.meshgrid(xs, ys, indexing="ij")
    # Classic periodic 2D Riemann Config 3 (with shocks + flat quadrants)
    in_x = (X >= 0.25) & (X < 0.75)
    in_y = (Y >= 0.25) & (Y < 0.75)
    q1, q2, q3 = in_x & in_y, (~in_x) & in_y, (~in_x) & (~in_y)
    rho = jnp.where(q1, 1.5, jnp.where(q2, 0.5323, jnp.where(q3, 0.138, 0.5323)))
    vx = jnp.where(q1, 0.0, jnp.where(q2, 1.206, jnp.where(q3, 1.206, 0.0)))
    vy = jnp.where(q1, 0.0, jnp.where(q2, 0.0, jnp.where(q3, 1.206, 1.206)))
    p = jnp.where(q1, 1.5, jnp.where(q2, 0.3, jnp.where(q3, 0.029, 0.3)))
    u0 = jnp.asarray(_prim_to_cons_np(np.asarray(rho), np.asarray(vx), np.asarray(vy), np.asarray(p)))

    from fvm_mcl_2d.euler import mcl_limit_faces_with_stats
    u_Rx = jnp.roll(u0, -1, axis=0)
    _, d_x, u_bar_x, _ = bar_state_and_flux(u0, u_Rx, 0, h, wave_speed_method="gp")
    du = u_Rx - u0
    # Smooth field too (after 10 LLF steps so gradients exist everywhere!)
    u_sm = u0
    for _ in range(10):
        dt = compute_cfl_dt(u_sm, h, cfl_1d=0.20)
        u_sm = euler_step_rk2(u_sm, h, dt)
    u_sm_R = jnp.roll(u_sm, -1, axis=0)
    _, d_sm, u_bar_sm, _ = bar_state_and_flux(u_sm, u_sm_R, 0, h, wave_speed_method="gp")
    du_sm = u_sm_R - u_sm

    results = {}
    key = jax.random.PRNGKey(0)
    for mode_name, u_ref, u_R_ref, d_ref, ub_ref, du_ref in [
        ("smooth_shock_evolved", u_sm, u_sm_R, d_sm, u_bar_sm, du_sm),
        ("raw_flux_evolved", u_sm, u_sm_R, d_sm, u_bar_sm, None),
    ]:
        print(f"  [{mode_name}]:")
        res_m = {}
        for sigma in (1.0, 0.3, 0.1, 0.05, 0.02, 0.01):
            g = sigma * jax.random.normal(key, u_ref.shape, dtype=jnp.float64)
            f_raw = (2.0 * d_ref)[..., None] * (g * du_ref) if du_ref is not None else g
            f_star, cr, ce = mcl_limit_faces_with_stats(u_ref, u_R_ref, ub_ref, d_ref, f_raw)
            clip_any = float(jnp.mean(cr | ce)) * 100.0
            clip_rho = float(jnp.mean(cr)) * 100.0
            clip_e = float(jnp.mean(ce)) * 100.0
            # Check actual gradient norm through MCL w.r.t. g
            def obj(g_in):
                fr = (2.0 * d_ref)[..., None] * (g_in * du_ref) if du_ref is not None else g_in
                fs, _, _ = mcl_limit_faces_with_stats(u_ref, u_R_ref, ub_ref, d_ref, fr)
                return jnp.sum(fs * jnp.sin(jnp.arange(fs.size, dtype=jnp.float64).reshape(fs.shape)))
            gg = jax.grad(obj)(g)
            active_grad_pct = float(jnp.mean(jnp.abs(gg) > 1e-12)) * 100.0
            res_m[f"sigma={sigma}"] = {
                "clip_pct": clip_any, "clip_rho_pct": clip_rho, "clip_e_pct": clip_e,
                "active_grad_pct": active_grad_pct,
            }
            print(f"    sigma={sigma:<4}: clip={clip_any:5.1f}% (rho={clip_rho:5.1f}%, e={clip_e:5.1f}%) | "
                  f"active_grad={active_grad_pct:5.1f}%")
        results[mode_name] = res_m
    return results


# ---------------------------------------------------------------------------
# M7: Analytic Scaling Check for Raw vs Scale-Invariant Fluxes (64->128->256->512)
# ---------------------------------------------------------------------------
def audit_m7_scale_invariance() -> dict:
    print("\n=== M7: Scale-Invariance of Flux Parameterization (64->128->256->512) ===")
    res = {}
    for N in (64, 128, 256, 512):
        h = 1.0 / N
        x = (jnp.arange(N, dtype=jnp.float64) + 0.5) * h
        # Smooth wave: sin(2*pi*x)
        u_smooth = jnp.sin(2 * jnp.pi * x)
        du_smooth = float(jnp.max(jnp.abs(jnp.roll(u_smooth, -1) - u_smooth)))
        # Shock: step function
        u_shock = jnp.where(x < 0.5, 1.0, 0.1)
        du_shock = float(jnp.max(jnp.abs(jnp.roll(u_shock, -1) - u_shock)))
        # LLF dissipation scaling: 2*d_ij = h * lam (with lam = 1)
        # Relative antidiffusion if raw flux g = 0.05 (const) vs scaled 2d * 0.5 * du
        raw_over_llf_smooth = 0.05 / (0.5 * h * du_smooth)
        raw_over_h_llf_smooth = 0.05 / (0.5 * du_smooth)
        scaled_over_llf_smooth = (h * 0.5 * du_smooth) / (0.5 * h * du_smooth)
        res[str(N)] = {
            "du_smooth": du_smooth,
            "du_shock": du_shock,
            "raw_no_h_ratio_smooth": raw_over_llf_smooth,
            "raw_with_h_ratio_smooth": raw_over_h_llf_smooth,
            "scaled_ratio_smooth": scaled_over_llf_smooth,
        }
        print(f"  N={N:3d}: du_smooth={du_smooth:.5f}, du_shock={du_shock:.2f} | "
              f"raw/LLF={raw_over_llf_smooth:8.1f}x | h*raw/LLF={raw_over_h_llf_smooth:5.2f}x | "
              f"2d*g*du/LLF={scaled_over_llf_smooth:.2f}x")
    return res


def main():
    out = {}
    out["m1_wave_speeds"] = audit_m1_wave_speeds()
    out["m2_cfl_2d"] = audit_m2_cfl_2d()
    out["m3_citardauq"] = audit_m3_citardauq()
    out["m4_flux_vs_convex"] = audit_m4_flux_vs_convex()
    out["m5_fft_resize"] = audit_m5_fft_resize()
    out["m6_dead_gradients"] = audit_m6_dead_gradients()
    out["m7_scale_invariance"] = audit_m7_scale_invariance()

    out_path = Path(__file__).parent / "math_audit_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved full audit JSON to {out_path}")


if __name__ == "__main__":
    main()
