"""Strong GPU-native classical FVM baselines in pure JIT-compiled JAX.

2D Euler baselines (all on exact same JAX/XLA stack):
  - LLF (1st order, GP wave speed)
  - MUSCL-Minmod + HLLC (2nd order)
  - MUSCL-MC + HLLC (2nd order)
  - FVM-MCL (2nd-order Kuzmin MCL with centered-gradient target flux, non-neural)
  - WENO5-Z + HLLC (5th-order Borges et al. 2008 WENO-Z reconstruction + SSP-RK3!)

2D SWE baselines:
  - WB-LLF (1st order Audusse hydrostatic reconstruction)
  - WB-MUSCL-MC (2nd order well-balanced hydrostatic reconstruction)
"""

from __future__ import annotations

from typing import Literal, Tuple

import jax
import jax.numpy as jnp

from .euler import (
    GAMMA,
    bar_state_and_flux,
    compute_neighborhood_rho_bounds,
    euler_flux_x,
    euler_flux_y,
    euler_step_rk2,
    mcl_limit_faces,
    wave_speed_guermond_popov,
)
from .swe import GRAVITY, compute_swe_cfl_dt, desingularize_velocity, _safe_celerity, _swe_flux_x, _swe_flux_y, swe_step_rk2


def _minmod(a: jax.Array, b: jax.Array) -> jax.Array:
    same = (a * b) > 0.0
    return jnp.where(same, jnp.sign(a) * jnp.minimum(jnp.abs(a), jnp.abs(b)), 0.0)


def _mc_limiter(dm: jax.Array, dp: jax.Array) -> jax.Array:
    same = (dm * dp) > 0.0
    mag = jnp.minimum(jnp.minimum(2.0 * jnp.abs(dm), 2.0 * jnp.abs(dp)), 0.5 * jnp.abs(dm + dp))
    return jnp.where(same, jnp.sign(dm) * mag, 0.0)


def _cons_to_prim(u: jax.Array, gamma: float = GAMMA, eps: float = 1e-10) -> jax.Array:
    rho = jnp.maximum(u[..., 0], jnp.asarray(eps, dtype=u.dtype))
    vx = u[..., 1] / rho
    vy = u[..., 2] / rho
    p = jnp.maximum((gamma - 1.0) * (u[..., 3] - 0.5 * (u[..., 1] * vx + u[..., 2] * vy)), jnp.asarray(eps, dtype=u.dtype))
    return jnp.stack([rho, vx, vy, p], axis=-1)


def _prim_to_cons(w: jax.Array, gamma: float = GAMMA) -> jax.Array:
    rho, vx, vy, p = w[..., 0], w[..., 1], w[..., 2], w[..., 3]
    E = p / (gamma - 1.0) + 0.5 * rho * (vx * vx + vy * vy)
    return jnp.stack([rho, rho * vx, rho * vy, E], axis=-1)


def hllc_flux(
    u_L: jax.Array,
    u_R: jax.Array,
    normal_axis: Literal[0, 1],
    gamma: float = GAMMA,
    eps: float = 1e-10,
) -> jax.Array:
    """2D HLLC Riemann flux (Toro Eq. 10.71-10.73)."""
    eps_a = jnp.asarray(eps, dtype=u_L.dtype)
    w_L = _cons_to_prim(u_L, gamma=gamma, eps=eps)
    w_R = _cons_to_prim(u_R, gamma=gamma, eps=eps)
    rho_L, vx_L, vy_L, p_L = w_L[..., 0], w_L[..., 1], w_L[..., 2], w_L[..., 3]
    rho_R, vx_R, vy_R, p_R = w_R[..., 0], w_R[..., 1], w_R[..., 2], w_R[..., 3]
    c_L = jnp.sqrt(gamma * p_L / rho_L)
    c_R = jnp.sqrt(gamma * p_R / rho_R)

    if normal_axis == 0:
        vn_L, vn_R, vt_L, vt_R = vx_L, vx_R, vy_L, vy_R
        f_L = euler_flux_x(u_L, gamma=gamma, eps_rho=eps)
        f_R = euler_flux_x(u_R, gamma=gamma, eps_rho=eps)
    else:
        vn_L, vn_R, vt_L, vt_R = vy_L, vy_R, vx_L, vx_R
        f_L = euler_flux_y(u_L, gamma=gamma, eps_rho=eps)
        f_R = euler_flux_y(u_R, gamma=gamma, eps_rho=eps)

    sq_L, sq_R = jnp.sqrt(rho_L), jnp.sqrt(rho_R)
    inv_sq = 1.0 / (sq_L + sq_R)
    vn_roe = (sq_L * vn_L + sq_R * vn_R) * inv_sq
    vt_roe = (sq_L * vt_L + sq_R * vt_R) * inv_sq
    H_L = (u_L[..., 3] + p_L) / rho_L
    H_R = (u_R[..., 3] + p_R) / rho_R
    H_roe = (sq_L * H_L + sq_R * H_R) * inv_sq
    c_roe = jnp.sqrt(jnp.maximum((gamma - 1.0) * (H_roe - 0.5 * (vn_roe**2 + vt_roe**2)), eps_a))

    S_L = jnp.minimum(vn_L - c_L, vn_roe - c_roe)
    S_R = jnp.maximum(vn_R + c_R, vn_roe + c_roe)
    denom_S = rho_L * (S_L - vn_L) - rho_R * (S_R - vn_R)
    denom_S_safe = jnp.where(jnp.abs(denom_S) > eps_a, denom_S, jnp.where(denom_S >= 0.0, eps_a, -eps_a))
    S_star = (p_R - p_L + rho_L * vn_L * (S_L - vn_L) - rho_R * vn_R * (S_R - vn_R)) / denom_S_safe

    def _star(u_K, rho_K, vn_K, vt_K, p_K, S_K):
        d = S_K - S_star
        d_safe = jnp.where(jnp.abs(d) > eps_a, d, jnp.where(d >= 0.0, eps_a, -eps_a))
        fac = rho_K * (S_K - vn_K) / d_safe
        denom_K = rho_K * (S_K - vn_K)
        denom_K_safe = jnp.where(jnp.abs(denom_K) > eps_a, denom_K, jnp.where(denom_K >= 0.0, eps_a, -eps_a))
        E_star = fac * (u_K[..., 3] / rho_K + (S_star - vn_K) * (S_star + p_K / denom_K_safe))
        if normal_axis == 0:
            return jnp.stack([fac, fac * S_star, fac * vt_K, E_star], axis=-1)
        return jnp.stack([fac, fac * vt_K, fac * S_star, E_star], axis=-1)

    f_star_L = f_L + S_L[..., None] * (_star(u_L, rho_L, vn_L, vt_L, p_L, S_L) - u_L)
    f_star_R = f_R + S_R[..., None] * (_star(u_R, rho_R, vn_R, vt_R, p_R, S_R) - u_R)
    return jnp.where(
        (S_L >= 0.0)[..., None], f_L,
        jnp.where((S_star >= 0.0)[..., None], f_star_L,
                  jnp.where((S_R >= 0.0)[..., None], f_star_R, f_R)),
    )


def _reconstruct_muscl(
    u: jax.Array, axis: int, limiter: Literal["mc", "minmod"] = "mc",
    gamma: float = GAMMA, eps: float = 1e-8,
) -> Tuple[jax.Array, jax.Array]:
    w = _cons_to_prim(u, gamma=gamma, eps=eps)
    dm = w - jnp.roll(w, 1, axis=axis)
    dp = jnp.roll(w, -1, axis=axis) - w
    slope = _mc_limiter(dm, dp) if limiter == "mc" else _minmod(dm, dp)
    wl, wr = w - 0.5 * slope, w + 0.5 * slope
    bad = (wl[..., 0] <= eps) | (wr[..., 0] <= eps) | (wl[..., 3] <= eps) | (wr[..., 3] <= eps)
    slope = jnp.where(bad[..., None], 0.0, slope)
    w_L = w + 0.5 * slope
    w_R = jnp.roll(w - 0.5 * slope, -1, axis=axis)
    return _prim_to_cons(w_L, gamma=gamma), _prim_to_cons(w_R, gamma=gamma)


def _weno5z_left_face(q: jax.Array, axis: int) -> jax.Array:
    """5th-order WENO-Z (Borges et al. 2008) reconstruction of q_{i+1/2}^- (left state of face i+1/2)."""
    qm2 = jnp.roll(q, 2, axis=axis)
    qm1 = jnp.roll(q, 1, axis=axis)
    q0 = q
    qp1 = jnp.roll(q, -1, axis=axis)
    qp2 = jnp.roll(q, -2, axis=axis)

    # Candidate polynomials
    p0 = (2.0 * qm2 - 7.0 * qm1 + 11.0 * q0) / 6.0
    p1 = (-qm1 + 5.0 * q0 + 2.0 * qp1) / 6.0
    p2 = (2.0 * q0 + 5.0 * qp1 - qp2) / 6.0

    # Jiang-Shu smoothness indicators
    b0 = (13.0 / 12.0) * (qm2 - 2.0 * qm1 + q0) ** 2 + 0.25 * (qm2 - 4.0 * qm1 + 3.0 * q0) ** 2
    b1 = (13.0 / 12.0) * (qm1 - 2.0 * q0 + qp1) ** 2 + 0.25 * (qm1 - qp1) ** 2
    b2 = (13.0 / 12.0) * (q0 - 2.0 * qp1 + qp2) ** 2 + 0.25 * (3.0 * q0 - 4.0 * qp1 + qp2) ** 2

    tau5 = jnp.abs(b0 - b2)
    eps = jnp.asarray(1e-6 if q.dtype == jnp.float32 else 1e-40, dtype=q.dtype)
    a0 = 0.1 * (1.0 + (tau5 / (b0 + eps)) ** 2)
    a1 = 0.6 * (1.0 + (tau5 / (b1 + eps)) ** 2)
    a2 = 0.3 * (1.0 + (tau5 / (b2 + eps)) ** 2)
    inv_sum = 1.0 / (a0 + a1 + a2)
    return (a0 * p0 + a1 * p1 + a2 * p2) * inv_sum


def _reconstruct_weno5z(
    u: jax.Array, axis: int, gamma: float = GAMMA, eps: float = 1e-8
) -> Tuple[jax.Array, jax.Array]:
    """WENO5-Z reconstruction in primitive variables with positivity fallback to 1st order."""
    w = _cons_to_prim(u, gamma=gamma, eps=eps)
    w_L = _weno5z_left_face(w, axis)
    # By reflection symmetry, right state w_{i+1/2}^+ is left state of flipped array
    w_rev = jnp.flip(w, axis=axis)
    w_R_rev = _weno5z_left_face(w_rev, axis)
    w_R = jnp.roll(jnp.flip(w_R_rev, axis=axis), -1, axis=axis)

    # Positivity fallback: fall back to piecewise-constant cell states at face if rho<=eps or p<=eps
    w_next = jnp.roll(w, -1, axis=axis)
    bad_L = (w_L[..., 0] <= eps) | (w_L[..., 3] <= eps) | (~jnp.all(jnp.isfinite(w_L), axis=-1))
    bad_R = (w_R[..., 0] <= eps) | (w_R[..., 3] <= eps) | (~jnp.all(jnp.isfinite(w_R), axis=-1))
    bad = bad_L | bad_R
    w_L = jnp.where(bad[..., None], w, w_L)
    w_R = jnp.where(bad[..., None], w_next, w_R)
    return _prim_to_cons(w_L, gamma=gamma), _prim_to_cons(w_R, gamma=gamma)


def euler_cfl_dt(u: jax.Array, h: float, cfl_1d: float = 0.20, gamma: float = GAMMA) -> jax.Array:
    u_Rx, u_Ry = jnp.roll(u, -1, axis=0), jnp.roll(u, -1, axis=1)
    lam_x = wave_speed_guermond_popov(u, u_Rx, 0, gamma=gamma, safety_factor=1.05)
    lam_y = wave_speed_guermond_popov(u, u_Ry, 1, gamma=gamma, safety_factor=1.05)
    lam_sum = lam_x + jnp.roll(lam_x, 1, axis=0) + lam_y + jnp.roll(lam_y, 1, axis=1)
    return (4.0 * cfl_1d) * h / jnp.max(lam_sum)


def _euler_muscl_fwd(
    u: jax.Array, h: float, dt: float | jax.Array, limiter: str = "mc", flux: str = "hllc", gamma: float = GAMMA
) -> jax.Array:
    eps = 1e-10 if u.dtype == jnp.float64 else 1e-6
    u_Lx, u_Rx = _reconstruct_muscl(u, 0, limiter=limiter, gamma=gamma, eps=eps)
    u_Ly, u_Ry = _reconstruct_muscl(u, 1, limiter=limiter, gamma=gamma, eps=eps)
    if flux == "hllc":
        Fx = hllc_flux(u_Lx, u_Rx, 0, gamma=gamma, eps=eps)
        Fy = hllc_flux(u_Ly, u_Ry, 1, gamma=gamma, eps=eps)
    else:
        Fx = 0.5 * (euler_flux_x(u_Lx, gamma) + euler_flux_x(u_Rx, gamma)) - 0.5 * wave_speed_guermond_popov(u_Lx, u_Rx, 0, gamma)[..., None] * (u_Rx - u_Lx)
        Fy = 0.5 * (euler_flux_y(u_Ly, gamma) + euler_flux_y(u_Ry, gamma)) - 0.5 * wave_speed_guermond_popov(u_Ly, u_Ry, 1, gamma)[..., None] * (u_Ry - u_Ly)
    return u - (dt / h) * ((Fx - jnp.roll(Fx, 1, axis=0)) + (Fy - jnp.roll(Fy, 1, axis=1)))


def muscl_step_rk2(
    u: jax.Array, h: float, dt: float | jax.Array, limiter: str = "mc", flux: str = "hllc", gamma: float = GAMMA
) -> jax.Array:
    u1 = _euler_muscl_fwd(u, h, dt, limiter=limiter, flux=flux, gamma=gamma)
    u2 = _euler_muscl_fwd(u1, h, dt, limiter=limiter, flux=flux, gamma=gamma)
    return 0.5 * (u + u2)


def _euler_weno5_fwd(u: jax.Array, h: float, dt: float | jax.Array, gamma: float = GAMMA) -> jax.Array:
    eps = 1e-10 if u.dtype == jnp.float64 else 1e-6
    u_Lx, u_Rx = _reconstruct_weno5z(u, 0, gamma=gamma, eps=eps)
    u_Ly, u_Ry = _reconstruct_weno5z(u, 1, gamma=gamma, eps=eps)
    Fx = hllc_flux(u_Lx, u_Rx, 0, gamma=gamma, eps=eps)
    Fy = hllc_flux(u_Ly, u_Ry, 1, gamma=gamma, eps=eps)
    return u - (dt / h) * ((Fx - jnp.roll(Fx, 1, axis=0)) + (Fy - jnp.roll(Fy, 1, axis=1)))


def weno5z_step_rk3(u: jax.Array, h: float, dt: float | jax.Array, gamma: float = GAMMA) -> jax.Array:
    """Classic 3-stage SSP-RK3 (Shu-Osher) with 5th-order WENO5-Z + HLLC."""
    u1 = _euler_weno5_fwd(u, h, dt, gamma=gamma)
    u2 = 0.75 * u + 0.25 * _euler_weno5_fwd(u1, h, dt, gamma=gamma)
    return (1.0 / 3.0) * u + (2.0 / 3.0) * _euler_weno5_fwd(u2, h, dt, gamma=gamma)


def _kuzmin_mcl_euler_fwd(u: jax.Array, h: float, dt: float | jax.Array, gamma: float = GAMMA) -> jax.Array:
    """Exact 2nd-order Kuzmin (2020) FVM-MCL using neighborhood LED density bounds."""
    eps = 1e-10 if u.dtype == jnp.float64 else 1e-6
    u_Rx, u_Ry = jnp.roll(u, -1, axis=0), jnp.roll(u, -1, axis=1)
    _, d_x, ub_x, F_llf_x = bar_state_and_flux(u, u_Rx, 0, h, gamma=gamma, safety_factor=1.05, wave_speed_method="gp")
    _, d_y, ub_y, F_llf_y = bar_state_and_flux(u, u_Ry, 1, h, gamma=gamma, safety_factor=1.05, wave_speed_method="gp")
    rmin_i, rmax_i = compute_neighborhood_rho_bounds(u, ub_x, ub_y, bc="periodic")
    u_mLx, u_mRx = _reconstruct_muscl(u, 0, limiter="mc", gamma=gamma, eps=eps)
    u_mLy, u_mRy = _reconstruct_muscl(u, 1, limiter="mc", gamma=gamma, eps=eps)
    F_ho_x = hllc_flux(u_mLx, u_mRx, 0, gamma=gamma, eps=eps)
    F_ho_y = hllc_flux(u_mLy, u_mRy, 1, gamma=gamma, eps=eps)
    f_raw_x = h * (F_llf_x - F_ho_x)
    f_raw_y = h * (F_llf_y - F_ho_y)
    f_sx = mcl_limit_faces(
        u, u_Rx, ub_x, d_x, f_raw_x,
        rmin_L=rmin_i, rmax_L=rmax_i,
        rmin_R=jnp.roll(rmin_i, -1, axis=0), rmax_R=jnp.roll(rmax_i, -1, axis=0),
    )
    f_sy = mcl_limit_faces(
        u, u_Ry, ub_y, d_y, f_raw_y,
        rmin_L=rmin_i, rmax_L=rmax_i,
        rmin_R=jnp.roll(rmin_i, -1, axis=1), rmax_R=jnp.roll(rmax_i, -1, axis=1),
    )
    F_tot_x = h * F_llf_x - f_sx
    F_tot_y = h * F_llf_y - f_sy
    return u - (dt / (h * h)) * ((F_tot_x - jnp.roll(F_tot_x, 1, axis=0)) + (F_tot_y - jnp.roll(F_tot_y, 1, axis=1)))


def kuzmin_mcl_step_rk2(u: jax.Array, h: float, dt: float | jax.Array, gamma: float = GAMMA) -> jax.Array:
    """Classical 2nd-order Kuzmin FVM-MCL + SSP-RK2."""
    u1 = _kuzmin_mcl_euler_fwd(u, h, dt, gamma=gamma)
    u2 = _kuzmin_mcl_euler_fwd(u1, h, dt, gamma=gamma)
    return 0.5 * (u + u2)


def llf_step_rk2(u: jax.Array, h: float, dt: float | jax.Array, gamma: float = GAMMA) -> jax.Array:
    return euler_step_rk2(u, h, dt, gamma=gamma, safety_factor=1.05, wave_speed_method="gp", form="flux")


# ---------------------------------------------------------------------------
# 2D SWE Classical Well-Balanced MUSCL-MC Baseline
# ---------------------------------------------------------------------------
def _swe_wb_muscl_fwd(U: jax.Array, b: jax.Array, dx: float, dt: float | jax.Array, g: float = GRAVITY, eps_h: float = 1e-6) -> jax.Array:
    """Well-balanced 2nd-order Audusse hydrostatic reconstruction with MC slope limiter on (eta, vx, vy)."""
    h, qx, qy = U[..., 0], U[..., 1], U[..., 2]
    eta = h + b
    vx = desingularize_velocity(h, qx, eps=eps_h)
    vy = desingularize_velocity(h, qy, eps=eps_h)
    W = jnp.stack([eta, vx, vy], axis=-1)

    def _dir(axis: int):
        dm = W - jnp.roll(W, 1, axis=axis)
        dp = jnp.roll(W, -1, axis=axis) - W
        sl = _mc_limiter(dm, dp)
        # Flatten slope near dry cells or when reconstruction creates negative depth
        h_L_ext = (eta - 0.5 * sl[..., 0]) - b
        h_R_ext = (eta + 0.5 * sl[..., 0]) - b
        bad = (h <= 1e-5) | (h_L_ext <= 0.0) | (h_R_ext <= 0.0)
        sl = jnp.where(bad[..., None], 0.0, sl)

        # Face i+1/2 states: L from cell i (+0.5*sl), R from cell i+1 (-0.5*sl)
        W_L = W + 0.5 * sl
        W_R = jnp.roll(W - 0.5 * sl, -1, axis=axis)
        b_L = b
        b_R = jnp.roll(b, -1, axis=axis)
        b_star = jnp.maximum(b_L, b_R)
        h_L_c = jnp.maximum(0.0, W_L[..., 0] - b_L)
        h_R_c = jnp.maximum(0.0, W_R[..., 0] - b_R)
        h_Ls = jnp.maximum(0.0, W_L[..., 0] - b_star)
        h_Rs = jnp.maximum(0.0, W_R[..., 0] - b_star)

        vx_L, vy_L = W_L[..., 1], W_L[..., 2]
        vx_R, vy_R = W_R[..., 1], W_R[..., 2]
        U_Ls = jnp.stack([h_Ls, h_Ls * vx_L, h_Ls * vy_L], axis=-1)
        U_Rs = jnp.stack([h_Rs, h_Rs * vx_R, h_Rs * vy_R], axis=-1)
        c_L, c_R = _safe_celerity(h_Ls, g), _safe_celerity(h_Rs, g)
        if axis == 0:
            vn_L, vn_R = vx_L, vx_R
            f_L, f_R = _swe_flux_x(h_Ls, vx_L, vy_L, g), _swe_flux_x(h_Rs, vx_R, vy_R, g)
        else:
            vn_L, vn_R = vy_L, vy_R
            f_L, f_R = _swe_flux_y(h_Ls, vx_L, vy_L, g), _swe_flux_y(h_Rs, vx_R, vy_R, g)
        wet = (h_Ls > 0.0) | (h_Rs > 0.0)
        lam = jnp.where(wet, jnp.maximum(jnp.abs(vn_L) + c_L, jnp.abs(vn_R) + c_R), 0.0)
        F_llf = 0.5 * (f_L + f_R) - 0.5 * lam[..., None] * (U_Rs - U_Ls)
        z = jnp.zeros_like(h)
        s_L = 0.5 * g * (h_L_c * h_L_c - h_Ls * h_Ls)
        s_R = 0.5 * g * (h_R_c * h_R_c - h_Rs * h_Rs)
        S_L = jnp.stack([z, s_L, z], axis=-1) if axis == 0 else jnp.stack([z, z, s_L], axis=-1)
        S_R = jnp.stack([z, s_R, z], axis=-1) if axis == 0 else jnp.stack([z, z, s_R], axis=-1)
        # Cell-centered slope source term (Audusse & Bristeau 2005)
        h_L_m = jnp.maximum(0.0, (W[..., 0] - 0.5 * sl[..., 0]) - b)
        h_R_p = jnp.maximum(0.0, (W[..., 0] + 0.5 * sl[..., 0]) - b)
        Sc = 0.5 * g * (h_R_p * h_R_p - h_L_m * h_L_m)
        S_cell = jnp.stack([z, Sc, z], axis=-1) if axis == 0 else jnp.stack([z, z, Sc], axis=-1)
        return F_llf + S_L, F_llf + S_R, S_cell

    Fx_L, Fx_R, Sx_c = _dir(0)
    Fy_L, Fy_R, Sy_c = _dir(1)
    # Note sign on S_cell: integral of -g h db/dx inside cell = +0.5*g*(h_{i+1/2-}^2 - h_{i-1/2+}^2)
    div = (Fx_L - jnp.roll(Fx_R, 1, axis=0)) + (Fy_L - jnp.roll(Fy_R, 1, axis=1))
    U_n = U - (dt / dx) * (div - Sx_c - Sy_c)
    return U_n


def swe_muscl_step_rk2(U: jax.Array, b: jax.Array, dx: float, dt: float | jax.Array, g: float = GRAVITY, eps_h: float = 1e-6) -> jax.Array:
    U1 = _swe_wb_muscl_fwd(U, b, dx, dt, g=g, eps_h=eps_h)
    U2 = _swe_wb_muscl_fwd(U1, b, dx, dt, g=g, eps_h=eps_h)
    return 0.5 * (U + U2)
