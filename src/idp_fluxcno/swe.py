"""2D Shallow Water Equations (SWE) with hydrostatic reconstruction (Audusse et al. 2004),
smooth velocity desingularization, AND differentiable well-balanced Monolithic Convex Limiting (MCL).

Guarantees for ANY finite raw neural flux correction f_raw:
  1. Exact algebraic mass conservation (sum h_i dx^2 preserved to machine precision).
  2. Exact depth positivity h >= 0 on wet, dry, and wet/dry-front cells (under 2D CFL <= 1).
  3. Exact lake-at-rest well-balancing (h + b = H0 on wet, h = 0 on dry island, q = 0)
     to machine precision (<1e-14 in float64) EVEN WITH adversarial random fluxes!
  4. AD-safe finite gradients at exact dry cells h = 0 and lake-at-rest states.

State vector convention: U = [h, qx, qy], shape (Nx, Ny, 3).
Bathymetry: b, shape (Nx, Ny).
"""

from __future__ import annotations

from typing import Tuple

import jax
import jax.numpy as jnp

GRAVITY: float = 9.81


def desingularize_velocity(
    h: jax.Array, q: jax.Array, eps: float = 1e-6
) -> jax.Array:
    """Smooth velocity desingularization: v = 2*h*q / (h^2 + max(h, eps)^2)."""
    eps_a = jnp.asarray(eps, dtype=h.dtype)
    denom = h * h + jnp.maximum(h, eps_a) ** 2
    return (2.0 * h * q) / denom


def _safe_celerity(h: jax.Array, g: float) -> jax.Array:
    """AD-safe wave celerity c = sqrt(g * h) avoiding NaN gradient at h = 0."""
    pos = h > 0.0
    h_safe = jnp.where(pos, jnp.maximum(h, jnp.asarray(1e-30, dtype=h.dtype)), 1.0)
    return jnp.where(pos, jnp.sqrt(g * h_safe), 0.0)


def _swe_flux_x(h: jax.Array, vx: jax.Array, vy: jax.Array, g: float) -> jax.Array:
    qx = h * vx
    qy = h * vy
    return jnp.stack([qx, qx * vx + 0.5 * g * h * h, qx * vy], axis=-1)


def _swe_flux_y(h: jax.Array, vx: jax.Array, vy: jax.Array, g: float) -> jax.Array:
    qx = h * vx
    qy = h * vy
    return jnp.stack([qy, qy * vx, qy * vy + 0.5 * g * h * h], axis=-1)


def swe_face_mcl(
    U_L: jax.Array,
    U_R: jax.Array,
    b_L: jax.Array,
    b_R: jax.Array,
    normal_axis: int,
    dx: float,
    f_raw: jax.Array | None = None,
    g: float = GRAVITY,
    eps_h: float = 1e-6,
    tau_eq: float = 1e-3,
    use_mcl: bool = True,
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute well-balanced LLF + hydrostatic source + equilibrium-modulated MCL correction.

    Returns:
        flux_L: (Nx, Ny, 3) total outward flux for L (s*F_llf + s*S_L - f*)
        flux_R: (Nx, Ny, 3) total inward flux for R (s*F_llf + s*S_R - f*)
        lam: (Nx, Ny) symmetric face wave speed
        h_L_star: (Nx, Ny) hydrostatically reconstructed depth on L side (<= h_L)
        h_R_star: (Nx, Ny) hydrostatically reconstructed depth on R side (<= h_R)
        h_bar_star: (Nx, Ny, 2) limited bar depths (h_bar*_L, h_bar*_R), both >= 0
        diag_rates: (Nx, Ny, 2) exact outgoing mass rates ((lam + vn_L)*h_L*, (lam - vn_R)*h_R*)
    """
    dtype = U_L.dtype
    h_L, qx_L, qy_L = U_L[..., 0], U_L[..., 1], U_L[..., 2]
    h_R, qx_R, qy_R = U_R[..., 0], U_R[..., 1], U_R[..., 2]

    vx_L = desingularize_velocity(h_L, qx_L, eps=eps_h)
    vy_L = desingularize_velocity(h_L, qy_L, eps=eps_h)
    vx_R = desingularize_velocity(h_R, qx_R, eps=eps_h)
    vy_R = desingularize_velocity(h_R, qy_R, eps=eps_h)

    # Audusse hydrostatic reconstruction
    b_star = jnp.maximum(b_L, b_R)
    h_L_star = jnp.maximum(0.0, h_L + b_L - b_star)
    h_R_star = jnp.maximum(0.0, h_R + b_R - b_star)

    qx_L_star = h_L_star * vx_L
    qy_L_star = h_L_star * vy_L
    qx_R_star = h_R_star * vx_R
    qy_R_star = h_R_star * vy_R

    U_L_star = jnp.stack([h_L_star, qx_L_star, qy_L_star], axis=-1)
    U_R_star = jnp.stack([h_R_star, qx_R_star, qy_R_star], axis=-1)

    c_L = _safe_celerity(h_L_star, g)
    c_R = _safe_celerity(h_R_star, g)
    if normal_axis == 0:
        vn_L, vn_R = vx_L, vx_R
        f_L = _swe_flux_x(h_L_star, vx_L, vy_L, g)
        f_R = _swe_flux_x(h_R_star, vx_R, vy_R, g)
    else:
        vn_L, vn_R = vy_L, vy_R
        f_L = _swe_flux_y(h_L_star, vx_L, vy_L, g)
        f_R = _swe_flux_y(h_R_star, vx_R, vy_R, g)

    # Note: zero wave speed on completely dry-dry faces keeps flux identically 0
    is_wet_face = (h_L_star > 0.0) | (h_R_star > 0.0)
    lam_raw = jnp.maximum(jnp.abs(vn_L) + c_L, jnp.abs(vn_R) + c_R)
    lam = jnp.where(is_wet_face, lam_raw, 0.0)
    F_llf = 0.5 * (f_L + f_R) - 0.5 * lam[..., None] * (U_R_star - U_L_star)

    # Hydrostatic source terms (exact momentum balance for lake-at-rest)
    zero = jnp.zeros_like(h_L)
    s_L = 0.5 * g * (h_L * h_L - h_L_star * h_L_star)
    s_R = 0.5 * g * (h_R * h_R - h_R_star * h_R_star)
    if normal_axis == 0:
        S_L = jnp.stack([zero, s_L, zero], axis=-1)
        S_R = jnp.stack([zero, s_R, zero], axis=-1)
    else:
        S_L = jnp.stack([zero, zero, s_L], axis=-1)
        S_R = jnp.stack([zero, zero, s_R], axis=-1)

    # Compute symmetric low-order bar state on wet faces (guaranteed h_bar >= 0!)
    lam_safe = jnp.where(is_wet_face & (lam > 0.0), lam, 1.0)
    inv_2lam = jnp.where(is_wet_face & (lam > 0.0), 0.5 / lam_safe, 0.0)
    U_bar = 0.5 * (U_L_star + U_R_star) - inv_2lam[..., None] * (f_R - f_L)
    h_bar = jnp.maximum(U_bar[..., 0], 0.0)

    if f_raw is None:
        f_star = jnp.zeros_like(U_L)
        h_bar_star_L = h_bar
        h_bar_star_R = h_bar
    else:
        # C^inf equilibrium modulator: identically 0 on lake-at-rest AND dry-dry faces!
        # eta*_K = h*_K + b* => eta*_R - eta*_L = h*_R - h*_L
        delta_eq = (
            jnp.abs(h_R_star - h_L_star)
            + jnp.abs(qx_L_star) + jnp.abs(qx_R_star)
            + jnp.abs(qy_L_star) + jnp.abs(qy_R_star)
        )
        tau_a = jnp.asarray(tau_eq, dtype=dtype)
        m_eq = (delta_eq * delta_eq) / (delta_eq * delta_eq + tau_a * tau_a)
        m_eq = jnp.where(is_wet_face & (lam > 0.0), m_eq, 0.0)
        f_eq = m_eq[..., None] * f_raw

        if use_mcl:
            two_d = dx * lam  # 2 * d_ij = s_ij * lam_ij
            two_d_safe = jnp.where(is_wet_face & (two_d > 0.0), two_d, 1.0)

            # Stage 1: Depth positivity & local DMP on h_bar*
            h_min = jnp.maximum(jnp.minimum(jnp.minimum(h_L_star, h_R_star), h_bar), 0.0)
            h_max = jnp.maximum(jnp.maximum(h_L_star, h_R_star), h_bar)
            sym_h_room = jnp.minimum(jnp.maximum(h_bar - h_min, 0.0), jnp.maximum(h_max - h_bar, 0.0))
            dh_raw = jnp.where(is_wet_face & (two_d > 0.0), f_eq[..., 0] / two_d_safe, 0.0)
            dh = jnp.clip(dh_raw, -sym_h_room, sym_h_room)
            dh = jnp.where(is_wet_face & (two_d > 0.0), dh, 0.0)
            h_bar_star_L = h_bar + dh
            h_bar_star_R = h_bar - dh

            # Stage 2: Symmetric local bound on momentum components (prevents dry-front velocity blowup!)
            def _limit_q(qL, qR, qb, fq_raw):
                q_min = jnp.minimum(jnp.minimum(qL, qR), qb)
                q_max = jnp.maximum(jnp.maximum(qL, qR), qb)
                sym_q = jnp.minimum(jnp.maximum(qb - q_min, 0.0), jnp.maximum(q_max - qb, 0.0))
                dq_raw = jnp.where(is_wet_face & (two_d > 0.0), fq_raw / two_d_safe, 0.0)
                dq = jnp.clip(dq_raw, -sym_q, sym_q)
                return jnp.where(is_wet_face & (two_d > 0.0), two_d * dq, 0.0)

            f_star_h = two_d * dh
            f_star_qx = _limit_q(qx_L_star, qx_R_star, U_bar[..., 1], f_eq[..., 1])
            f_star_qy = _limit_q(qy_L_star, qy_R_star, U_bar[..., 2], f_eq[..., 2])
            f_star = jnp.stack([f_star_h, f_star_qx, f_star_qy], axis=-1)
        else:
            f_star = f_eq
            two_d_safe = jnp.where(is_wet_face & (lam > 0.0), dx * lam, 1.0)
            dh = jnp.where(is_wet_face & (lam > 0.0), f_star[..., 0] / two_d_safe, 0.0)
            h_bar_star_L = h_bar + dh
            h_bar_star_R = h_bar - dh

    flux_L = dx * (F_llf + S_L) - f_star
    flux_R = dx * (F_llf + S_R) - f_star
    # Exact outgoing mass rates for Audusse wet-dry positivity identity:
    #   +F_llf[0] = (lam + vn_L)*h_L* - lam*h_bar
    #   -F_llf[0] = (lam - vn_R)*h_R* - lam*h_bar
    # Therefore h_i^{n+1} = (h_i - (dt/dx)*sum diag_rate_ij) + (dt/dx)*sum lam_ij * h_bar*_ij >= 0!
    diag_L = (lam + vn_L) * h_L_star
    diag_R = (lam - vn_R) * h_R_star
    return (
        flux_L,
        flux_R,
        lam,
        h_L_star,
        h_R_star,
        jnp.stack([h_bar_star_L, h_bar_star_R], axis=-1),
        jnp.stack([diag_L, diag_R], axis=-1),
    )


def compute_swe_cfl_dt(
    U: jax.Array,
    b: jax.Array,
    dx: float,
    cfl_1d: float = 0.20,
    g: float = GRAVITY,
    eps_h: float = 1e-6,
) -> jax.Array:
    """Compute exact 2D Audusse wet-dry CFL dt guaranteeing h_i^{n+1} >= 0 identically.

    Uses the exact outgoing mass rate sum_j (lam_ij + v_{i,n_ij}) * h*_{i,ij} / h_i <= sum_j 2*lam_ij.
    """
    U_Rx, b_Rx = jnp.roll(U, -1, axis=0), jnp.roll(b, -1, axis=0)
    U_Ry, b_Ry = jnp.roll(U, -1, axis=1), jnp.roll(b, -1, axis=1)
    _, _, lam_x, _, _, _, dr_x = swe_face_mcl(U, U_Rx, b, b_Rx, 0, dx, None, g, eps_h)
    _, _, lam_y, _, _, _, dr_y = swe_face_mcl(U, U_Ry, b, b_Ry, 1, dx, None, g, eps_h)
    # Exact per-cell outgoing rate divided by h_i (0 on dry cells!)
    rate_sum = (
        dr_x[..., 0] + jnp.roll(dr_x[..., 1], 1, axis=0)
        + dr_y[..., 0] + jnp.roll(dr_y[..., 1], 1, axis=1)
    )
    h = U[..., 0]
    h_safe = jnp.where(h > 0.0, h, 1.0)
    exact_rate = jnp.where(h > 0.0, rate_sum / h_safe, 0.0)
    lam_sum = lam_x + jnp.roll(lam_x, 1, axis=0) + lam_y + jnp.roll(lam_y, 1, axis=1)
    max_rate = jnp.maximum(jnp.max(jnp.maximum(exact_rate, lam_sum)), jnp.asarray(1e-12, dtype=U.dtype))
    # 4 * cfl_1d <= 1.0 (e.g. cfl_1d=0.20 -> 0.80 safety margin for SSP-RK2 stage 2!)
    return (4.0 * cfl_1d) * dx / max_rate


def swe_step_forward(
    U: jax.Array,
    b: jax.Array,
    dx: float,
    dt: float | jax.Array,
    f_raw_x: jax.Array | None = None,
    f_raw_y: jax.Array | None = None,
    g: float = GRAVITY,
    eps_h: float = 1e-6,
    tau_eq: float = 1e-3,
    use_mcl: bool = True,
    convex_height: bool = True,
) -> jax.Array:
    """Single forward-Euler step of 2D well-balanced SWE-MCL."""
    U_Rx, b_Rx = jnp.roll(U, -1, axis=0), jnp.roll(b, -1, axis=0)
    U_Ry, b_Ry = jnp.roll(U, -1, axis=1), jnp.roll(b, -1, axis=1)

    Fx_L, Fx_R, lam_x, _, _, hbx, dr_x = swe_face_mcl(
        U, U_Rx, b, b_Rx, 0, dx, f_raw_x, g, eps_h, tau_eq, use_mcl
    )
    Fy_L, Fy_R, lam_y, _, _, hby, dr_y = swe_face_mcl(
        U, U_Ry, b, b_Ry, 1, dx, f_raw_y, g, eps_h, tau_eq, use_mcl
    )

    cell_area = dx * dx
    U_next = U - (dt / cell_area) * (
        (Fx_L - jnp.roll(Fx_R, 1, axis=0)) + (Fy_L - jnp.roll(Fy_R, 1, axis=1))
    )

    if convex_height and use_mcl:
        # Exact Audusse convex height identity (bit-equivalent to flux form, IEEE h >= 0.0!):
        # h_i^{n+1} = (h_i - (dt/dx)*sum diag_rate_ij) + (dt/dx)*sum lam_ij * h_bar*_ij
        c = dt / dx
        h_rem = U[..., 0] - c * (
            dr_x[..., 0] + jnp.roll(dr_x[..., 1], 1, axis=0)
            + dr_y[..., 0] + jnp.roll(dr_y[..., 1], 1, axis=1)
        )
        h_pos = h_rem + c * (
            lam_x * hbx[..., 0] + jnp.roll(lam_x * hbx[..., 1], 1, axis=0)
            + lam_y * hby[..., 0] + jnp.roll(lam_y * hby[..., 1], 1, axis=1)
        )
        U_next = U_next.at[..., 0].set(h_pos)
    return U_next


def swe_step_rk2(
    U: jax.Array,
    b: jax.Array,
    dx: float,
    dt: float | jax.Array,
    f_raw_x1: jax.Array | None = None,
    f_raw_y1: jax.Array | None = None,
    f_raw_x2: jax.Array | None = None,
    f_raw_y2: jax.Array | None = None,
    g: float = GRAVITY,
    eps_h: float = 1e-6,
    tau_eq: float = 1e-3,
    use_mcl: bool = True,
    convex_height: bool = True,
) -> jax.Array:
    """SSP-RK2 (Heun) step for well-balanced 2D SWE-MCL."""
    if f_raw_x2 is None:
        f_raw_x2 = f_raw_x1
    if f_raw_y2 is None:
        f_raw_y2 = f_raw_y1
    U1 = swe_step_forward(U, b, dx, dt, f_raw_x1, f_raw_y1, g, eps_h, tau_eq, use_mcl, convex_height)
    U2 = swe_step_forward(U1, b, dx, dt, f_raw_x2, f_raw_y2, g, eps_h, tau_eq, use_mcl, convex_height)
    return 0.5 * (U + U2)


# ---------------------------------------------------------------------------
# Upgraded 2nd-order Well-Balanced 2D SWE: Kuzmin (2020) Neighborhood MCL + Recon Head
# ---------------------------------------------------------------------------
def _swe_minmod(a: jax.Array, b: jax.Array) -> jax.Array:
    same = (a * b) > 0.0
    return jnp.where(same, jnp.sign(a) * jnp.minimum(jnp.abs(a), jnp.abs(b)), 0.0)


def _swe_nbhd_bounds(q: jax.Array, qb_x: jax.Array, qb_y: jax.Array, floor_zero: bool = False) -> Tuple[jax.Array, jax.Array]:
    """Kuzmin (2020) neighborhood LED bounds over {i} U N(i) U adjacent bar states."""
    qmin = jnp.minimum(q, jnp.minimum(
        jnp.minimum(jnp.roll(q, 1, 0), jnp.roll(q, -1, 0)),
        jnp.minimum(jnp.roll(q, 1, 1), jnp.roll(q, -1, 1)),
    ))
    qmax = jnp.maximum(q, jnp.maximum(
        jnp.maximum(jnp.roll(q, 1, 0), jnp.roll(q, -1, 0)),
        jnp.maximum(jnp.roll(q, 1, 1), jnp.roll(q, -1, 1)),
    ))
    qmin = jnp.minimum(qmin, jnp.minimum(
        jnp.minimum(qb_x, jnp.roll(qb_x, 1, 0)),
        jnp.minimum(qb_y, jnp.roll(qb_y, 1, 1)),
    ))
    qmax = jnp.maximum(qmax, jnp.maximum(
        jnp.maximum(qb_x, jnp.roll(qb_x, 1, 0)),
        jnp.maximum(qb_y, jnp.roll(qb_y, 1, 1)),
    ))
    if floor_zero:
        qmin = jnp.maximum(qmin, 0.0)
    qmax = jnp.maximum(qmax, qmin)
    return qmin, qmax


def _swe_recon_mcl_fwd(
    U: jax.Array,
    b: jax.Array,
    dx: float,
    dt: float | jax.Array,
    psi_x: jax.Array,
    psi_y: jax.Array,
    g: float = GRAVITY,
    eps_h: float = 1e-6,
    use_mcl: bool = True,
) -> jax.Array:
    """Single forward-Euler step of 2nd-order well-balanced SWE with neural slope limiters
    psi_x, psi_y in [0, 2] on equilibrium variables (eta=h+b, vx, vy) + Kuzmin (2020)
    neighborhood MCL on depth h (exact mass conservation, exact h >= 0, exact lake-at-rest!).
    """
    h, qx, qy = U[..., 0], U[..., 1], U[..., 2]
    eta = h + b
    vx = desingularize_velocity(h, qx, eps=eps_h)
    vy = desingularize_velocity(h, qy, eps=eps_h)
    W = jnp.stack([eta, vx, vy], axis=-1)

    # Low-order Audusse LLF bar states for neighborhood MCL depth bounds
    U_Rx, b_Rx = jnp.roll(U, -1, axis=0), jnp.roll(b, -1, axis=0)
    U_Ry, b_Ry = jnp.roll(U, -1, axis=1), jnp.roll(b, -1, axis=1)

    def _low_order_dir(U_R, b_R, axis: int):
        h_L, qx_L, qy_L = h, qx, qy
        h_R, qx_R, qy_R = U_R[..., 0], U_R[..., 1], U_R[..., 2]
        vx_R = desingularize_velocity(h_R, qx_R, eps=eps_h)
        vy_R = desingularize_velocity(h_R, qy_R, eps=eps_h)
        b_s = jnp.maximum(b, b_R)
        h_Ls = jnp.maximum(0.0, h_L + b - b_s)
        h_Rs = jnp.maximum(0.0, h_R + b_R - b_s)
        U_Ls = jnp.stack([h_Ls, h_Ls * vx, h_Ls * vy], -1)
        U_Rs = jnp.stack([h_Rs, h_Rs * vx_R, h_Rs * vy_R], -1)
        c_L, c_R = _safe_celerity(h_Ls, g), _safe_celerity(h_Rs, g)
        if axis == 0:
            vn_L, vn_R = vx, vx_R
            f_L, f_R = _swe_flux_x(h_Ls, vx, vy, g), _swe_flux_x(h_Rs, vx_R, vy_R, g)
        else:
            vn_L, vn_R = vy, vy_R
            f_L, f_R = _swe_flux_y(h_Ls, vx, vy, g), _swe_flux_y(h_Rs, vx_R, vy_R, g)
        wet = (h_Ls > 0.0) | (h_Rs > 0.0)
        lam = jnp.where(wet, jnp.maximum(jnp.abs(vn_L) + c_L, jnp.abs(vn_R) + c_R), 0.0)
        F_llf = 0.5 * (f_L + f_R) - 0.5 * lam[..., None] * (U_Rs - U_Ls)
        lam_safe = jnp.where(wet & (lam > 0.0), lam, 1.0)
        inv_2l = jnp.where(wet & (lam > 0.0), 0.5 / lam_safe, 0.0)
        h_bar = jnp.maximum(0.5 * (h_Ls + h_Rs) - inv_2l * (f_R[..., 0] - f_L[..., 0]), 0.0)
        diag_L = (lam + vn_L) * h_Ls
        diag_R = (lam - vn_R) * h_Rs
        # Low-order hydrostatic source (used only if blending toward low-order at MCL)
        s_L = 0.5 * g * (h_L * h_L - h_Ls * h_Ls)
        s_R = 0.5 * g * (h_R * h_R - h_Rs * h_Rs)
        return F_llf, lam, h_bar, diag_L, diag_R, s_L, s_R, wet

    def _ho_dir(axis: int, psi: jax.Array):
        dm = W - jnp.roll(W, 1, axis=axis)
        dp = jnp.roll(W, -1, axis=axis) - W
        # Base slope = psi * minmod(dm, dp) with psi in [0, 2] -> spans 1st-order to full Sweby TVD!
        sl = psi * _swe_minmod(dm, dp)
        h_L_ext = (eta - 0.5 * sl[..., 0]) - b
        h_R_ext = (eta + 0.5 * sl[..., 0]) - b
        bad = (h <= 1e-5) | (h_L_ext <= 0.0) | (h_R_ext <= 0.0)
        sl = jnp.where(bad[..., None], 0.0, sl)

        W_L = W + 0.5 * sl
        W_R = jnp.roll(W - 0.5 * sl, -1, axis=axis)
        b_R = jnp.roll(b, -1, axis=axis)
        b_star = jnp.maximum(b, b_R)
        h_Lc = jnp.maximum(0.0, W_L[..., 0] - b)
        h_Rc = jnp.maximum(0.0, W_R[..., 0] - b_R)
        h_Ls = jnp.maximum(0.0, W_L[..., 0] - b_star)
        h_Rs = jnp.maximum(0.0, W_R[..., 0] - b_star)
        vx_L, vy_L, vx_R, vy_R = W_L[..., 1], W_L[..., 2], W_R[..., 1], W_R[..., 2]
        U_Ls = jnp.stack([h_Ls, h_Ls * vx_L, h_Ls * vy_L], -1)
        U_Rs = jnp.stack([h_Rs, h_Rs * vx_R, h_Rs * vy_R], -1)
        c_L, c_R = _safe_celerity(h_Ls, g), _safe_celerity(h_Rs, g)
        if axis == 0:
            vn_L, vn_R = vx_L, vx_R
            f_L, f_R = _swe_flux_x(h_Ls, vx_L, vy_L, g), _swe_flux_x(h_Rs, vx_R, vy_R, g)
        else:
            vn_L, vn_R = vy_L, vy_R
            f_L, f_R = _swe_flux_y(h_Ls, vx_L, vy_L, g), _swe_flux_y(h_Rs, vx_R, vy_R, g)
        wet = (h_Ls > 0.0) | (h_Rs > 0.0)
        lam = jnp.where(wet, jnp.maximum(jnp.abs(vn_L) + c_L, jnp.abs(vn_R) + c_R), 0.0)
        F_ho = 0.5 * (f_L + f_R) - 0.5 * lam[..., None] * (U_Rs - U_Ls)
        z = jnp.zeros_like(h)
        s_L = 0.5 * g * (h_Lc * h_Lc - h_Ls * h_Ls)
        s_R = 0.5 * g * (h_Rc * h_Rc - h_Rs * h_Rs)
        S_L = jnp.stack([z, s_L, z], -1) if axis == 0 else jnp.stack([z, z, s_L], -1)
        S_R = jnp.stack([z, s_R, z], -1) if axis == 0 else jnp.stack([z, z, s_R], -1)
        # Audusse & Bristeau (2005) centered bed-slope source term (exact lake-at-rest!)
        h_Lm = jnp.maximum(0.0, (eta - 0.5 * sl[..., 0]) - b)
        h_Rp = jnp.maximum(0.0, (eta + 0.5 * sl[..., 0]) - b)
        Sc = 0.5 * g * (h_Rp * h_Rp - h_Lm * h_Lm)
        S_cell = jnp.stack([z, Sc, z], -1) if axis == 0 else jnp.stack([z, z, Sc], -1)
        return F_ho, S_L, S_R, S_cell

    Flx, lx, hbx, dLx, dRx, _, _, wx = _low_order_dir(U_Rx, b_Rx, 0)
    Fly, ly, hby, dLy, dRy, _, _, wy = _low_order_dir(U_Ry, b_Ry, 1)
    Fhx, SxL, SxR, Sxc = _ho_dir(0, psi_x)
    Fhy, SyL, SyR, Syc = _ho_dir(1, psi_y)

    if use_mcl:
        # Exact Kuzmin (2020) neighborhood LED bounds on depth h!
        hmin_i, hmax_i = _swe_nbhd_bounds(h, hbx, hby, floor_zero=True)

        def _limit_h(F_llf, F_ho, lam, hb, wet, axis):
            # F_tot_h = F_llf_h - dh*lam => desired dh = (F_llf_h - F_ho_h) / lam
            lam_safe = jnp.where(wet & (lam > 0.0), lam, 1.0)
            dh_raw = jnp.where(wet & (lam > 0.0), (F_llf[..., 0] - F_ho[..., 0]) / lam_safe, 0.0)
            hmin_R = jnp.roll(hmin_i, -1, axis=axis)
            hmax_R = jnp.roll(hmax_i, -1, axis=axis)
            lo = jnp.minimum(jnp.maximum(hmin_i - hb, hb - hmax_R), 0.0)
            hi = jnp.maximum(jnp.minimum(hmax_i - hb, hb - hmin_R), 0.0)
            dh = jnp.where(wet & (lam > 0.0), jnp.clip(dh_raw, lo, hi), 0.0)
            F_h_lim = F_llf[..., 0] - lam * dh
            return F_ho.at[..., 0].set(F_h_lim), hb + dh, hb - dh

        Fhx, hbx_L, hbx_R = _limit_h(Flx, Fhx, lx, hbx, wx, 0)
        Fhy, hby_L, hby_R = _limit_h(Fly, Fhy, ly, hby, wy, 1)
    else:
        hbx_L = hbx_R = hbx
        hby_L = hby_R = hby

    Fx_L, Fx_R = Fhx + SxL, Fhx + SxR
    Fy_L, Fy_R = Fhy + SyL, Fhy + SyR
    div = (Fx_L - jnp.roll(Fx_R, 1, axis=0)) + (Fy_L - jnp.roll(Fy_R, 1, axis=1))
    U_next = U - (dt / dx) * (div - Sxc - Syc)

    if use_mcl:
        # Exact Audusse convex height update guarantees IEEE h >= 0.0 without clamping!
        c = dt / dx
        h_rem = h - c * (dLx + jnp.roll(dRx, 1, 0) + dLy + jnp.roll(dRy, 1, 1))
        h_pos = h_rem + c * (lx * hbx_L + jnp.roll(lx * hbx_R, 1, 0) + ly * hby_L + jnp.roll(ly * hby_R, 1, 1))
        U_next = U_next.at[..., 0].set(h_pos)
    return U_next


def swe_step_recon_mcl_rk2(
    U: jax.Array,
    b: jax.Array,
    dx: float,
    dt: float | jax.Array,
    psi_x: jax.Array,
    psi_y: jax.Array,
    g: float = GRAVITY,
    eps_h: float = 1e-6,
    use_mcl: bool = True,
) -> jax.Array:
    """SSP-RK2 step of 2nd-order well-balanced SWE with neural slope limiters + Kuzmin-2020 MCL."""
    U1 = _swe_recon_mcl_fwd(U, b, dx, dt, psi_x, psi_y, g, eps_h, use_mcl)
    U2 = _swe_recon_mcl_fwd(U1, b, dx, dt, psi_x, psi_y, g, eps_h, use_mcl)
    return 0.5 * (U + U2)
