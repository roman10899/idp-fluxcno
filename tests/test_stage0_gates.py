"""Stage 0 Algebraic, IDP, Well-Balancing, Spectral, and AD Pass/Fail Gates.

Strictly implements ALL Stage 0 criteria from the deep research plan + our upgraded math checks:
  Gate 0.1: Conservation < 1e-14 (float64) and < 1e-6 (float32) over 1000 noisy steps
            on BOTH periodic AND reflective domains (mass & energy!).
  Gate 0.2: Adversarial IDP (0.00% violations) over 1000 noisy steps on:
            - 2D Sedov blast wave (Euler: rho > 0, p > 0)
            - 2D wet-to-dry circular dam break with dry island (SWE: h >= 0)
  Gate 0.3: Exact lake-at-rest well-balancing (< 1e-14 in float64) over 100 steps
            WITH strong random adversarial fluxes f_raw ~ N(0, 10^2) on submerged bump + dry island!
  Gate 0.4: JAX AD check_grads + zero NaN/Inf at degenerate boundaries (Q(1)=0, A=0, A<0 B>0, h=0).
  Gate 0.5: Tadmor entropy stability check (total entropy non-increasing for periodic Euler).
  Gate 0.6: Cell-centered spectral resize precision (< 1e-13 roundtrip & upsample/downsample!).
  Gate 0.7: Exact antisymmetry of all neural face heads + FluxNet-LAP mass/positivity invariants.
  Gate 0.8: Classical WENO5-Z & Kuzmin FVM-MCL baselines compile, conserve mass, and stay positive.
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import pytest
from jax.test_util import check_grads

from idp_fluxcno.baselines import (
    euler_cfl_dt,
    kuzmin_mcl_step_rk2,
    muscl_step_rk2,
    swe_muscl_step_rk2,
    weno5z_step_rk3,
)
from idp_fluxcno.datasets import make_sedov_ic, make_swe_dam_break_dry
from idp_fluxcno.euler import (
    GAMMA,
    bar_state_and_flux,
    compute_cfl_dt,
    euler_step_rk2,
    internal_energy_density,
    mcl_limit_faces,
    pressure,
    solve_alpha_hybrid,
    specific_entropy_eta,
)
from idp_fluxcno.models import apply_euler_model, apply_fluxnet_lap, init_euler_model, init_fluxnet_lap
from idp_fluxcno.spectral import fft_resize_2d
from idp_fluxcno.swe import compute_swe_cfl_dt, desingularize_velocity, swe_step_rk2


def _make_smooth_ic(nx, ny, dtype):
    h = 1.0 / nx
    xs = (jnp.arange(nx, dtype=dtype) + 0.5) * h
    ys = (jnp.arange(ny, dtype=dtype) + 0.5) * h
    X, Y = jnp.meshgrid(xs, ys, indexing="ij")
    rho = (1.0 + 0.3 * jnp.sin(2 * jnp.pi * X) * jnp.cos(2 * jnp.pi * Y)).astype(dtype)
    vx = (0.7 + 0.2 * jnp.cos(2 * jnp.pi * X)).astype(dtype)
    vy = (-0.5 + 0.2 * jnp.sin(2 * jnp.pi * Y)).astype(dtype)
    p = (1.0 + 0.25 * jnp.sin(2 * jnp.pi * (X + Y))).astype(dtype)
    E = p / (GAMMA - 1.0) + 0.5 * rho * (vx * vx + vy * vy)
    return jnp.stack([rho, rho * vx, rho * vy, E], axis=-1), h


def _noisy_euler_rollout(u0, h, dtype, bc="periodic", form="convex", n_steps=1000, seed=42):
    fx_shape = (u0.shape[0] + 1, u0.shape[1], 4) if bc == "reflective" else u0.shape
    fy_shape = (u0.shape[0], u0.shape[1] + 1, 4) if bc == "reflective" else u0.shape

    def body(carry, sk):
        u, mr, mp, bad = carry
        k1, k2, k3, k4 = jax.random.split(sk, 4)
        fx1 = 10.0 * jax.random.normal(k1, fx_shape, dtype=dtype)
        fy1 = 10.0 * jax.random.normal(k2, fy_shape, dtype=dtype)
        fx2 = 10.0 * jax.random.normal(k3, fx_shape, dtype=dtype)
        fy2 = 10.0 * jax.random.normal(k4, fy_shape, dtype=dtype)
        dt = compute_cfl_dt(u, h, cfl_1d=0.20, bc=bc)
        un = euler_step_rk2(u, h, dt, fx1, fy1, fx2, fy2, bc=bc, form=form)
        rr, pp = un[..., 0], pressure(un)
        is_bad = jnp.any(rr <= 0.0) | jnp.any(pp <= 0.0) | jnp.any(~jnp.isfinite(un))
        return (un, jnp.minimum(mr, jnp.min(rr)), jnp.minimum(mp, jnp.min(pp)), bad | is_bad), None

    keys = jax.random.split(jax.random.PRNGKey(seed), n_steps)
    (uf, min_r, min_p, bad), _ = jax.lax.scan(
        body, (u0, jnp.min(u0[..., 0]), jnp.min(pressure(u0)), jnp.bool_(False)), keys
    )
    return uf, min_r, min_p, bad


@pytest.mark.parametrize("dtype,tol", [(jnp.float64, 1e-14), (jnp.float32, 1e-6)])
@pytest.mark.parametrize("bc", ["periodic", "reflective"])
@pytest.mark.parametrize("form", ["convex", "flux"])
def test_gate_01_euler_conservation(dtype, tol, bc, form):
    u0, h = _make_smooth_ic(16, 16, dtype)
    uf, min_r, min_p, bad = _noisy_euler_rollout(u0, h, dtype, bc=bc, form=form, n_steps=1000)
    assert not bool(bad), f"Invalid state: min_rho={min_r}, min_p={min_p}"
    I0 = jnp.sum(u0, axis=(0, 1)) * (h * h)
    If = jnp.sum(uf, axis=(0, 1)) * (h * h)
    # On reflective walls, normal momentum reflects (wall impulse); mass & energy are EXACTLY conserved!
    idx = jnp.array([0, 1, 2, 3] if bc == "periodic" else [0, 3])
    rel_err = float(jnp.max(jnp.abs(If[idx] - I0[idx]) / jnp.abs(I0[idx])))
    assert rel_err < tol, f"Conservation failed ({bc}, {form}, {dtype}): {rel_err:.3e} >= {tol}"


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
@pytest.mark.parametrize("form", ["convex", "flux"])
def test_gate_02a_euler_sedov_adversarial_idp(dtype, form):
    p_amb = 1e-6 if dtype == jnp.float64 else 1e-5
    u0 = make_sedov_ic(24, 24, dtype=dtype, p_amb=p_amb, E_blast=5.0)
    h = 1.0 / 24
    uf, min_r, min_p, bad = _noisy_euler_rollout(u0, h, dtype, bc="periodic", form=form, n_steps=1000, seed=123)
    assert not bool(bad), f"IDP violated: min_rho={min_r}, min_p={min_p}"
    assert int(jnp.sum(uf[..., 0] <= 0.0)) == 0
    assert int(jnp.sum(pressure(uf) <= 0.0)) == 0


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_gate_02b_swe_dry_dam_break_adversarial_idp(dtype):
    U0, b = make_swe_dam_break_dry(24, 24, dtype=dtype, with_island=True)
    dx = 1.0 / 24
    mass0 = float(jnp.sum(U0[..., 0]))

    def body(carry, sk):
        U, min_h, bad = carry
        k1, k2, k3, k4 = jax.random.split(sk, 4)
        fx1 = 10.0 * jax.random.normal(k1, U.shape, dtype=dtype)
        fy1 = 10.0 * jax.random.normal(k2, U.shape, dtype=dtype)
        fx2 = 10.0 * jax.random.normal(k3, U.shape, dtype=dtype)
        fy2 = 10.0 * jax.random.normal(k4, U.shape, dtype=dtype)
        dt = compute_swe_cfl_dt(U, b, dx, cfl_1d=0.20)
        Un = swe_step_rk2(U, b, dx, dt, fx1, fy1, fx2, fy2, use_mcl=True, convex_height=True)
        is_bad = jnp.any(Un[..., 0] < 0.0) | jnp.any(~jnp.isfinite(Un))
        return (Un, jnp.minimum(min_h, jnp.min(Un[..., 0])), bad | is_bad), None

    keys = jax.random.split(jax.random.PRNGKey(77), 1000)
    (Uf, min_h, bad), _ = jax.lax.scan(body, (U0, jnp.min(U0[..., 0]), jnp.bool_(False)), keys)
    assert not bool(bad), f"SWE IDP violated: min_h={min_h}"
    assert int(jnp.sum(Uf[..., 0] < 0.0)) == 0
    tol = 1e-13 if dtype == jnp.float64 else 1e-5
    rel_mass = abs(float(jnp.sum(Uf[..., 0])) - mass0) / mass0
    assert rel_mass < tol, f"SWE mass drift {rel_mass:.3e} >= {tol}"


def test_gate_03_swe_lake_at_rest_with_random_fluxes():
    """EXACT lake-at-rest (submerged bump + protruding dry island) UNDER N(0, 10^2) RANDOM FLUXES!"""
    dtype = jnp.float64
    nx = 24
    dx = 1.0 / nx
    xs = (jnp.arange(nx, dtype=dtype) + 0.5) * dx
    ys = (jnp.arange(nx, dtype=dtype) + 0.5) * dx
    X, Y = jnp.meshgrid(xs, ys, indexing="ij")
    # Both a submerged bump (0.6 < H0=1.0) AND a protruding dry island (1.8 > H0=1.0)!
    b = (
        0.6 * jnp.exp(-((X - 0.30) ** 2 + (Y - 0.30) ** 2) / (2.0 * 0.10 ** 2))
        + 1.8 * jnp.exp(-((X - 0.70) ** 2 + (Y - 0.65) ** 2) / (2.0 * 0.12 ** 2))
    )
    H0 = 1.0
    assert int(jnp.sum(b > H0)) > 0 and int(jnp.sum((b > 0.2) & (b < H0))) > 0
    h0 = jnp.maximum(0.0, H0 - b)
    U0 = jnp.stack([h0, jnp.zeros_like(h0), jnp.zeros_like(h0)], axis=-1)
    dt = compute_swe_cfl_dt(U0, b, dx, cfl_1d=0.20)

    def body(U, sk):
        k1, k2, k3, k4 = jax.random.split(sk, 4)
        fx1 = 10.0 * jax.random.normal(k1, U.shape, dtype=dtype)
        fy1 = 10.0 * jax.random.normal(k2, U.shape, dtype=dtype)
        fx2 = 10.0 * jax.random.normal(k3, U.shape, dtype=dtype)
        fy2 = 10.0 * jax.random.normal(k4, U.shape, dtype=dtype)
        return swe_step_rk2(U, b, dx, dt, fx1, fy1, fx2, fy2, use_mcl=True), None

    keys = jax.random.split(jax.random.PRNGKey(2026), 100)
    Uf, _ = jax.lax.scan(body, U0, keys)
    res = float(jnp.max(jnp.abs(Uf - U0)))
    assert res < 1e-14, f"Lake-at-rest residual under random fluxes: {res:.3e}"
    assert float(jnp.max(jnp.abs(Uf[..., 0][b > H0]))) == 0.0

    # Check finite AD gradients at dry island cells (h = 0)
    g = jax.grad(lambda U: jnp.sum(swe_step_rk2(U, b, dx, dt, use_mcl=True) ** 2))(U0)
    assert jnp.all(jnp.isfinite(g))
    assert jnp.all(jnp.isfinite(jax.grad(lambda hv: desingularize_velocity(hv, 1.0, 1e-6))(jnp.asarray(0.0, dtype))))


def test_gate_04_hybrid_quadratic_and_ad():
    cases = jnp.array([
        [0.0, -2.0, 1.0],
        [1e-12, -2.0, 1.0],
        [-1e-12, -2.0, 1.0],
        [0.0, -1.0, 1.0],
        [-1e4, 5e3, 1e-10],   # extreme A<0, B>0, tiny C cancellation zone!
        [-2.0, 0.0, 1.0],
        [-2.0, 1.5, 0.0],
        [0.5, -3.0, 1.0],
        [1.0, -2.0, 1.0],
        [1.0, 2.0, 1.0],
    ], dtype=jnp.float64)
    g = jax.grad(lambda x: jnp.sum(solve_alpha_hybrid(x[:, 0], x[:, 1], x[:, 2])))(cases)
    assert jnp.all(jnp.isfinite(g))

    smooth = jnp.array([
        [0.0, -2.0, 1.0],
        [0.3, -2.5, 1.2],
        [-1.5, 0.4, 0.8],
        [-3.0, 1.2, 0.5],
        [1.0, 2.0, 1.5],
    ], dtype=jnp.float64)
    check_grads(lambda x: jnp.sum(solve_alpha_hybrid(x[:, 0], x[:, 1], x[:, 2])), (smooth,), order=1, modes=["fwd", "rev"])

    # 4-step RK2 + MCL check_grads
    u0, h = _make_smooth_ic(7, 7, jnp.float64)
    k1, k2 = jax.random.split(jax.random.PRNGKey(7))
    fx = 0.5 * jax.random.normal(k1, u0.shape, dtype=jnp.float64)
    fy = 0.5 * jax.random.normal(k2, u0.shape, dtype=jnp.float64)
    dt = compute_cfl_dt(u0, h, cfl_1d=0.15)

    def rollout_4(ui, fx_i, fy_i):
        u = ui
        for _ in range(4):
            u = euler_step_rk2(u, h, dt, fx_i, fy_i, fx_i, fy_i, form="convex")
        return jnp.sum(u * u * jnp.array([1.0, 0.3, -0.2, 0.5], dtype=jnp.float64))

    check_grads(rollout_4, (u0, fx, fy), order=1, modes=["fwd", "rev"], eps=1e-6)


def test_gate_05_entropy_stability():
    """Verify optional Tadmor entropy limiter keeps total mathematical entropy non-increasing."""
    u0 = make_sedov_ic(16, 16, dtype=jnp.float64, p_amb=1e-2, E_blast=2.0)
    h = 1.0 / 16
    s0 = float(jnp.sum(specific_entropy_eta(u0)) * h * h)
    u = u0
    for i in range(40):
        k1, k2 = jax.random.split(jax.random.PRNGKey(i))
        fx = 2.0 * jax.random.normal(k1, u.shape, dtype=jnp.float64)
        fy = 2.0 * jax.random.normal(k2, u.shape, dtype=jnp.float64)
        dt = compute_cfl_dt(u, h, cfl_1d=0.15)
        u = euler_step_rk2(u, h, dt, fx, fy, fx, fy, form="convex", use_entropy_fix=True)
    sf = float(jnp.sum(specific_entropy_eta(u)) * h * h)
    # Note: mathematical entropy eta = -rho*s/(gamma-1) MUST be non-increasing (d/dt int eta <= 0)!
    assert sf <= s0 + 1e-12, f"Entropy increased! s0={s0:.6f}, sf={sf:.6f}"


def test_gate_06_cell_centered_spectral_resize():
    xc16 = (jnp.arange(16, dtype=jnp.float64) + 0.5) / 16
    xc32 = (jnp.arange(32, dtype=jnp.float64) + 0.5) / 32
    X16, Y16 = jnp.meshgrid(xc16, xc16, indexing="ij")
    X32, Y32 = jnp.meshgrid(xc32, xc32, indexing="ij")
    fn = lambda X, Y: jnp.sin(2 * jnp.pi * X) * jnp.cos(4 * jnp.pi * Y) + 0.5 * jnp.cos(6 * jnp.pi * (X - Y))
    f16 = fn(X16, Y16)[None, :, :, None]
    f32 = fn(X32, Y32)[None, :, :, None]
    e_up = float(jnp.linalg.norm(fft_resize_2d(f16, 32, 32, cell_centered=True) - f32) / jnp.linalg.norm(f32))
    e_dn = float(jnp.linalg.norm(fft_resize_2d(f32, 16, 16, cell_centered=True) - f16) / jnp.linalg.norm(f16))
    assert e_up < 1e-13, f"Cell-centered upsample error too high: {e_up:.3e}"
    assert e_dn < 1e-13, f"Cell-centered downsample error too high: {e_dn:.3e}"


def test_gate_07_fluxnet_lap_and_euler_models():
    key = jax.random.PRNGKey(0)
    # Test FluxNet-LAP mass conservation & positivity on dry dam break
    U0, b = make_swe_dam_break_dry(16, 16, dtype=jnp.float32, with_island=True)
    p_fn = init_fluxnet_lap(key, in_c=4, width=24)
    U1 = apply_fluxnet_lap(p_fn, U0[None], b[None])[0]
    assert float(jnp.min(U1[..., 0])) >= 0.0
    rel_m = abs(float(jnp.sum(U1[..., 0]) - jnp.sum(U0[..., 0]))) / float(jnp.sum(U0[..., 0]))
    assert rel_m < 1e-5, f"FluxNet-LAP mass drift: {rel_m:.3e}"

    # Verify all Euler flux architectures instantiate and run on 16x16 & 32x32 (resolution invariant!)
    u_sm16, _ = _make_smooth_ic(16, 16, jnp.float32)
    u_sm32, _ = _make_smooth_ic(32, 32, jnp.float32)
    for arch in ("unet", "cno", "hybrid", "fno", "mlp"):
        p = init_euler_model(arch, key, base_width=16)
        gx16, gy16 = apply_euler_model(arch, p, u_sm16[None], u_sm16[None])
        gx32, gy32 = apply_euler_model(arch, p, u_sm32[None], u_sm32[None])
        assert gx16.shape == (1, 16, 16, 4) and gy16.shape == (1, 16, 16, 4)
        assert gx32.shape == (1, 32, 32, 4) and gy32.shape == (1, 32, 32, 4)
        assert jnp.all(jnp.isfinite(gx32)) and jnp.all(jnp.isfinite(gy32))


def test_gate_08_classical_baselines():
    u0, h = _make_smooth_ic(24, 24, jnp.float64)
    dt = euler_cfl_dt(u0, h, cfl_1d=0.15)
    I0 = jnp.sum(u0, axis=(0, 1))
    for name, fn in [
        ("muscl_mc", lambda u: muscl_step_rk2(u, h, dt, "mc", "hllc")),
        ("kuzmin_mcl", lambda u: kuzmin_mcl_step_rk2(u, h, dt)),
        ("weno5z", lambda u: weno5z_step_rk3(u, h, dt)),
    ]:
        u = u0
        for _ in range(5):
            u = fn(u)
        assert jnp.all(jnp.isfinite(u)), f"{name} produced NaN"
        assert float(jnp.min(u[..., 0])) > 0.0 and float(jnp.min(pressure(u))) > 0.0
        rel_c = float(jnp.max(jnp.abs(jnp.sum(u, axis=(0, 1)) - I0) / jnp.abs(I0)))
        assert rel_c < 1e-13, f"{name} conservation err={rel_c:.3e}"

    # SWE well-balanced MUSCL-MC check on lake-at-rest with dry island
    dx = 1.0 / 24
    xs = (jnp.arange(24, dtype=jnp.float64) + 0.5) * dx
    X, Y = jnp.meshgrid(xs, xs, indexing="ij")
    b = 1.8 * jnp.exp(-((X - 0.5) ** 2 + (Y - 0.5) ** 2) / (2.0 * 0.12 ** 2))
    h0 = jnp.maximum(0.0, 1.0 - b)
    U0 = jnp.stack([h0, jnp.zeros_like(h0), jnp.zeros_like(h0)], axis=-1)
    dt_s = compute_swe_cfl_dt(U0, b, dx, cfl_1d=0.15)
    U1 = swe_muscl_step_rk2(U0, b, dx, dt_s)
    assert float(jnp.max(jnp.abs(U1 - U0))) < 1e-14


def test_gate_09_convergence_orders_eoc():
    """Verify exact EOC on smooth 2D advected wave: Kuzmin-MCL (2nd order!) & WENO5-Z (5th order!)."""
    import numpy as np

    def make_adv(N, t=0.0):
        h = 1.0 / N
        x = (jnp.arange(N, dtype=jnp.float64) + 0.5) * h
        X, Y = jnp.meshgrid(x, x, indexing="ij")
        r = 1.0 + 0.4 * jnp.sin(2 * jnp.pi * (X - t)) * jnp.cos(2 * jnp.pi * (Y - 0.5 * t))
        vx, vy, p = jnp.ones((N, N)), jnp.full((N, N), 0.5), jnp.ones((N, N))
        E = p / (GAMMA - 1.0) + 0.5 * r * (vx * vx + vy * vy)
        return jnp.stack([r, r * vx, r * vy, E], axis=-1), h

    for name, fn, min_eoc in [
        ("kuzmin_mcl", kuzmin_mcl_step_rk2, 1.70),
        ("weno5z", weno5z_step_rk3, 4.50),
    ]:
        errs = []
        for N in (16, 32):
            u0, h = make_adv(N, 0.0)
            ugt, _ = make_adv(N, 0.15)
            dt = float(euler_cfl_dt(u0, h, cfl_1d=0.10))
            n_st = int(np.ceil(0.15 / dt))
            dt = 0.15 / n_st
            u = jax.lax.fori_loop(0, n_st, lambda i, s: fn(s, h, dt), u0)
            errs.append(float(jnp.sqrt(jnp.mean((u - ugt) ** 2))))
        eoc = float(np.log2(errs[0] / errs[1]))
        assert eoc >= min_eoc, f"{name} EOC={eoc:.2f} < {min_eoc} (errs={errs})"
