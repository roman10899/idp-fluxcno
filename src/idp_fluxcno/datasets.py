"""Benchmark dataset generators for 2D Euler & 2D SWE (strictly conservative coarsening)."""

from __future__ import annotations

from typing import Dict

import jax
import jax.numpy as jnp

from .baselines import euler_cfl_dt, muscl_step_rk2, weno5z_step_rk3
from .euler import GAMMA
from .swe import GRAVITY, compute_swe_cfl_dt, swe_step_rk2


def _prim_to_cons(rho, vx, vy, p, gamma: float = GAMMA):
    E = p / (gamma - 1.0) + 0.5 * rho * (vx * vx + vy * vy)
    return jnp.stack([rho, rho * vx, rho * vy, E], axis=-1)


def make_periodic_riemann_ic(key: jax.Array, nx: int, ny: int, dtype=jnp.float32) -> jax.Array:
    """Strictly periodic 4-quadrant 2D Riemann problem on [0, 1]^2."""
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    xs = (jnp.arange(nx, dtype=dtype) + 0.5) / nx
    ys = (jnp.arange(ny, dtype=dtype) + 0.5) / ny
    X, Y = jnp.meshgrid(xs, ys, indexing="ij")
    shift = jax.random.uniform(k5, (2,), dtype=dtype, minval=-0.08, maxval=0.08)
    Xs, Ys = (X + shift[0]) % 1.0, (Y + shift[1]) % 1.0
    in_x = (Xs >= 0.25) & (Xs < 0.75)
    in_y = (Ys >= 0.25) & (Ys < 0.75)
    q_idx = in_x.astype(jnp.int32) + 2 * in_y.astype(jnp.int32)
    rho = jax.random.uniform(k1, (4,), dtype=dtype, minval=0.35, maxval=2.0)[q_idx]
    p = jax.random.uniform(k2, (4,), dtype=dtype, minval=0.15, maxval=2.0)[q_idx]
    vx = jax.random.uniform(k3, (4,), dtype=dtype, minval=-1.0, maxval=1.0)[q_idx]
    vy = jax.random.uniform(k4, (4,), dtype=dtype, minval=-1.0, maxval=1.0)[q_idx]
    return _prim_to_cons(rho, vx, vy, p)


def make_shock_vortex_ic(key: jax.Array, nx: int, ny: int, dtype=jnp.float32) -> jax.Array:
    """Periodic random shock-vortex field with sharp tanh gradients."""
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    xs = (jnp.arange(nx, dtype=dtype) + 0.5) / nx
    ys = (jnp.arange(ny, dtype=dtype) + 0.5) / ny
    X, Y = jnp.meshgrid(xs, ys, indexing="ij")
    modes = jnp.arange(1, 4, dtype=dtype)
    mx, my = jnp.meshgrid(modes, modes, indexing="ij")
    mx, my = mx.reshape(-1), my.reshape(-1)
    decay = 1.0 / (mx * mx + my * my)

    def _rf(sk, s=2.5):
        ka, kb = jax.random.split(sk)
        a = jax.random.normal(ka, mx.shape, dtype=dtype) * decay
        b = jax.random.normal(kb, mx.shape, dtype=dtype) * decay
        ph = 2.0 * jnp.pi * (mx[:, None, None] * X[None] + my[:, None, None] * Y[None])
        f = jnp.sum(a[:, None, None] * jnp.cos(ph) + b[:, None, None] * jnp.sin(ph), axis=0)
        return jnp.tanh(s * f / (jnp.std(f) + 1e-6))

    f_rho, f_p = _rf(k1, 2.5), _rf(k2, 2.5)
    psi, phi = _rf(k3, 1.5), _rf(k4, 1.5)
    vx = 0.25 * (jnp.roll(psi, -1, 1) - jnp.roll(psi, 1, 1)) * (0.5 * nx) / (jnp.std((jnp.roll(psi, -1, 1) - jnp.roll(psi, 1, 1)) * (0.5 * nx)) + 1e-5)
    vy = -0.25 * (jnp.roll(psi, -1, 0) - jnp.roll(psi, 1, 0)) * (0.5 * nx) / (jnp.std((jnp.roll(psi, -1, 0) - jnp.roll(psi, 1, 0)) * (0.5 * nx)) + 1e-5)
    dpx = (jnp.roll(phi, -1, 0) - jnp.roll(phi, 1, 0)) * (0.5 * nx)
    dpy = (jnp.roll(phi, -1, 1) - jnp.roll(phi, 1, 1)) * (0.5 * nx)
    vx = vx + 0.35 * dpx / (jnp.std(dpx) + 1e-5)
    vy = vy + 0.35 * dpy / (jnp.std(dpy) + 1e-5)
    drift = jax.random.uniform(k5, (2,), dtype=dtype, minval=-0.4, maxval=0.4)
    return _prim_to_cons(1.0 + 0.65 * f_rho, jnp.clip(vx + drift[0], -1.8, 1.8), jnp.clip(vy + drift[1], -1.8, 1.8), 1.0 + 0.75 * f_p)


def make_kelvin_helmholtz_ic(key: jax.Array, nx: int, ny: int, dtype=jnp.float32) -> jax.Array:
    """Periodic 2D Kelvin-Helmholtz shear layer instability (PDEGym CE-KH style)."""
    k1, k2 = jax.random.split(key)
    xs = (jnp.arange(nx, dtype=dtype) + 0.5) / nx
    ys = (jnp.arange(ny, dtype=dtype) + 0.5) / ny
    X, Y = jnp.meshgrid(xs, ys, indexing="ij")
    band = (Y >= 0.25) & (Y < 0.75)
    rho = jnp.where(band, 2.0, 1.0).astype(dtype)
    vx = jnp.where(band, -0.5, 0.5).astype(dtype)
    phase = jax.random.uniform(k1, (1,), dtype=dtype, minval=0.0, maxval=2.0 * jnp.pi)
    amp = jax.random.uniform(k2, (1,), dtype=dtype, minval=0.02, maxval=0.06)
    vy = amp * jnp.sin(4.0 * jnp.pi * X + phase)
    p = jnp.full((nx, ny), 2.5, dtype=dtype)
    return _prim_to_cons(rho, vx, vy, p)


def make_sedov_ic(nx: int, ny: int, dtype=jnp.float32, p_amb: float = 1e-4, E_blast: float = 5.0) -> jax.Array:
    """Extreme OOD 2D Sedov blast wave on periodic [0, 1]^2."""
    h = 1.0 / nx
    xs = (jnp.arange(nx, dtype=dtype) + 0.5) * h
    ys = (jnp.arange(ny, dtype=dtype) + 0.5) * h
    X, Y = jnp.meshgrid(xs, ys, indexing="ij")
    r2 = (X - 0.5) ** 2 + (Y - 0.5) ** 2
    rho = jnp.ones((nx, ny), dtype=dtype)
    z = jnp.zeros((nx, ny), dtype=dtype)
    spike = (E_blast / (h * h)) * jnp.exp(-r2 / (2.0 * (1.5 * h) ** 2))
    spike = spike / (jnp.sum(spike) * h * h) * E_blast
    p = jnp.full((nx, ny), p_amb, dtype=dtype) + (GAMMA - 1.0) * spike
    return _prim_to_cons(rho, z, z, p)


def make_swe_dam_break_dry(nx: int, ny: int, dtype=jnp.float32, with_island: bool = True):
    """2D circular dam break over dry bed with optional protruding dry island."""
    dx = 1.0 / nx
    xs = (jnp.arange(nx, dtype=dtype) + 0.5) * dx
    ys = (jnp.arange(ny, dtype=dtype) + 0.5) * dx
    X, Y = jnp.meshgrid(xs, ys, indexing="ij")
    if with_island:
        b = (0.45 * jnp.exp(-((X - 0.68) ** 2 + (Y - 0.5) ** 2) / (2.0 * 0.08 ** 2))).astype(dtype)
    else:
        b = jnp.zeros((nx, ny), dtype=dtype)
    r = jnp.sqrt((X - 0.30) ** 2 + (Y - 0.5) ** 2)
    h = jnp.where(r < 0.18, jnp.maximum(1.2 - b, 0.0), 0.0).astype(dtype)
    z = jnp.zeros_like(h)
    return jnp.stack([h, z, z], axis=-1), b


def make_swe_random_wave_ic(key: jax.Array, nx: int, ny: int, dtype=jnp.float32):
    """2D SWE over variable bathymetry with wet-to-dry shores & wave packet."""
    k1, k2, k3, k4 = jax.random.split(key, 4)
    dx = 1.0 / nx
    xs = (jnp.arange(nx, dtype=dtype) + 0.5) * dx
    ys = (jnp.arange(ny, dtype=dtype) + 0.5) * dx
    X, Y = jnp.meshgrid(xs, ys, indexing="ij")
    bx, by = jax.random.uniform(k1, (2,), dtype=dtype, minval=0.25, maxval=0.75)
    bh = jax.random.uniform(k2, (), dtype=dtype, minval=0.35, maxval=0.95)
    b = bh * jnp.exp(-((X - bx) ** 2 + (Y - by) ** 2) / (2.0 * 0.13 ** 2))
    # Localized water column perturbation (creating waves + drying/flooding shores)
    wx, wy = jax.random.uniform(k3, (2,), dtype=dtype, minval=0.15, maxval=0.85)
    wa = jax.random.uniform(k4, (), dtype=dtype, minval=0.25, maxval=0.85)
    eta = 0.55 + wa * jnp.exp(-((X - wx) ** 2 + (Y - wy) ** 2) / (2.0 * 0.10 ** 2))
    h = jnp.maximum(0.0, eta - b)
    z = jnp.zeros_like(h)
    return jnp.stack([h, z, z], axis=-1), b


def coarsen_conservative(u: jax.Array, factor: int) -> jax.Array:
    if factor == 1:
        return u
    *lead, H, W, C = u.shape
    return u.reshape(*lead, H // factor, factor, W // factor, factor, C).mean(axis=(-4, -2))


def simulate_euler_gt(
    u0: jax.Array, T: float = 0.12, n_snapshots: int = 32, cfl_1d: float = 0.20,
    solver: str = "weno5",
) -> jax.Array:
    """JIT-compiled reference 2D Euler integrator (WENO5-Z or MUSCL-MC)."""
    h = 1.0 / u0.shape[0]
    dt_snap = T / n_snapshots
    eps_t = jnp.asarray(1e-12 if u0.dtype == jnp.float64 else 1e-7, dtype=u0.dtype)

    @jax.jit
    def _run(u_init):
        def _interval(u_start, _):
            def cond(c): return c[1] < dt_snap - eps_t
            def body(c):
                u, t = c
                dt_cfl = euler_cfl_dt(u, h, cfl_1d=cfl_1d)
                dt = jnp.minimum(dt_cfl, dt_snap - t)
                un = weno5z_step_rk3(u, h, dt) if solver == "weno5" else muscl_step_rk2(u, h, dt)
                return un, t + dt
            ue, _ = jax.lax.while_loop(cond, body, (u_start, jnp.asarray(0.0, dtype=u_init.dtype)))
            return ue, ue
        _, snaps = jax.lax.scan(_interval, u_init, None, length=n_snapshots)
        return jnp.concatenate([u_init[None], snaps], axis=0)

    return _run(u0)


def simulate_swe_gt(
    U0: jax.Array, b: jax.Array, T: float = 0.20, n_snapshots: int = 20, cfl_1d: float = 0.20,
) -> jax.Array:
    """JIT-compiled reference 2D SWE integrator (well-balanced Audusse RK2)."""
    dx = 1.0 / U0.shape[0]
    dt_snap = T / n_snapshots
    eps_t = jnp.asarray(1e-12 if U0.dtype == jnp.float64 else 1e-7, dtype=U0.dtype)

    @jax.jit
    def _run(u_init, b_in):
        def _interval(u_start, _):
            def cond(c): return c[1] < dt_snap - eps_t
            def body(c):
                u, t = c
                dt_cfl = compute_swe_cfl_dt(u, b_in, dx, cfl_1d=cfl_1d)
                dt = jnp.minimum(dt_cfl, dt_snap - t)
                un = swe_step_rk2(u, b_in, dx, dt, use_mcl=False)
                return un, t + dt
            ue, _ = jax.lax.while_loop(cond, body, (u_start, jnp.asarray(0.0, dtype=u_init.dtype)))
            return ue, ue
        _, snaps = jax.lax.scan(_interval, u_init, None, length=n_snapshots)
        return jnp.concatenate([u_init[None], snaps], axis=0)

    return _run(U0, b)
