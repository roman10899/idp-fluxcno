"""Metrics, spectral diagnostics, and entropy checks for IDP-FluxCNO."""

from __future__ import annotations

from typing import Tuple

import jax
import jax.numpy as jnp

from .euler import GAMMA, pressure, specific_entropy_eta


def relative_l2_error(pred: jax.Array, target: jax.Array, eps: float = 1e-8) -> jax.Array:
    diff = jnp.sqrt(jnp.sum((pred - target) ** 2, axis=(-3, -2, -1)) + eps * eps)
    denom = jnp.sqrt(jnp.sum(target ** 2, axis=(-3, -2, -1)) + eps * eps)
    return jnp.mean(diff / denom)


def grad_l1_loss(pred: jax.Array, target: jax.Array) -> jax.Array:
    dx_p = pred - jnp.roll(pred, 1, axis=-3)
    dx_t = target - jnp.roll(target, 1, axis=-3)
    dy_p = pred - jnp.roll(pred, 1, axis=-2)
    dy_t = target - jnp.roll(target, 1, axis=-2)
    return 0.5 * (jnp.mean(jnp.abs(dx_p - dx_t)) + jnp.mean(jnp.abs(dy_p - dy_t)))


def max_conservation_error(traj: jax.Array) -> float:
    I0 = jnp.sum(traj[0], axis=(0, 1))
    It = jnp.sum(traj, axis=(1, 2))
    denom = jnp.maximum(jnp.abs(I0), 1.0)
    return float(jnp.max(jnp.abs(It - I0[None]) / denom[None]))


def min_rho_and_p(u: jax.Array, gamma: float = GAMMA) -> Tuple[float, float]:
    return float(jnp.min(u[..., 0])), float(jnp.min(pressure(u, gamma=gamma)))


def total_entropy(u: jax.Array, gamma: float = GAMMA) -> float:
    h = 1.0 / u.shape[0]
    return float(jnp.sum(specific_entropy_eta(u, gamma=gamma)) * h * h)


def high_freq_energy_ratio(
    pred: jax.Array, target: jax.Array, cutoff_frac: float = 0.5
) -> float:
    H, W = pred.shape[-3], pred.shape[-2]
    k_nyq = 0.5 * min(H, W)
    ky = jnp.fft.fftfreq(H, d=1.0 / H)
    kx = jnp.fft.fftfreq(W, d=1.0 / W)
    k_rad = jnp.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
    hf_mask = (k_rad > cutoff_frac * k_nyq).astype(jnp.float32)
    F_p = jnp.fft.fft2(pred.astype(jnp.float32), axes=(-3, -2))
    F_t = jnp.fft.fft2(target.astype(jnp.float32), axes=(-3, -2))
    E_p = jnp.sum((jnp.abs(F_p) ** 2) * hf_mask[..., None])
    E_t = jnp.sum((jnp.abs(F_t) ** 2) * hf_mask[..., None])
    return float(E_p / jnp.maximum(E_t, 1e-12))


def radial_kinetic_energy_spectrum(u: jax.Array, n_bins: int | None = None):
    """Compute isotropic 2D radial kinetic energy spectrum E(k) for Euler state (H, W, 4)."""
    H, W = u.shape[0], u.shape[1]
    rho = jnp.maximum(u[..., 0].astype(jnp.float32), 1e-7)
    vx = u[..., 1].astype(jnp.float32) / rho
    vy = u[..., 2].astype(jnp.float32) / rho
    Fx = jnp.fft.fft2(vx) / (H * W)
    Fy = jnp.fft.fft2(vy) / (H * W)
    ke = 0.5 * (jnp.abs(Fx) ** 2 + jnp.abs(Fy) ** 2)
    ky = jnp.fft.fftfreq(H, d=1.0 / H)
    kx = jnp.fft.fftfreq(W, d=1.0 / W)
    k_rad = jnp.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
    k_max = int(min(H, W) // 2)
    if n_bins is None:
        n_bins = k_max
    k_idx = jnp.clip(jnp.round(k_rad).astype(jnp.int32), 0, n_bins)
    ks = list(range(1, n_bins + 1))
    ek = [float(jnp.sum(ke * (k_idx == k))) for k in ks]
    return ks, ek
