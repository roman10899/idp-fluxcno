"""Anti-aliased spectral building blocks for CNO on periodic cell-centered FVM grids.

Provides:
  - Cell-centered phase-aligned FFT resize (eliminates the 0.25-cell shift mismatch
    between node-centered FFT zero-padding and FVM cell centers x_i = (i + 0.5)/N).
  - Unshifted node-centered FFT resize (for controlled comparison / ablation).
  - Smooth cosine/Tukey radial low-pass filter (optional CROP fixed-bandwidth cap).
  - Genuine anti-aliased activation: 2x FFT upsample -> GELU -> LPF -> 2x FFT downsample.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def lowpass_mask(
    h: int,
    w: int,
    dtype: jnp.dtype,
    taper_start: float = 0.80,
    max_mode: int | None = None,
) -> jax.Array:
    """Smooth radial cosine low-pass mask on rfft2 grid (h, w//2 + 1).

    If `max_mode` is set, enforces a resolution-independent physical frequency cutoff
    (CROP-style band-limiting, Gao et al. ICLR 2025) so DME does not grow at finer grids.
    """
    ky = jnp.fft.fftfreq(h, d=1.0 / h).astype(dtype)
    kx = jnp.fft.rfftfreq(w, d=1.0 / w).astype(dtype)
    if max_mode is None:
        ry = jnp.abs(ky) / (0.5 * h)
        rx = jnp.abs(kx) / (0.5 * w)
    else:
        ry = jnp.abs(ky) / float(max_mode)
        rx = jnp.abs(kx) / float(max_mode)
    r = jnp.maximum(ry[:, None], rx[None, :])
    t = jnp.clip((r - taper_start) / (1.0 - taper_start), 0.0, 1.0)
    mask = 0.5 * (1.0 + jnp.cos(jnp.pi * t))
    return mask[None, :, :, None]


def fft_resize_2d(
    x: jax.Array,
    out_h: int,
    out_w: int,
    apply_lowpass: bool = False,
    cell_centered: bool = True,
    max_mode: int | None = None,
) -> jax.Array:
    """Band-limited 2D spectral upsampling/downsampling on periodic NHWC grids.

    When `cell_centered=True` (default for FVM), applies exact Fourier phase shift
    delta_N = 0.5/in_N - 0.5/out_N so cell centers x_i = (i + 0.5)/N align identically
    across resolutions (eliminating sub-cell shift DME in CNO!).
    """
    _, h, w, _ = x.shape
    dtype = x.dtype
    if h == out_h and w == out_w:
        if not apply_lowpass:
            return x
        X = jnp.fft.rfft2(x, axes=(1, 2))
        X = X * lowpass_mask(h, w, dtype, max_mode=max_mode)
        return jnp.fft.irfft2(X, s=(h, w), axes=(1, 2))

    X = jnp.fft.rfft2(x, axes=(1, 2))
    scale = (out_h * out_w) / float(h * w)
    shift_y = (0.5 / h - 0.5 / out_h) if cell_centered else 0.0
    shift_x = (0.5 / w - 0.5 / out_w) if cell_centered else 0.0

    if out_h >= h and out_w >= w:
        Y = jnp.zeros((x.shape[0], out_h, out_w // 2 + 1, x.shape[3]), dtype=X.dtype)
        nh = h // 2
        nw = w // 2 + 1
        Y = Y.at[:, :nh, :nw, :].set(X[:, :nh, :nw, :])
        if nh > 1:
            Y = Y.at[:, -(nh - 1) :, :nw, :].set(X[:, -(nh - 1) :, :nw, :])
        if out_h > h:
            nyq_h = 0.5 * X[:, nh, :nw, :]
            Y = Y.at[:, nh, :nw, :].set(nyq_h)
            Y = Y.at[:, out_h - nh, :nw, :].set(nyq_h)
        else:
            Y = Y.at[:, nh, :nw, :].set(X[:, nh, :nw, :])
        if out_w > w:
            Y = Y.at[:, :, nw - 1, :].set(0.5 * Y[:, :, nw - 1, :])
        if cell_centered:
            ky_out = jnp.fft.fftfreq(out_h, d=1.0 / out_h).astype(dtype)
            kx_out = jnp.fft.rfftfreq(out_w, d=1.0 / out_w).astype(dtype)
            # Zero-out exact output Nyquist phase ambiguity (input modes < out_N/2 anyway)
            ph = jnp.exp(-2j * jnp.pi * (ky_out[:, None] * shift_y + kx_out[None, :] * shift_x))
            Y = Y * ph[None, :, :, None]
        if apply_lowpass:
            Y = Y * lowpass_mask(out_h, out_w, dtype, max_mode=max_mode)
        return jnp.fft.irfft2(Y * scale, s=(out_h, out_w), axes=(1, 2))
    else:
        if cell_centered:
            ky_in = jnp.fft.fftfreq(h, d=1.0 / h).astype(dtype)
            kx_in = jnp.fft.rfftfreq(w, d=1.0 / w).astype(dtype)
            ph = jnp.exp(-2j * jnp.pi * (ky_in[:, None] * shift_y + kx_in[None, :] * shift_x))
            X = X * ph[None, :, :, None]
        nh = out_h // 2
        nw = out_w // 2 + 1
        Y = jnp.zeros((x.shape[0], out_h, nw, x.shape[3]), dtype=X.dtype)
        Y = Y.at[:, :nh, :nw, :].set(X[:, :nh, :nw, :])
        if nh > 1:
            Y = Y.at[:, -(nh - 1) :, :nw, :].set(X[:, -(nh - 1) :, :nw, :])
        nyq_row = (X[:, nh, :nw, :] + X[:, h - nh, :nw, :]) if out_h < h else X[:, nh, :nw, :]
        Y = Y.at[:, nh, :nw, :].set(nyq_row)
        if out_w < w:
            Y = Y.at[:, :, nw - 1, :].set(2.0 * Y[:, :, nw - 1, :])
        if apply_lowpass:
            Y = Y * lowpass_mask(out_h, out_w, dtype, max_mode=max_mode)
        return jnp.fft.irfft2(Y * scale, s=(out_h, out_w), axes=(1, 2))


def spectral_aa_activation(
    x: jax.Array, cell_centered: bool = True, max_mode: int | None = None
) -> jax.Array:
    """Anti-aliased activation: 2x FFT upsample -> GELU -> LPF -> 2x FFT downsample."""
    _, h, w, _ = x.shape
    x_up = fft_resize_2d(x, 2 * h, 2 * w, apply_lowpass=False, cell_centered=cell_centered)
    y_up = jax.nn.gelu(x_up)
    return fft_resize_2d(
        y_up, h, w, apply_lowpass=True, cell_centered=cell_centered, max_mode=max_mode
    )


def bilinear_resize_periodic(x: jax.Array, out_h: int, out_w: int) -> jax.Array:
    """Cell-centered periodic bilinear 2x upsample / box-avg 2x downsample for U-Net baseline."""
    _, h, w, _ = x.shape
    if out_h == 2 * h and out_w == 2 * w:
        x_p = jnp.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="wrap")
        xh_0 = 0.75 * x_p[:, :, 1:-1, :] + 0.25 * x_p[:, :, :-2, :]
        xh_1 = 0.75 * x_p[:, :, 1:-1, :] + 0.25 * x_p[:, :, 2:, :]
        xh = jnp.stack([xh_0, xh_1], axis=3).reshape(x.shape[0], h + 2, 2 * w, x.shape[3])
        xv_0 = 0.75 * xh[:, 1:-1, :, :] + 0.25 * xh[:, :-2, :, :]
        xv_1 = 0.75 * xh[:, 1:-1, :, :] + 0.25 * xh[:, 2:, :, :]
        return jnp.stack([xv_0, xv_1], axis=2).reshape(x.shape[0], 2 * h, 2 * w, x.shape[3])
    elif h == 2 * out_h and w == 2 * out_w:
        return x.reshape(x.shape[0], out_h, 2, out_w, 2, x.shape[3]).mean(axis=(2, 4))
    return jax.image.resize(x, (x.shape[0], out_h, out_w, x.shape[3]), method="bilinear")
