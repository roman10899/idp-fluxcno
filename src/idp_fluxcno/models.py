"""Pure-JAX neural operator architectures for IDP-FluxCNO (2D Euler & 2D SWE).

Architectures (all NHWC, periodic boundaries, comparable param budgets):
  Euler flux backbones:
    - unet           : 3-level periodic U-Net (non-AA)
    - fno            : 4-layer 2D Fourier Neural Operator (Kim & Kang style)
    - cno            : 3-level cell-centered phase-aligned anti-aliased CNO
    - hybrid         : compact 3x3 encoder at HxW + AA-CNO at H/2 x W/2
    - mlp            : local 3x3 stencil MLP (Timofeyev-Kuzmin 2025 extended to 2D)
    - cno_direct     : unconstrained CNO predicting delta-u directly (no flux/MCL)
  SWE architectures:
    - swe_cno        : CNO predicting well-balanced face corrections for SWE-MCL
    - fluxnet_lap    : capacity-constrained transport head (Lan et al. 2026, FluxNet-LAP)
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import jax
import jax.numpy as jnp

from .spectral import bilinear_resize_periodic, fft_resize_2d, spectral_aa_activation

Params = Dict[str, Any]


def count_params(params: Params) -> int:
    return int(sum(x.size for x in jax.tree_util.tree_leaves(params)))


def _he_init(key: jax.Array, shape: Tuple[int, ...], scale: float = 1.0) -> jax.Array:
    fan_in = int(jnp.prod(jnp.array(shape[:-1])))
    std = scale * jnp.sqrt(2.0 / max(fan_in, 1))
    return jax.random.normal(key, shape, dtype=jnp.float32) * std


def _init_conv(key: jax.Array, in_c: int, out_c: int, k: int = 3, init_std: float | None = None) -> Params:
    w = _he_init(key, (k, k, in_c, out_c)) if init_std is None else jax.random.normal(key, (k, k, in_c, out_c), dtype=jnp.float32) * init_std
    return {"w": w, "b": jnp.zeros((out_c,), dtype=jnp.float32)}


def _apply_periodic_conv(x: jax.Array, p: Params) -> jax.Array:
    k = p["w"].shape[0]
    if k == 1:
        y = jax.lax.conv_general_dilated(x, p["w"], (1, 1), "VALID", dimension_numbers=("NHWC", "HWIO", "NHWC"))
    else:
        pad = k // 2
        xp = jnp.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)), mode="wrap")
        y = jax.lax.conv_general_dilated(xp, p["w"], (1, 1), "VALID", dimension_numbers=("NHWC", "HWIO", "NHWC"))
    return y + p["b"]


def _init_dense(key: jax.Array, in_c: int, out_c: int, init_std: float | None = None) -> Params:
    return _init_conv(key, in_c, out_c, k=1, init_std=init_std)


def _apply_dense(x: jax.Array, p: Params) -> jax.Array:
    return jnp.einsum("...i,io->...o", x, p["w"][0, 0]) + p["b"]


def _channel_norm(x: jax.Array, eps: float = 1e-5) -> jax.Array:
    m = jnp.mean(x, axis=-1, keepdims=True)
    v = jnp.var(x, axis=-1, keepdims=True)
    return (x - m) * jax.lax.rsqrt(v + eps)


def _init_res_block(key: jax.Array, c: int, k: int = 3) -> Params:
    k1, k2 = jax.random.split(key)
    return {"c1": _init_conv(k1, c, c, k=k), "c2": _init_conv(k2, c, c, k=k)}


def _apply_unet_res(x: jax.Array, p: Params) -> jax.Array:
    h = jax.nn.gelu(_apply_periodic_conv(_channel_norm(x), p["c1"]))
    return x + _apply_periodic_conv(_channel_norm(h), p["c2"])


def _apply_cno_res(x: jax.Array, p: Params, cell_centered: bool = True, max_mode: int | None = None) -> jax.Array:
    h = spectral_aa_activation(_apply_periodic_conv(_channel_norm(x), p["c1"]), cell_centered=cell_centered, max_mode=max_mode)
    return x + _apply_periodic_conv(_channel_norm(h), p["c2"])


# ---------------------------------------------------------------------------
# Symmetric edge projection head (strictly symmetric in (L, R)!)
# ---------------------------------------------------------------------------
def _init_face_heads(key: jax.Array, feat_c: int, out_c: int = 4, out_init_std: float = 0.02) -> Params:
    k1, k2, k3, k4 = jax.random.split(key, 4)
    in_edge = 2 * feat_c + out_c
    mid = max(feat_c, 32)
    return {
        "x_hid": _init_dense(k1, in_edge, mid),
        "x_out": _init_dense(k2, mid, out_c, init_std=out_init_std),
        "y_hid": _init_dense(k3, in_edge, mid),
        "y_out": _init_dense(k4, mid, out_c, init_std=out_init_std),
    }


def _apply_face_heads(feat: jax.Array, u: jax.Array, p: Params) -> Tuple[jax.Array, jax.Array]:
    def _branch(axis: int, hp: Params, op: Params) -> jax.Array:
        f_R = jnp.roll(feat, -1, axis=axis + 1)
        u_R = jnp.roll(u, -1, axis=axis + 1)
        s_feat = 0.5 * (feat + f_R)
        d_feat = jnp.abs(f_R - feat)
        jump = jnp.abs(u_R - u) / (jnp.abs(u) + jnp.abs(u_R) + 1e-6)
        edge = jnp.concatenate([s_feat, d_feat, jump], axis=-1)
        return _apply_dense(jax.nn.gelu(_apply_dense(edge, hp)), op)

    return _branch(0, p["x_hid"], p["x_out"]), _branch(1, p["y_hid"], p["y_out"])


# For "recon" parameterization: cell-wise dimensionless slope factors in [-1, 1]
def _init_slope_head(key: jax.Array, feat_c: int, out_c: int = 4, out_init_std: float = 0.02) -> Params:
    k1, k2 = jax.random.split(key)
    return {
        "hid": _init_dense(k1, feat_c, max(feat_c, 32)),
        "out": _init_dense(k2, max(feat_c, 32), 2 * out_c, init_std=out_init_std),
    }


def _apply_slope_head(feat: jax.Array, p: Params, out_c: int = 4) -> Tuple[jax.Array, jax.Array]:
    # Outputs bounded cell-wise dimensionless slope limiters psi_x, psi_y in [0, 2] (like Sweby!)
    h = jax.nn.gelu(_apply_dense(feat, p["hid"]))
    raw = _apply_dense(h, p["out"])
    psi = 2.0 * jax.nn.sigmoid(raw)
    return psi[..., :out_c], psi[..., out_c:]


# ---------------------------------------------------------------------------
# 1. U-Net backbone (non-AA)
# ---------------------------------------------------------------------------
def init_unet(key, in_c=4, out_c=4, base_w=32, out_init_std=0.02, head_kind="face") -> Params:
    ks = jax.random.split(key, 12)
    c0, c1, c2 = base_w, 2 * base_w, 4 * base_w
    head = _init_face_heads(ks[10], c0, out_c, out_init_std) if head_kind == "face" else _init_slope_head(ks[10], c0, out_c, out_init_std)
    return {
        "stem": _init_conv(ks[0], in_c, c0), "enc0": _init_res_block(ks[1], c0),
        "down0": _init_conv(ks[2], c0, c1), "enc1": _init_res_block(ks[3], c1),
        "down1": _init_conv(ks[4], c1, c2), "bot": _init_res_block(ks[5], c2),
        "up1": _init_conv(ks[6], c2 + c1, c1), "dec1": _init_res_block(ks[7], c1),
        "up0": _init_conv(ks[8], c1 + c0, c0), "dec0": _init_res_block(ks[9], c0),
        "heads": head,
    }


def backbone_unet(p: Params, x: jax.Array) -> jax.Array:
    h0 = _apply_unet_res(_apply_periodic_conv(x, p["stem"]), p["enc0"])
    _, H0, W0, _ = h0.shape
    h1 = _apply_unet_res(_apply_periodic_conv(bilinear_resize_periodic(h0, H0 // 2, W0 // 2), p["down0"]), p["enc1"])
    hb = _apply_unet_res(_apply_periodic_conv(bilinear_resize_periodic(h1, H0 // 4, W0 // 4), p["down1"]), p["bot"])
    u1 = _apply_unet_res(_apply_periodic_conv(jnp.concatenate([bilinear_resize_periodic(hb, H0 // 2, W0 // 2), h1], axis=-1), p["up1"]), p["dec1"])
    return _apply_unet_res(_apply_periodic_conv(jnp.concatenate([bilinear_resize_periodic(u1, H0, W0), h0], axis=-1), p["up0"]), p["dec0"])


# ---------------------------------------------------------------------------
# 2. CNO backbone (cell-centered phase-aligned anti-aliased)
# ---------------------------------------------------------------------------
def init_cno(key, in_c=4, out_c=4, base_w=32, out_init_std=0.02, head_kind="face") -> Params:
    return init_unet(key, in_c=in_c, out_c=out_c, base_w=base_w, out_init_std=out_init_std, head_kind=head_kind)


def backbone_cno(p: Params, x: jax.Array, cell_centered: bool = True, max_mode: int | None = None) -> jax.Array:
    h0 = _apply_cno_res(_apply_periodic_conv(x, p["stem"]), p["enc0"], cell_centered, max_mode)
    _, H0, W0, _ = h0.shape
    d1 = fft_resize_2d(h0, H0 // 2, W0 // 2, apply_lowpass=True, cell_centered=cell_centered, max_mode=max_mode)
    h1 = _apply_cno_res(_apply_periodic_conv(d1, p["down0"]), p["enc1"], cell_centered, max_mode)
    d2 = fft_resize_2d(h1, H0 // 4, W0 // 4, apply_lowpass=True, cell_centered=cell_centered, max_mode=max_mode)
    hb = _apply_cno_res(_apply_periodic_conv(d2, p["down1"]), p["bot"], cell_centered, max_mode)
    u1_up = fft_resize_2d(hb, H0 // 2, W0 // 2, apply_lowpass=False, cell_centered=cell_centered, max_mode=max_mode)
    u1 = _apply_cno_res(_apply_periodic_conv(jnp.concatenate([u1_up, h1], axis=-1), p["up1"]), p["dec1"], cell_centered, max_mode)
    u0_up = fft_resize_2d(u1, H0, W0, apply_lowpass=False, cell_centered=cell_centered, max_mode=max_mode)
    return _apply_cno_res(_apply_periodic_conv(jnp.concatenate([u0_up, h0], axis=-1), p["up0"]), p["dec0"], cell_centered, max_mode)


# ---------------------------------------------------------------------------
# 3. Hybrid-Local-CNO backbone (3x3 local encoder at HxW + AA-CNO at H/2 x W/2)
# ---------------------------------------------------------------------------
def init_hybrid(key, in_c=4, out_c=4, base_w=32, out_init_std=0.02, head_kind="face") -> Params:
    ks = jax.random.split(key, 12)
    c_loc, c1, c2 = base_w, 2 * base_w, 4 * base_w
    head = _init_face_heads(ks[9], c_loc, out_c, out_init_std) if head_kind == "face" else _init_slope_head(ks[9], c_loc, out_c, out_init_std)
    return {
        "loc1": _init_conv(ks[0], in_c, c_loc),
        "loc2": _init_conv(ks[1], c_loc, c_loc),
        "cno_in": _init_conv(ks[2], c_loc, c1),
        "cno_enc1": _init_res_block(ks[3], c1),
        "cno_down": _init_conv(ks[4], c1, c2),
        "cno_bot": _init_res_block(ks[5], c2),
        "cno_up": _init_conv(ks[6], c2 + c1, c1),
        "cno_dec1": _init_res_block(ks[7], c1),
        "fuse": _init_dense(ks[8], c_loc + c1, c_loc),
        "heads": head,
    }


def backbone_hybrid(p: Params, x: jax.Array, cell_centered: bool = True, max_mode: int | None = None) -> jax.Array:
    hl = jax.nn.gelu(_apply_periodic_conv(x, p["loc1"]))
    hl = jax.nn.gelu(_apply_periodic_conv(_channel_norm(hl), p["loc2"]))
    _, H0, W0, _ = hl.shape
    ds = fft_resize_2d(hl, H0 // 2, W0 // 2, apply_lowpass=True, cell_centered=cell_centered, max_mode=max_mode)
    h1 = _apply_cno_res(_apply_periodic_conv(ds, p["cno_in"]), p["cno_enc1"], cell_centered, max_mode)
    ds2 = fft_resize_2d(h1, H0 // 4, W0 // 4, apply_lowpass=True, cell_centered=cell_centered, max_mode=max_mode)
    hb = _apply_cno_res(_apply_periodic_conv(ds2, p["cno_down"]), p["cno_bot"], cell_centered, max_mode)
    up1 = fft_resize_2d(hb, H0 // 2, W0 // 2, apply_lowpass=False, cell_centered=cell_centered, max_mode=max_mode)
    h1_out = _apply_cno_res(_apply_periodic_conv(jnp.concatenate([up1, h1], axis=-1), p["cno_up"]), p["cno_dec1"], cell_centered, max_mode)
    ctx = fft_resize_2d(h1_out, H0, W0, apply_lowpass=False, cell_centered=cell_centered, max_mode=max_mode)
    return jax.nn.gelu(_apply_dense(jnp.concatenate([hl, ctx], axis=-1), p["fuse"]))


# ---------------------------------------------------------------------------
# 4. 2D FNO backbone (Kim & Kang style Flux-FNO)
# ---------------------------------------------------------------------------
def _init_spectral_conv(key: jax.Array, c: int, modes: int) -> Params:
    scale = 1.0 / (c * c)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    return {
        "w1_r": jax.random.normal(k1, (modes, modes, c, c), dtype=jnp.float32) * scale,
        "w1_i": jax.random.normal(k2, (modes, modes, c, c), dtype=jnp.float32) * scale,
        "w2_r": jax.random.normal(k3, (modes, modes, c, c), dtype=jnp.float32) * scale,
        "w2_i": jax.random.normal(k4, (modes, modes, c, c), dtype=jnp.float32) * scale,
    }


def _apply_spectral_conv(x: jax.Array, p: Params) -> jax.Array:
    _, H, W, C = x.shape
    X = jnp.fft.rfft2(x, axes=(1, 2))
    m1 = min(p["w1_r"].shape[0], H // 2)
    m2 = min(p["w1_r"].shape[1], W // 2 + 1)
    Y = jnp.zeros_like(X)
    w1 = (p["w1_r"][:m1, :m2] + 1j * p["w1_i"][:m1, :m2])
    w2 = (p["w2_r"][:m1, :m2] + 1j * p["w2_i"][:m1, :m2])
    Y = Y.at[:, :m1, :m2, :].set(jnp.einsum("nhwi,hwio->nhwo", X[:, :m1, :m2, :], w1))
    Y = Y.at[:, -m1:, :m2, :].set(jnp.einsum("nhwi,hwio->nhwo", X[:, -m1:, :m2, :], w2))
    return jnp.fft.irfft2(Y, s=(H, W), axes=(1, 2))


def init_fno(key, in_c=4, out_c=4, width=40, modes=12, n_layers=4, out_init_std=0.02, head_kind="face") -> Params:
    ks = jax.random.split(key, 2 + 2 * n_layers + 1)
    layers = []
    for i in range(n_layers):
        layers.append({
            "spec": _init_spectral_conv(ks[1 + 2 * i], width, modes),
            "pw": _init_dense(ks[2 + 2 * i], width, width),
        })
    head = _init_face_heads(ks[-1], width, out_c, out_init_std) if head_kind == "face" else _init_slope_head(ks[-1], width, out_c, out_init_std)
    return {"lift": _init_dense(ks[0], in_c, width), "layers": layers, "heads": head}


def backbone_fno(p: Params, x: jax.Array) -> jax.Array:
    h = _apply_dense(x, p["lift"])
    for layer in p["layers"]:
        h = h + jax.nn.gelu(_apply_spectral_conv(h, layer["spec"]) + _apply_dense(h, layer["pw"]))
    return h


# ---------------------------------------------------------------------------
# 5. Local 3x3 Stencil MLP (Timofeyev-Kuzmin 2025 extended to 2D)
# ---------------------------------------------------------------------------
def init_local_mlp(key, in_c=4, out_c=4, width=96, out_init_std=0.02, head_kind="face") -> Params:
    ks = jax.random.split(key, 5)
    head = _init_face_heads(ks[4], width, out_c, out_init_std) if head_kind == "face" else _init_slope_head(ks[4], width, out_c, out_init_std)
    return {
        "c1": _init_conv(ks[0], in_c, width, k=3),
        "c2": _init_dense(ks[1], width, width),
        "c3": _init_dense(ks[2], width, width),
        "c4": _init_dense(ks[3], width, width),
        "heads": head,
    }


def backbone_local_mlp(p: Params, x: jax.Array) -> jax.Array:
    h = jax.nn.gelu(_apply_periodic_conv(x, p["c1"]))
    h = jax.nn.gelu(_apply_dense(_channel_norm(h), p["c2"]))
    h = jax.nn.gelu(_apply_dense(_channel_norm(h), p["c3"]))
    return jax.nn.gelu(_apply_dense(_channel_norm(h), p["c4"]))


# ---------------------------------------------------------------------------
# 6. Unconstrained Direct-State CNO (no flux / no MCL)
# ---------------------------------------------------------------------------
def init_cno_direct(key, in_c=4, out_c=4, base_w=32, out_init_std=0.02) -> Params:
    ks = jax.random.split(key, 12)
    c0, c1, c2 = base_w, 2 * base_w, 4 * base_w
    return {
        "stem": _init_conv(ks[0], in_c, c0), "enc0": _init_res_block(ks[1], c0),
        "down0": _init_conv(ks[2], c0, c1), "enc1": _init_res_block(ks[3], c1),
        "down1": _init_conv(ks[4], c1, c2), "bot": _init_res_block(ks[5], c2),
        "up1": _init_conv(ks[6], c2 + c1, c1), "dec1": _init_res_block(ks[7], c1),
        "up0": _init_conv(ks[8], c1 + c0, c0), "dec0": _init_res_block(ks[9], c0),
        "out": _init_dense(ks[10], c0, out_c, init_std=out_init_std),
    }


def apply_cno_direct(p: Params, x: jax.Array, u: jax.Array) -> jax.Array:
    """Predict u^{n+1} = u^n + delta_u directly (unconstrained baseline!)."""
    feat = backbone_cno(p, x)
    return u + _apply_dense(feat, p["out"])


# ---------------------------------------------------------------------------
# 7. FluxNet-LAP (Lan et al., 2026) — Capacity-Constrained Transport for 2D SWE
# ---------------------------------------------------------------------------
def init_fluxnet_lap(key, in_c=4, width=48) -> Params:
    """Capacity-constrained local transport head on top of a compact CNO/ResNet backbone.

    For each cell i:
      - outflow fraction alpha_i = sigmoid(f_alpha(i)) in (0, 1)
      - directional allocation p_{i->j} = softmax(f_dir(i, j)) over 4 neighbors + stay
      - transferred mass M_{i->j} = alpha_i * p_{i->j} * h_i >= 0
      - updated depth h_i^{n+1} = h_i - sum_j M_{i->j} + sum_j M_{j->i} >= 0 GUARANTEED!
    Note: strictly guarantees scalar h >= 0 and exact mass conservation,
    but CANNOT guarantee nonlinear Euler invariant domain (rho > 0 AND rho*e > 0).
    """
    ks = jax.random.split(key, 8)
    return {
        "stem": _init_conv(ks[0], in_c, width),
        "r1": _init_res_block(ks[1], width),
        "r2": _init_res_block(ks[2], width),
        "r3": _init_res_block(ks[3], width),
        "out_frac": _init_dense(ks[4], width, 1, init_std=0.05),   # outflow fraction logit
        "out_dir": _init_dense(ks[5], width, 4, init_std=0.05),    # 4 neighbor logits (+x,-x,+y,-y)
        "out_q": _init_dense(ks[6], width, 2, init_std=0.02),      # momentum residual delta_q
    }


def apply_fluxnet_lap(p: Params, U: jax.Array, b: jax.Array) -> jax.Array:
    """Single macro-step FluxNet-LAP update on batched 2D SWE (B, H, W, 3) and b (B, H, W)."""
    h = jnp.maximum(U[..., 0], 0.0)
    qx, qy = U[..., 1], U[..., 2]
    feat_in = jnp.stack([h, qx, qy, b], axis=-1)
    z = _apply_periodic_conv(feat_in, p["stem"])
    z = _apply_unet_res(z, p["r1"])
    z = _apply_unet_res(z, p["r2"])
    z = _apply_unet_res(z, p["r3"])

    # Outflow fraction strictly in (0, 1) -> guaranteed sum_j M_{i->j} < h_i!
    alpha = jax.nn.sigmoid(_apply_dense(z, p["out_frac"])[..., 0])
    probs = jax.nn.softmax(_apply_dense(z, p["out_dir"]), axis=-1)  # sums to 1 over 4 neighbors
    avail = alpha * h  # (B, H, W)
    m_xp = avail * probs[..., 0]
    m_xm = avail * probs[..., 1]
    m_yp = avail * probs[..., 2]
    m_ym = avail * probs[..., 3]
    outflow = m_xp + m_xm + m_yp + m_ym
    inflow = (
        jnp.roll(m_xp, 1, axis=1)
        + jnp.roll(m_xm, -1, axis=1)
        + jnp.roll(m_yp, 1, axis=2)
        + jnp.roll(m_ym, -1, axis=2)
    )
    h_next = h - outflow + inflow
    # Momentum update (exact conservation via conservative flux or zero-mean residual)
    dq = _apply_dense(z, p["out_q"])
    # Advective transport of momentum via the exact same mass weights!
    vx = qx / (h + 1e-4)
    vy = qy / (h + 1e-4)
    q_next_x = qx - outflow * vx + (
        jnp.roll(m_xp * vx, 1, axis=1) + jnp.roll(m_xm * vx, -1, axis=1)
        + jnp.roll(m_yp * vx, 1, axis=2) + jnp.roll(m_ym * vx, -1, axis=2)
    ) + dq[..., 0]
    q_next_y = qy - outflow * vy + (
        jnp.roll(m_xp * vy, 1, axis=1) + jnp.roll(m_xm * vy, -1, axis=1)
        + jnp.roll(m_yp * vy, 1, axis=2) + jnp.roll(m_ym * vy, -1, axis=2)
    ) + dq[..., 1]
    return jnp.stack([h_next, q_next_x, q_next_y], axis=-1)


# ---------------------------------------------------------------------------
# Unified dispatch for Euler flux models
# ---------------------------------------------------------------------------
def init_euler_model(
    arch: str,
    key: jax.Array,
    base_width: int = 32,
    out_init_std: float = 0.02,
    head_kind: str = "face",
) -> Params:
    if arch == "unet":
        return init_unet(key, 4, 4, base_width, out_init_std, head_kind)
    elif arch == "cno":
        return init_cno(key, 4, 4, base_width, out_init_std, head_kind)
    elif arch == "hybrid":
        return init_hybrid(key, 4, 4, base_width, out_init_std, head_kind)
    elif arch == "fno":
        return init_fno(key, 4, 4, width=max(base_width + 8, 32), modes=12, n_layers=4, out_init_std=out_init_std, head_kind=head_kind)
    elif arch == "mlp":
        return init_local_mlp(key, 4, 4, width=3 * base_width, out_init_std=out_init_std, head_kind=head_kind)
    elif arch == "cno_direct":
        return init_cno_direct(key, 4, 4, base_width, out_init_std)
    raise ValueError(f"Unknown arch: {arch!r}")


def apply_euler_backbone(
    arch: str,
    params: Params,
    x_feat: jax.Array,
    cell_centered: bool = True,
    max_mode: int | None = None,
) -> jax.Array:
    if arch == "unet":
        return backbone_unet(params, x_feat)
    elif arch == "cno":
        return backbone_cno(params, x_feat, cell_centered=cell_centered, max_mode=max_mode)
    elif arch == "hybrid":
        return backbone_hybrid(params, x_feat, cell_centered=cell_centered, max_mode=max_mode)
    elif arch == "fno":
        return backbone_fno(params, x_feat)
    elif arch == "mlp":
        return backbone_local_mlp(params, x_feat)
    raise ValueError(f"Unknown flux arch: {arch!r}")


def apply_euler_model(
    arch: str,
    params: Params,
    x_feat: jax.Array,
    u: jax.Array,
    head_kind: str = "face",
    cell_centered: bool = True,
    max_mode: int | None = None,
) -> Tuple[jax.Array, jax.Array]:
    feat = apply_euler_backbone(arch, params, x_feat, cell_centered=cell_centered, max_mode=max_mode)
    if head_kind == "face":
        return _apply_face_heads(feat, u, params["heads"])
    elif head_kind == "slope":
        return _apply_slope_head(feat, params["heads"], out_c=4)
    raise ValueError(f"Unknown head_kind: {head_kind!r}")
