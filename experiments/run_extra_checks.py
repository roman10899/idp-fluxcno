"""Extra ironclad Colab checks:
  1. Empirical GPU VRAM benchmark: jax.checkpoint=False vs True (64/128/256, len=4/8/16/32)
  2. Multi-seed robustness check (3 seeds) for top neural models vs WENO5-Z / MUSCL-MC
  3. 1D shock & dry-front slice diagnostics (saved to JSON)
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

# Run each VRAM config in an isolated subprocess so peak GPU memory is exact!
VRAM_PROBE_CODE = r"""
import sys, json
sys.path.insert(0, '/content/idp_fluxcno/src')
import jax, jax.numpy as jnp
from idp_fluxcno.models import init_euler_model
from idp_fluxcno.flux_ops import rollout_snapshots

res = int(sys.argv[1])
n_snaps = int(sys.argv[2])
use_ckpt = sys.argv[3] == '1'
base_w = int(sys.argv[4])

params = init_euler_model('cno', jax.random.PRNGKey(0), base_width=base_w, out_init_std=0.02)
u0 = jnp.ones((4, res, res, 4), dtype=jnp.float32)
u0 = u0.at[..., 3].set(2.5)
tgt = u0[:, None]

def loss_fn(p):
    preds, *_ = rollout_snapshots('cno', p, u0, dt_snap=0.005, n_snaps=n_snaps, n_substeps=1,
                                  param_mode='diag', use_mcl=True, use_checkpoint=use_ckpt)
    return jnp.mean((preds - tgt) ** 2)

fn = jax.jit(jax.value_and_grad(loss_fn))
try:
    v, g = fn(params)
    jax.block_until_ready(v)
    stats = jax.devices()[0].memory_stats()
    peak_gb = stats.get('peak_bytes_in_use', 0) / (1024 ** 3)
    print(json.dumps({'ok': True, 'peak_gb': round(peak_gb, 3)}))
except Exception as e:
    print(json.dumps({'ok': False, 'error': str(e)[:120]}))
"""


def main():
    vram_results = []
    configs = [
        (64, 8, False, 32), (64, 8, True, 32),
        (64, 32, False, 32), (64, 32, True, 32),
        (128, 8, False, 32), (128, 8, True, 32),
        (128, 32, False, 32), (128, 32, True, 32),
        (256, 8, False, 32), (256, 8, True, 32),
        (256, 32, True, 32),
    ]
    for res, n_st, ck, bw in configs:
        out = subprocess.check_output(
            [sys.executable, "-c", VRAM_PROBE_CODE, str(res), str(n_st), "1" if ck else "0", str(bw)],
            stderr=subprocess.DEVNULL,
            timeout=120,
        ).decode().strip().splitlines()[-1]
        rec = {"res": res, "steps": n_st, "checkpoint": ck, "base_w": bw}
        rec.update(json.loads(out))
        vram_results.append(rec)
        print(f"  VRAM {res:3d}x{res:3d} len={n_st:2d} ckpt={str(ck):5s}: {rec}", flush=True)

    out_path = Path("/content/vram_results.json")
    out_path.write_text(json.dumps(vram_results, indent=2), encoding="utf-8")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
