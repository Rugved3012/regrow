"""Train a Neural Cellular Automaton to grow (and optionally regenerate) the target gecko.

    python -m regrow.train --name A --steps 3000             # model A: grows and persists
    python -m regrow.train --name B --steps 3000 --damage    # model B: also trained to heal

Tricks from the paper:
  * sample pool: finished patterns go back into a pool and are trained on again, so the model learns
    to *stay* a gecko, not only to grow one (the target becomes a stable attractor)
  * damage (model B only): the best samples in each batch get a random circle erased before training
  * per-parameter gradient normalisation: backpropagating through ~70 steps otherwise explodes
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .nca import CHANNELS, NCA, seed
from .target import GRID, load_target


def circle_damage(x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    n, _, h, w = x.shape
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    out = x.clone()
    for i in range(n):
        cy, cx = rng.uniform(0.3, 0.7) * h, rng.uniform(0.3, 0.7) * w
        r = rng.uniform(0.1, 0.4) * h
        out[i, :, ((yy - cy) ** 2 + (xx - cx) ** 2) < r * r] = 0.0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--damage", action="store_true")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--pool", type=int, default=1024)
    ap.add_argument("--min-iter", type=int, default=48)
    ap.add_argument("--max-iter", type=int, default=72)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="models")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)

    target = torch.from_numpy(load_target())[None]  # (1, 4, GRID, GRID)
    model = NCA()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[int(args.steps * 0.6)], gamma=0.1)
    pool = seed(args.pool, GRID)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = []
    t0 = time.time()
    for step in range(1, args.steps + 1):
        idx = rng.choice(args.pool, args.batch, replace=False)
        x = pool[idx].clone()
        with torch.no_grad():
            loss_each = ((x[:, :4] - target) ** 2).mean(dim=(1, 2, 3))
            order = torch.argsort(loss_each, descending=True)
            x, idx = x[order], idx[order.numpy()]
            x[:1] = seed(1, GRID)  # the worst sample is replaced by a fresh seed: never forget how to grow
            if args.damage:
                x[-3:] = circle_damage(x[-3:], rng)  # the 3 best get wounded: learn to heal

        n_iter = int(rng.integers(args.min_iter, args.max_iter + 1))
        for _ in range(n_iter):
            x = model(x)
        loss = ((x[:, :4] - target) ** 2).mean()

        opt.zero_grad()
        loss.backward()
        for p in model.parameters():
            if p.grad is not None:
                p.grad /= p.grad.norm() + 1e-8
        opt.step()
        sched.step()

        pool[idx] = x.detach()
        log.append(loss.item())
        if step % 50 == 0 or step == 1:
            el = time.time() - t0
            print(f"[{args.name}] step {step}/{args.steps}  loss {np.mean(log[-50:]):.5f}  "
                  f"{el / step:.2f}s/step  eta {el / step * (args.steps - step) / 60:.1f} min", flush=True)
        if step % 500 == 0 or step == args.steps:
            torch.save(model.state_dict(), out / f"{args.name}.pt")
            (out / f"{args.name}_loss.json").write_text(json.dumps(log))

    print(f"[{args.name}] done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
