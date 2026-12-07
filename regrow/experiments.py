"""Damage experiments: where does regeneration break?

    python -m regrow.experiments            # runs every experiment for models A and B

For each model we grow the gecko from a seed, then wound it in controlled ways and let it run
RECOVER steps. Each trial is classified by comparing the result with the target:

  recovered : looks like the gecko again (loss within a margin of the undamaged baseline)
  died      : the living area collapsed below 25% of the target's
  overgrew  : the living area grew beyond 150% of the target's
  mutated   : stable and alive, but the wrong shape

Experiments
  1. circle map   : erase a circle at every position on a 4-pixel lattice, radii 3..18 pixels
  2. straight cuts: remove a fraction (10%..90%) of the gecko from the left, right, top or bottom
  3. signal noise : add noise to the 12 hidden channels only; the image itself is untouched
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .nca import NCA, seed
from .target import GRID, PAD, SIZE, load_target

GROW = 250       # steps to grow from a seed (training used 48-72, plus pool persistence)
RECOVER = 250    # steps allowed to heal after damage
RADII = [3, 6, 9, 12, 15, 18]
LATTICE = 2  # hole centres every 2 pixels, on the gecko's body only
CUT_FRACS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
NOISE = [0.05, 0.1, 0.2, 0.4, 0.8, 1.6]
NOISE_TRIALS = 16

TARGET = torch.from_numpy(load_target())[None]
TARGET_AREA = float((TARGET[0, 3] > 0.1).sum())


def load(name: str) -> NCA:
    m = NCA()
    m.load_state_dict(torch.load(f"models/{name}.pt"))
    m.eval()
    return m


@torch.no_grad()
def run(m: NCA, x: torch.Tensor, steps: int, track: bool = False):
    losses = []
    for _ in range(steps):
        x = m(x)
        if track:
            losses.append(((x[:, :4] - TARGET) ** 2).mean(dim=(1, 2, 3)))
    return x, (torch.stack(losses, 1) if track else None)


def bar(baseline: float) -> float:
    """The loss a run must get back under to count as recovered."""
    return max(2.0 * baseline, baseline + 0.002)


def measure(x: torch.Tensor) -> tuple[list[float], list[int]]:
    loss = ((x[:, :4] - TARGET) ** 2).mean(dim=(1, 2, 3))
    area = (x[:, 3] > 0.1).float().sum(dim=(1, 2))
    return loss.tolist(), [int(a) for a in area.tolist()]


def label(loss: float, area: float, threshold: float) -> str:
    if area < 0.25 * TARGET_AREA:
        return "died"
    if area > 1.5 * TARGET_AREA:
        return "overgrew"
    return "recovered" if loss <= threshold else "mutated"


def classify(x: torch.Tensor, baseline: float) -> list[str]:
    return [label(l, a, bar(baseline)) for l, a in zip(*measure(x))]


def recovery_steps(losses: torch.Tensor, baseline: float) -> list[int | None]:
    ok = losses <= bar(baseline)
    res = []
    for row in ok.tolist():
        # the first step from which it stays recovered until the end; None if it never settles
        if not row[-1]:
            res.append(None)
            continue
        t = len(row) - 1
        while t > 0 and row[t - 1]:
            t -= 1
        res.append(t + 1)
    return res


def experiment(name: str, out: Path) -> dict:
    torch.manual_seed(0)
    m = load(name)
    grown, _ = run(m, seed(1, GRID), GROW)
    settled, _ = run(m, grown.repeat(8, 1, 1, 1), RECOVER)
    base_losses = ((settled[:, :4] - TARGET) ** 2).mean(dim=(1, 2, 3))
    baseline = float(base_losses.mean())
    undamaged = classify(settled, baseline)
    print(f"[{name}] baseline loss {baseline:.5f}; undamaged runs: {undamaged.count('recovered')}/8 stay a gecko")

    yy, xx = torch.meshgrid(torch.arange(GRID), torch.arange(GRID), indexing="ij")
    # only centres on the body: a hole in empty space removes nothing and would always "heal"
    body = TARGET[0, 3] > 0.1
    centres = [(cy, cx) for cy in range(PAD, PAD + SIZE, LATTICE) for cx in range(PAD, PAD + SIZE, LATTICE) if body[cy, cx]]
    print(f"[{name}] {len(centres)} hole centres on the body x {len(RADII)} radii")

    # 1. circle map
    circle = []
    for r in RADII:
        x = grown.repeat(len(centres), 1, 1, 1)
        for i, (cy, cx) in enumerate(centres):
            x[i, :, ((yy - cy) ** 2 + (xx - cx) ** 2) < r * r] = 0.0
        x, losses = run(m, x, RECOVER, track=True)
        labels = classify(x, baseline)
        steps = recovery_steps(losses, baseline)
        fl, fa = measure(x)
        for (cy, cx), lab, st, l, a in zip(centres, labels, steps, fl, fa):
            circle.append({"cy": cy, "cx": cx, "r": r, "outcome": lab, "loss": round(l, 6), "area": a,
                           "recovery_steps": st if lab == "recovered" else None})
        rate = labels.count("recovered") / len(labels)
        print(f"[{name}] circle r={r:2d}: recovered {rate:.0%}  " + ", ".join(f"{k} {labels.count(k)}" for k in ("died", "overgrew", "mutated")))

    # 2. straight cuts (fractions of the gecko's 40-pixel box)
    cuts = []
    for side in ("left", "right", "top", "bottom"):
        x = grown.repeat(len(CUT_FRACS), 1, 1, 1)
        for i, f in enumerate(CUT_FRACS):
            k = PAD + int(round(f * SIZE))
            k_rev = PAD + SIZE - int(round(f * SIZE))
            if side == "left":
                x[i, :, :, :k] = 0
            elif side == "right":
                x[i, :, :, k_rev:] = 0
            elif side == "top":
                x[i, :, :k, :] = 0
            else:
                x[i, :, k_rev:, :] = 0
        x, _ = run(m, x, RECOVER)
        fl, fa = measure(x)
        for f, lab, l, a in zip(CUT_FRACS, classify(x, baseline), fl, fa):
            cuts.append({"side": side, "fraction": f, "outcome": lab, "loss": round(l, 6), "area": a})
    print(f"[{name}] cuts: " + " ".join(f"{c['side'][0]}{int(c['fraction']*100)}:{c['outcome'][0]}" for c in cuts))

    # 3. hidden-signal noise
    noise = []
    for s in NOISE:
        x = grown.repeat(NOISE_TRIALS, 1, 1, 1)
        alive = (x[:, 3:4] > 0.1).float()
        x[:, 4:] += s * torch.randn_like(x[:, 4:]) * alive
        x, _ = run(m, x, RECOVER)
        labels = classify(x, baseline)
        noise.append({"sigma": s, **{k: labels.count(k) for k in ("recovered", "died", "overgrew", "mutated")}})
        print(f"[{name}] noise sigma={s}: recovered {labels.count('recovered')}/{NOISE_TRIALS}")

    res = {"model": name, "baseline_loss": baseline, "recover_bar": bar(baseline), "target_area": TARGET_AREA,
           "undamaged_recovered": undamaged.count("recovered"),
           "grow_steps": GROW, "recover_steps": RECOVER, "circle": circle, "cuts": cuts, "noise": noise}
    (out / f"{name}.json").write_text(json.dumps(res, indent=1))
    return res


def main() -> None:
    out = Path("results")
    out.mkdir(exist_ok=True)
    for name in ("A", "B"):
        if Path(f"models/{name}.pt").exists():
            experiment(name, out)


if __name__ == "__main__":
    main()
