"""Make every figure in the README from models/ and results/.

    python -m regrow.figures
"""
from __future__ import annotations

import json
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from PIL import Image

from .experiments import GROW, RADII, RECOVER, TARGET, classify, label, load, run
from .nca import seed, to_rgb
from .target import GRID, PAD, SIZE

FIG = Path("figures")
OUTCOMES = ["recovered", "mutated", "overgrew", "died"]
COLOURS = {"recovered": "#2e9e5b", "mutated": "#e0a526", "overgrew": "#7b52c7", "died": "#c4473a", "A": "#8a8f98", "B": "#2e9e5b"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 120})


def rgb(x: torch.Tensor) -> np.ndarray:
    return to_rgb(x[:1])[0].permute(1, 2, 0).numpy()


def big(img: np.ndarray, k: int = 8) -> np.ndarray:
    return np.kron((img * 255).astype(np.uint8), np.ones((k, k, 1), dtype=np.uint8))


def loss_curves() -> None:
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for name in ("A", "B"):
        p = Path(f"models/{name}_loss.json")
        if not p.exists():
            continue
        l = np.array(json.loads(p.read_text()))
        smooth = np.convolve(l, np.ones(50) / 50, mode="valid")
        label = "A: grow only" if name == "A" else "B: trained with damage"
        ax.plot(smooth, color=COLOURS[name], label=label)
    ax.set_yscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel("loss (MSE, log scale)")
    ax.set_title("Training loss")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "loss.png")
    plt.close(fig)


def growth_strip(name: str = "B") -> None:
    torch.manual_seed(1)
    m = load(name)
    x = seed(1, GRID)
    marks = [0, 10, 20, 30, 45, 60, 100, 250]
    frames, t = [], 0
    for target_t in marks:
        x, _ = run(m, x, target_t - t)
        t = target_t
        frames.append(rgb(x))
    fig, axes = plt.subplots(1, len(marks), figsize=(2 * len(marks), 2.3))
    for ax, f, s in zip(axes, frames, marks):
        ax.imshow(f, interpolation="nearest")
        ax.set_title(f"step {s}")
        ax.axis("off")
    fig.suptitle("Growing from a single cell", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "growth.png", bbox_inches="tight")
    plt.close(fig)


def heal_gif(name: str = "B") -> None:
    """Grow, then lose the right half, then heal. Saved as a GIF for the README."""
    torch.manual_seed(2)
    m = load(name)
    x = seed(1, GRID)
    frames = []
    for i in range(140):
        x, _ = run(m, x, 1)
        if i % 2 == 0:
            frames.append(big(rgb(x)))
    for _ in range(12):
        frames.append(big(rgb(x)))
    x[:, :, :, GRID // 2:] = 0
    for _ in range(12):
        frames.append(big(rgb(x)))
    for i in range(200):
        x, _ = run(m, x, 1)
        if i % 2 == 0:
            frames.append(big(rgb(x)))
    for _ in range(20):
        frames.append(big(rgb(x)))
    imageio.mimsave(FIG / "heal.gif", frames, duration=0.05, loop=0)


def regeneration_maps(results: dict) -> None:
    """For every lattice point: the largest circle (radius) whose removal there still heals."""
    fig, axes = plt.subplots(1, len(results), figsize=(5.2 * len(results), 5))
    axes = np.atleast_1d(axes)
    cmap = plt.get_cmap("RdYlGn")
    base = to_rgb(TARGET)[0].permute(1, 2, 0).numpy()
    for ax, (name, res) in zip(axes, results.items()):
        healed = {(t["cy"], t["cx"], t["r"]): t["outcome"] == "recovered" for t in res["circle"]}
        best = {}
        for (cy, cx, _) in healed:
            # largest radius r such that every hole up to r at this spot healed
            b = 0
            for r in sorted(RADII):
                if not healed[(cy, cx, r)]:
                    break
                b = r
            best[(cy, cx)] = b
        ax.imshow(base, alpha=0.35, extent=(-0.5, GRID - 0.5, GRID - 0.5, -0.5))
        ys = [k[0] for k in best]
        xs = [k[1] for k in best]
        vals = [best[k] for k in best]
        sc = ax.scatter(xs, ys, c=vals, cmap=cmap, vmin=0, vmax=max(RADII), s=95, edgecolors="black", linewidths=0.4)
        ax.set_xlim(PAD - 3, PAD + SIZE + 3)
        ax.set_ylim(PAD + SIZE + 3, PAD - 3)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("Model A: grow only" if name == "A" else "Model B: trained with damage")
    cb = fig.colorbar(sc, ax=axes.tolist(), shrink=0.8)
    cb.set_label("largest hole it heals from (radius, pixels)")
    fig.suptitle("Regeneration map: how big a hole can each spot survive?")
    fig.savefig(FIG / "regeneration_map.png", bbox_inches="tight")
    plt.close(fig)


def survival_curves(results: dict) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, res in results.items():
        rates = []
        for r in RADII:
            trials = [t for t in res["circle"] if t["r"] == r]
            rates.append(100 * sum(t["outcome"] == "recovered" for t in trials) / len(trials))
        ax.plot(RADII, rates, "o-", color=COLOURS[name], label="A: grow only" if name == "A" else "B: trained with damage", lw=2)
    # fairness check: B's own baseline is looser, so also judge A by the looser of the two bars
    if len(results) == 2 and all("loss" in results[n]["circle"][0] for n in results):
        shared = max(r["recover_bar"] for r in results.values())
        rates = []
        for r in RADII:
            trials = [t for t in results["A"]["circle"] if t["r"] == r]
            rates.append(100 * sum(label(t["loss"], t["area"], shared) == "recovered" for t in trials) / len(trials))
        ax.plot(RADII, rates, "o--", color=COLOURS["A"], alpha=0.6, lw=1.5, label="A, judged by B's looser bar")
    ax.set_xlabel("radius of the erased circle (pixels; the gecko is 40 px wide)")
    ax.set_ylabel("% of trials that healed")
    ax.set_ylim(-3, 103)
    ax.set_title("Survival curve: where is the cliff edge?")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "survival_curve.png")
    plt.close(fig)


def outcome_bars(results: dict) -> None:
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (name, res) in zip(axes, results.items()):
        bottom = np.zeros(len(RADII))
        for o in OUTCOMES:
            vals = np.array([100 * sum(t["outcome"] == o for t in res["circle"] if t["r"] == r) /
                             sum(1 for t in res["circle"] if t["r"] == r) for r in RADII])
            ax.bar([str(r) for r in RADII], vals, bottom=bottom, color=COLOURS[o], label=o)
            bottom += vals
        ax.set_title("Model A: grow only" if name == "A" else "Model B: trained with damage")
        ax.set_xlabel("circle radius (pixels)")
    axes[0].set_ylabel("% of trials")
    axes[-1].legend(frameon=False, bbox_to_anchor=(1.0, 1.0), loc="upper left")
    fig.suptitle("What happens after the cut")
    fig.tight_layout()
    fig.savefig(FIG / "outcomes.png", bbox_inches="tight")
    plt.close(fig)


def cut_grid(results: dict) -> None:
    cmap = ListedColormap([COLOURS[o] for o in OUTCOMES])
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 2.8))
    axes = np.atleast_1d(axes)
    for ax, (name, res) in zip(axes, results.items()):
        sides = ["left", "right", "top", "bottom"]
        fracs = sorted({c["fraction"] for c in res["cuts"]})
        grid = np.array([[OUTCOMES.index(next(c["outcome"] for c in res["cuts"] if c["side"] == s and c["fraction"] == f))
                          for f in fracs] for s in sides])
        ax.imshow(grid, cmap=cmap, vmin=-0.5, vmax=len(OUTCOMES) - 0.5, aspect="auto")
        ax.set_yticks(range(4), [f"cut from {s}" for s in sides])
        ax.set_xticks(range(len(fracs)), [f"{int(f * 100)}%" for f in fracs])
        ax.set_xlabel("share of the gecko removed")
        ax.set_title("Model A: grow only" if name == "A" else "Model B: trained with damage")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOURS[o]) for o in OUTCOMES]
    fig.legend(handles, OUTCOMES, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Straight cuts")
    fig.tight_layout()
    fig.savefig(FIG / "cuts.png", bbox_inches="tight")
    plt.close(fig)


def noise_curve(results: dict) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for name, res in results.items():
        s = [n["sigma"] for n in res["noise"]]
        tot = [sum(n[o] for o in OUTCOMES) for n in res["noise"]]
        rate = [100 * n["recovered"] / t for n, t in zip(res["noise"], tot)]
        label = "A: grow only" if name == "A" else "B: trained with damage"
        ax.plot(s, rate, "o-", color=COLOURS[name], label=label, lw=2)
    ax.set_xscale("log")
    ax.set_xlabel("noise added to the hidden channels (std, log scale)")
    ax.set_ylabel("% of trials that healed")
    ax.set_ylim(-3, 103)
    ax.set_title("Scrambling the cells' private signals (the image itself is untouched)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "signal_noise.png")
    plt.close(fig)


def failure_gallery(results: dict) -> None:
    """Re-run one example of every outcome, for each model, and show before / after."""
    rows = []
    for name, res in results.items():
        m = load(name)
        torch.manual_seed(0)
        grown, _ = run(m, seed(1, GRID), GROW)
        yy, xx = torch.meshgrid(torch.arange(GRID), torch.arange(GRID), indexing="ij")
        for o in OUTCOMES:
            cands = sorted((t for t in res["circle"] if t["outcome"] == o), key=lambda t: t["r"])
            # the update is random, so a re-run can end differently: keep the first re-run that
            # really ends in this outcome, and label every example by what happened in the re-run
            mid = len(cands) // 2
            for t in (cands[mid:] + cands[:mid])[:12]:
                x = grown.clone()
                x[:, :, ((yy - t["cy"]) ** 2 + (xx - t["cx"]) ** 2) < t["r"] ** 2] = 0
                wounded = rgb(x)
                after, _ = run(m, x, RECOVER)
                if classify(after, res["baseline_loss"])[0] == o:
                    rows.append((name, o, t, wounded, rgb(after)))
                    break
    if not rows:
        return
    fig, axes = plt.subplots(2, len(rows), figsize=(2.1 * len(rows), 4.6))
    axes = np.array(axes).reshape(2, -1)
    for j, (name, o, t, w, a) in enumerate(rows):
        axes[0, j].imshow(w, interpolation="nearest")
        axes[1, j].imshow(a, interpolation="nearest")
        axes[0, j].set_title(f"{name}: r={t['r']}", fontsize=9)
        axes[1, j].set_title(o, fontsize=10, color=COLOURS[o])
        axes[0, j].axis("off")
        axes[1, j].axis("off")
    fig.suptitle(f"Wounded (top) and {RECOVER} steps later (bottom)")
    fig.tight_layout()
    fig.savefig(FIG / "gallery.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(exist_ok=True)
    Image.fromarray(big(to_rgb(TARGET)[0].permute(1, 2, 0).numpy())).save(FIG / "target.png")
    loss_curves()
    results = {n: json.loads(Path(f"results/{n}.json").read_text()) for n in ("A", "B") if Path(f"results/{n}.json").exists()}
    if Path("models/B.pt").exists():
        growth_strip("B")
        heal_gif("B")
    if results:
        regeneration_maps(results)
        survival_curves(results)
        outcome_bars(results)
        cut_grid(results)
        noise_curve(results)
        failure_gallery(results)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
