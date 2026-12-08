# Regrow 🦎

> **© 2026 Rugved Korhale & Nikita Kaner.** Released under the [MIT License](LICENSE): you're free to use, modify and share this code, as long as you keep the copyright notice and credit us.

**Repo 4/60 · Neural networks × dynamical systems · Python, PyTorch, plain JavaScript**

**▶ Try it live: [rugved3012.github.io/regrow](https://rugved3012.github.io/regrow/)**

**Built by Rugved Korhale & Nikita Kaner** · [All our projects: rugved-nikita.vercel.app](https://rugved-nikita.vercel.app)

[![Tests](https://github.com/Rugved3012/regrow/actions/workflows/tests.yml/badge.svg)](https://github.com/Rugved3012/regrow/actions/workflows/tests.yml)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-no_libraries-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black)
![Trained on CPU](https://img.shields.io/badge/Trained_on-a_laptop_CPU-555?style=for-the-badge)

An image that **grows itself from a single pixel** and **heals itself when you cut it**.

Every pixel is a cell running the same tiny neural network (about 8,000 weights). A cell sees only its 8 neighbours. There is no blueprint, no global clock and no boss. Yet together the cells grow a gecko, and when part of it is erased, they rebuild it.

<p align="center"><img src="figures/heal.gif" width="320" alt="The gecko grows from one cell, loses its right half, and regrows it"></p>

This is a **Neural Cellular Automaton** (NCA), from [Growing Neural Cellular Automata](https://distill.pub/2020/growing-ca/) (Mordvintsev et al., Distill, 2020). We rebuilt it from scratch and then asked the question the original leaves open:

> **Where does healing break?** What size of wound, at which spot on the body, makes the gecko die, mutate, or grow out of control?

We wounded two trained "brains" **1,488 times** in controlled ways and mapped the result.

## Results at a glance

| | **A: trained to grow only** | **B: trained to grow *and* heal** |
|---|---|---|
| Circular holes healed (612 holes each, radius 3–18 px) | 42% | **90%** |
| Hole of radius 18 (36 px across, on a 40 px gecko) | 1% healed, 62% **died** | **67% healed**, 1% died |
| Spots on the body that can't heal even a 3 px hole | 11 of 102 (all on the torso) | **2 of 102** |
| Spots that survive the biggest hole we tried | 1 of 102 | **55 of 102** |
| Largest straight cut it fully recovers from | 40% of the body | **80%** (from the top or bottom) |
| Scrambling the cells' hidden signals (σ = 0.2) | 94% healed | 75% healed |
| How exact the undamaged gecko is (loss) | **0.00002** | 0.0031 |

Three things surprised us:

1. **Healing has to be learned.** Model A can grow a perfect gecko, but it was never shown damage, and most wounds kill it or turn it into something else. Model B saw damage during training and heals almost everything.
2. **The weak spot is the torso, not the edges.** For model A, a small hole in the belly is fatal while the same hole on a foot heals. The middle of the body is what organises the rest.
3. **Healing a wound is not the same as surviving noise.** Training with cuts did *not* make model B tougher against scrambled internal signals. It was slightly worse. Both models collapse at the same noise level (σ = 0.4).

There's a cost, too: model B's undamaged gecko is a little blurrier than model A's (loss 0.0031 vs 0.00002). Being robust costs some precision.

## The maths, briefly

Each cell holds **16 numbers**: red, green, blue, alpha (how alive it is), and 12 hidden channels, its private memory. One update step:

1. **Sense.** Each cell looks at its 3×3 neighbourhood through three fixed filters: identity (itself), Sobel-x and Sobel-y (how each channel changes left to right and top to bottom). That's 16 × 3 = 48 numbers.
2. **Decide.** The same network turns those 48 numbers into a change for the cell: `Δ = W₂ · ReLU(W₁ · p + b₁)`. It's 48 → 128 → 16, written as two 1×1 convolutions.
3. **Act, randomly.** Each cell applies its change with probability ½. There is no global clock.
4. **Live or die.** A cell survives only if some cell in its 3×3 neighbourhood has alpha > 0.1. Life spreads only from life.

Training unrolls 48–72 steps from a seed and minimises the pixel error against the target. To make the gecko stable instead of a one-off, we keep a **pool** of 1,024 states. Each batch continues from earlier results, so the network learns to *stay* a gecko, not just to reach one. Model B also has circles erased from part of each batch, so it learns to repair.

Why does it heal? Think of every possible image as a point in a huge space. Each step moves the image a little. Training reshapes that flow so the gecko becomes an **attractor**, a valley that nearby states roll back into. A small wound pushes the image a little way up the valley wall and it rolls back. A large wound throws it out of the valley entirely. The **regeneration map** below is a picture of where that wall is low.

## The regeneration map

For each of 102 spots on the gecko's body, we erased circles of radius 3, 6, 9, 12, 15 and 18 pixels, let the cells run 250 steps, and recorded **the largest hole that still healed** at that spot.

![Regeneration map](figures/regeneration_map.png)

Model A (left) has a fragile red core: the torso. Model B (right) is green almost everywhere. Its few weak spots sit at the neck, a shoulder, a hip and a knee, where limbs join the body.

![Survival curve](figures/survival_curve.png)

### Fair comparison

A run counts as **recovered** when its error gets back under a bar set by that model's own undamaged error: `max(2 × baseline, baseline + 0.002)`. Model B's baseline is higher, so its bar is looser (0.0062 vs 0.0020). To check this doesn't flatter B, the dashed line judges model A by B's looser bar. It barely moves (42% → 44%). The gap is real.

### What failure looks like

Every trial ends in one of four ways: **recovered**, **mutated** (alive and stable, but the wrong shape), **overgrew** (more than 150% of the gecko's area) or **died** (under 25%).

![Outcomes by hole size](figures/outcomes.png)

![Example of each outcome](figures/gallery.png)

Our favourite failure is **overgrowth**. A hole in the wrong place can make the cells grow a *second* gecko next to the first (third column). The pattern has no idea how many geckos there should be, only what a gecko looks like locally.

## Straight cuts

We sliced off 10% to 90% of the gecko from each side.

![Straight cuts](figures/cuts.png)

Model B regrows a whole gecko from the bottom 20% (mostly legs and tail) or the top 20% (the head and arms). Cut from the side, it fully recovers from losing 40–50%. Beyond that, up to 80%, it rebuilds a gecko, but a lopsided one (mutated). Model A dies once more than 60–70% is gone.

## Scrambling the signals

Here we left the image untouched and added noise only to the 12 hidden channels, the messages cells pass to each other.

![Signal noise](figures/signal_noise.png)

Both models shrug off small noise and both fail at σ = 0.4. Training with cuts taught model B to rebuild missing *tissue*, not to repair corrupted *messages*. Those turn out to be different skills.

## Growth

![Growing from a single cell](figures/growth.png)

![Training loss](figures/loss.png)

Both models trained for 4,000 steps on a 4-core laptop-class CPU (about 105 minutes each, side by side). No GPU needed.

## Try it in your browser

**Live: [rugved3012.github.io/regrow](https://rugved3012.github.io/regrow/)**

`web/` is a playground with no libraries: the same network runs in plain JavaScript (`web/nca.js`), using the weights exported to `web/models/`. You can:
- drag across the gecko to erase cells
- cut off its head, tail or a half
- scramble its signals
- switch between brain A and brain B
- show the hidden channels as colour

A test (`tests/test_web_matches_torch.py`) checks that the browser and PyTorch produce the same numbers. It runs on every push and pull request (`.github/workflows/tests.yml`).

```bash
cd web && python -m http.server 8000     # then open http://localhost:8000
```

The live site is served from the `gh-pages` branch. A GitHub Action (`.github/workflows/publish-playground.yml`) copies `web/` there on every push to `main` that changes it, so the site never falls behind the code.

## Run it yourself

```bash
pip install -r requirements.txt
```

```bash
python -m regrow.train --name A                # grow only (about 1.5-2 h on CPU)
```

```bash
python -m regrow.train --name B --damage       # grow and heal
```

```bash
python -m regrow.experiments                   # every damage experiment -> results/A.json, results/B.json
```

```bash
python -m regrow.figures                       # every figure in this README
```

```bash
python -m regrow.export                        # weights for the browser -> web/models/
```

```bash
python -m pytest tests                         # browser == PyTorch
```

The trained models are already in `models/`, so you can skip straight to the experiments.

## Project layout

| Path | What it is |
|---|---|
| `regrow/target.py` | Draws our gecko (an original 40×40 drawing, no copied emoji) |
| `regrow/nca.py` | The cellular automaton: perception, network, stochastic update, alive mask |
| `regrow/train.py` | Training with a sample pool, optional damage, per-parameter gradient normalisation |
| `regrow/experiments.py` | Circle map, straight cuts, hidden-signal noise, and how each trial is labelled |
| `regrow/figures.py` | Every figure and the GIF |
| `regrow/export.py` | Exports weights to JSON for the browser |
| `models/` | Trained weights (`A.pt`, `B.pt`) and loss logs |
| `results/` | Every trial: where the hole was, its size, the outcome, final error and area |
| `web/` | Browser playground (HTML + plain JavaScript) |
| `tests/` | Checks the browser matches PyTorch |

## Limits

- One training run per model on a small 56×56 grid. Different seeds would move individual spots on the map. The overall gap between A and B is large enough that we expect it to hold.
- The update is random, so the same wound can end differently on a re-run. The map shows one run per hole.
- "Recovered" is judged by pixel error. A gecko with slightly wrong colours can count as recovered, and a perfect gecko shifted by a few pixels would count as mutated.

## Credit

Built by **Rugved Korhale** ([GitHub](https://github.com/Rugved3012) · [LinkedIn](https://www.linkedin.com/in/rugved-korhale-302168353/)) and **Nikita Kaner** ([GitHub](https://github.com/nikitaa679) · [LinkedIn](https://www.linkedin.com/in/nikita-kaner-5535a22a2/)).

The method is from *Growing Neural Cellular Automata*, A. Mordvintsev, E. Randazzo, E. Niklasson, M. Levin, Distill, 2020. The code, the gecko, the damage experiments and the regeneration map are ours.

---

Part of a 60-repo series: one complete ML/AI project per repo. **All our projects: [rugved-nikita.vercel.app](https://rugved-nikita.vercel.app)**
