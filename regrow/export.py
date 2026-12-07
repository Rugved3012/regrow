"""Export trained weights (and the target) to JSON for the browser demo.

    python -m regrow.export      # writes web/models/A.json and web/models/B.json
"""
from __future__ import annotations

import json
from pathlib import Path

from .experiments import TARGET, load
from .target import GRID


def main() -> None:
    out = Path("web/models")
    out.mkdir(parents=True, exist_ok=True)
    for name in ("A", "B"):
        if not Path(f"models/{name}.pt").exists():
            continue
        m = load(name)
        data = {
            "grid": GRID,
            "channels": m.channels,
            "hidden": m.fc1.out_channels,
            # fc1: (hidden, 3*channels) with inputs ordered [c0 ident, c0 sobel_x, c0 sobel_y, c1 ident, ...]
            "w1": [round(v, 6) for v in m.fc1.weight.detach().reshape(-1).tolist()],
            "b1": [round(v, 6) for v in m.fc1.bias.detach().tolist()],
            # fc2: (channels, hidden)
            "w2": [round(v, 6) for v in m.fc2.weight.detach().reshape(-1).tolist()],
            "target": [round(v, 4) for v in TARGET[0].reshape(-1).tolist()],  # (4, GRID, GRID)
        }
        p = out / f"{name}.json"
        p.write_text(json.dumps(data, separators=(",", ":")))
        print("wrote", p, f"{p.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
