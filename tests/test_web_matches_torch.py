"""The browser (web/nca.js) must run exactly the same update rule as PyTorch (regrow/nca.py).

We grow a gecko in PyTorch, hand that state to the browser code, then take a few steps in both
with every cell firing (fire rate 1, so both are deterministic). They must agree to float precision.
Growing first matters: the edge of a living shape is where the survival mask is subtle. Needs node and the exported web/models/*.json.

    python -m pytest tests
"""
import json
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from regrow.experiments import load
from regrow.nca import seed
from regrow.target import GRID

ROOT = Path(__file__).resolve().parents[1]
STEPS = 5

JS = """
import { NCA } from '%s';
import fs from 'fs';
const nca = new NCA(JSON.parse(fs.readFileSync('%s')));
nca.fireRate = 1.0; nca.state.set(JSON.parse(fs.readFileSync('%s')));
for (let t = 0; t < %d; t++) nca.step();
process.stdout.write(JSON.stringify(Array.from(nca.state)));
"""


@pytest.mark.parametrize("name", ["A", "B"])
def test_js_matches_torch(name, tmp_path):
    if shutil.which("node") is None or not (ROOT / f"web/models/{name}.json").exists():
        pytest.skip("needs node and python -m regrow.export")
    m = load(name)
    torch.manual_seed(0)
    with torch.no_grad():
        x = seed(1, GRID)
        for _ in range(200):
            x = m(x)
        (tmp_path / "state.json").write_text(json.dumps(x[0].reshape(-1).tolist()))
        for _ in range(STEPS):
            x = m(x, fire_rate=1.0)

    script = tmp_path / "run.mjs"
    script.write_text(JS % ((ROOT / "web/nca.js").as_uri(), ROOT / f"web/models/{name}.json", tmp_path / "state.json", STEPS))
    js = json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout)
    diff = (x[0].reshape(-1) - torch.tensor(js)).abs().max().item()
    assert diff < 1e-3, f"browser and PyTorch disagree by {diff}"
