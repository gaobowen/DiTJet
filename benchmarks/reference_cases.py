"""Reproducible H3 Ref2VA inputs. Picture numbers follow the order of the files."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().with_name("references")
CASES = json.loads((ROOT / "cases.json").read_text())
# Hold the references, prompt and event criteria fixed across edit seeds.
TRANSITIONS = ("transition", "cut49", "cut50", "cut52")
for name, seed in zip(TRANSITIONS[1:], (49, 50, 52), strict=True):
    CASES[name] = {**CASES["transition"], "seed": seed}

CHECKSUMS = {
    "person.png": "5746631c3257896f6b085aef9e9a84d7a70f098b7af6cdf04dc5eea52e2ae8f0",
    "market.png": "a3de721cfc6960f150db30125890d056bde902b8f6435b0d6b79b0d6dbdb3086",
}


def images(name):
    files = [ROOT / filename for filename in CASES[name]["images"]]
    for path in files:
        if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKSUMS[path.name]:
            raise ValueError(f"Reference changed: {path.name}")
    return files


def check_profile(name, profile):
    case = CASES[name]
    expected = [{"kind": "image", "sha256": CHECKSUMS[f]} for f in case["images"]]
    if profile["input_sha256"] != expected:
        raise ValueError(f"Wrong images or picture order for {name}")
    if profile["prompt"] != case["prompt"] or profile["options"]["seed"] != case["seed"]:
        raise ValueError(f"Prompt or seed differs from the {name} preset")
