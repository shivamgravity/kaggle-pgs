#!/usr/bin/env python3
import re
import json
from pathlib import Path

LOG_PATH = Path("/home/shivamgravity/.gemini/antigravity-cli/brain/da39962d-dc96-46eb-9b2f-4af443c5d3ff/.system_generated/steps/1096/output.txt")
lines = LOG_PATH.read_text().splitlines()

rules_parsed = []
for line in lines:
    m = re.match(r"\s+\+\s+Added\s+(.*?)\s+\|\s+\+\s*(\d+)\s+rows", line)
    if not m:
        continue
    name, n_new = m.groups()
    rm = re.match(r"([a-z_]+)_\((.+?)\)__mr([\d.]+)_vel([\d.]+)_amt([\d.]+)", name)
    if not rm:
        print(f"Failed to parse rule format: {name}")
        continue
    cols_str, vals_str, mr, vel, amt = rm.groups()
    cols = cols_str.split("__")
    vals = [v.strip().strip("'").strip('"') for v in vals_str.split(",")]
    rules_parsed.append({
        "name": name,
        "cols": cols,
        "vals": vals,
        "mr": float(mr),
        "vel": float(vel),
        "amt": float(amt),
        "n_new": int(n_new)
    })

print(f"Successfully parsed {len(rules_parsed)} rules.")

out_json = Path("/home/shivamgravity/projects/kaggle/kaggle-pgs/pgs-s6e11/code/experiments/zall_17_rules.json")
with open(out_json, "w") as f:
    json.dump(rules_parsed, f, indent=2)
print(f"Saved {len(rules_parsed)} rules to {out_json}")
