import json

for path in ["notebooks/03_modeling.ipynb", "notebooks/04_multi_step_extension.ipynb"]:
    print("=" * 60)
    print("PATH:", path)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    for i, c in enumerate(nb["cells"]):
        ctype = c["cell_type"]
        src = "".join(c.get("source", []))
        outs = c.get("outputs", [])
        print(f"\n--- Cell {i} [{ctype}] (outputs: {len(outs)}) ---")
        print(src.strip()[:300])
