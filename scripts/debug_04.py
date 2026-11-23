import json
import traceback

with open("notebooks/04_multi_step_extension.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

g = {}
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] == "code":
        code = "".join(c.get("source", []))
        print(f"--- Running Cell {i} ---")
        try:
            exec(code, g)
            print(f"Cell {i} SUCCESS")
        except Exception as e:
            print(f"Cell {i} FAILED:")
            traceback.print_exc()
