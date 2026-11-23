import json
import traceback

for path in ["notebooks/03_modeling.ipynb", "notebooks/04_multi_step_extension.ipynb"]:
    print("=" * 60)
    print("TESTING EXECUTION OF:", path)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    g = {}
    errs = 0
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            code = "".join(c.get("source", []))
            try:
                exec(code, g)
                print(f"  Cell {i:2d}: OK")
            except Exception as e:
                errs += 1
                print(f"  Cell {i:2d}: ERROR: {type(e).__name__}: {e}")
                traceback.print_exc()
    if errs == 0:
        print(f"==> ALL CELLS IN {path} PASSED WITH 0 ERRORS!")
    else:
        print(f"==> {errs} CELLS IN {path} FAILED!")
