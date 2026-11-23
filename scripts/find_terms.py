import json

with open("notebooks/03_modeling.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

for i, c in enumerate(nb["cells"]):
    s = json.dumps(c, ensure_ascii=False)
    for term in ["h=5", "h=7", "h = 5", "h = 7", "horizon 5", "horizon 7", "5 ngày", "7 ngày", "5 phiên", "7 phiên"]:
        if term in s.lower():
            print(f"Cell {i} matched '{term}': {s[:160]}")
