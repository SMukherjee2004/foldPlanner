from pathlib import Path
from tempfile import mkdtemp

from foldplanner import analyze_split

reports = Path("outputs")
reports.mkdir(parents=True, exist_ok=True)
destination = Path(mkdtemp(prefix="example-", dir=reports))

r = analyze_split(["A", "B"] * 4, [1, 1, 2, 2, 3, 3, 4, 4], 2, 2)
for ext in ("json", "html", "md", "csv"):
    r.save(destination / f"example.{ext}")
print(r.status, destination)
