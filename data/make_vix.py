"""Combine the raw FRED VIXCLS text chunks (vix_a..vix_f.csv) into a clean
daily CSV: data/vix.csv (columns: date, vix).

The chunks are raw text extractions from FRED CSV downloads and contain
glued lines and split dates, so values are recovered with a regex
(YYYY-MM-DD,VALUE) rather than naive CSV parsing.
"""
import re
from pathlib import Path

D = Path(__file__).resolve().parent
rows = []
for t in "abcdef":
    raw = (D / f"vix_{t}.csv").read_text()
    rows += re.findall(r"(\d{4}-\d{2}-\d{2}),(\d{1,3}\.\d{1,2})", raw)
seen = {}
for d, v in rows:          # dedupe, keep first
    seen.setdefault(d, v)
out = D / "vix.csv"
with open(out, "w") as f:
    f.write("date,vix\n")
    for d in sorted(seen):
        f.write(f"{d},{seen[d]}\n")
print(f"vix.csv: {len(seen)} days, {min(seen)} -> {max(seen)}")
