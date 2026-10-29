"""Compare two IPOPT iteration tables (objective, primal and dual infeasibility, step, line-search count)."""
import re
import sys

LINE = re.compile(r"^\s*(\d+)(r?)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\d+)\s*$")


def table(path):
    rows = {}
    for line in open(path):
        m = LINE.match(line)
        if m:
            rows[int(m.group(1))] = (m.group(2),) + tuple(m.group(i) for i in range(3, 12))
    return rows


a, b = table(sys.argv[1]), table(sys.argv[2])
common = sorted(set(a) & set(b))
same_text = sum(a[i] == b[i] for i in common)
worst = {"objective": 0.0, "inf_pr": 0.0, "inf_du": 0.0}
for i in common:
    for name, col in (("objective", 1), ("inf_pr", 2), ("inf_du", 3)):
        x, y = float(a[i][col]), float(b[i][col])
        worst[name] = max(worst[name], abs(x - y) / max(abs(x), abs(y), 1e-300))
same_ls = sum(a[i][-1] == b[i][-1] for i in common)
print(f"{len(common)} iterations compared; {same_text} identical lines (as printed, 8 significant digits)")
print(f"identical line-search counts in {same_ls} of {len(common)}")
for name, v in worst.items():
    print(f"max relative difference in {name}: {v:.2e}")
