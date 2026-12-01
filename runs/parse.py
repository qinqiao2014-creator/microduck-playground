import re, sys
path = sys.argv[1]
txt = open(path, encoding='utf-8', errors='ignore').read()
blocks = txt.split('Learning iteration')
rows = []
for b in blocks[1:]:
    m = re.match(r'\s*(\d+)/', b)
    if not m: continue
    it = int(m.group(1))
    def g(pat):
        mm = re.search(pat, b)
        return float(mm.group(1)) if mm else None
    rows.append((it, g(r'Mean reward:\s*([-\d.]+)'), g(r'error_vel_xy:\s*([-\d.]+)'),
                 g(r'error_vel_yaw:\s*([-\d.]+)'), g(r'fell_over:\s*([-\d.]+)')))
print(f"{'iter':>6} {'reward':>10} {'err_xy':>8} {'err_yaw':>8} {'fell':>6}")
step = max(1, len(rows)//12)
for r in rows[::step] + [rows[-1]]:
    print(f"{r[0]:>6} {r[1] if r[1] is not None else -1:>10.2f} {r[2] if r[2] is not None else -1:>8.3f} {r[3] if r[3] is not None else -1:>8.3f} {r[4] if r[4] is not None else -1:>6.2f}")
