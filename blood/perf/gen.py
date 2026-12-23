# Writes the benchmark inputs into the directory given: the same bytes every time.
import json, math, os, random, struct, sys

out = sys.argv[1]
os.makedirs(out, exist_ok=True)

def surface(r):
    """One sample of a room: floor, four walls, a column and a box, with its normal."""
    k = r.random()
    if k < 0.35:
        return (r.uniform(-4, 4), r.uniform(-3, 3), 0.0), (0, 0, 1)
    if k < 0.70:
        s = r.randrange(4)
        z = r.uniform(0, 2.5)
        if s < 2:
            y = -3.0 if s == 0 else 3.0
            return (r.uniform(-4, 4), y, z), (0, 1 if s == 0 else -1, 0)
        x = -4.0 if s == 2 else 4.0
        return (x, r.uniform(-3, 3), z), (1 if s == 2 else -1, 0, 0)
    if k < 0.85:
        a = r.uniform(0, 2 * math.pi)
        return (1.5 + 0.4 * math.cos(a), 0.5 + 0.4 * math.sin(a), r.uniform(0, 2.0)), (math.cos(a), math.sin(a), 0)
    f = r.randrange(5)
    u, v = r.random(), r.random()
    if f == 0:
        return (-2.5 + u, -1.5 + v, 1.0), (0, 0, 1)
    if f < 3:
        return (-2.5 + u, -1.5 + (f - 1), v), (0, -1 if f == 1 else 1, 0)
    return (-2.5 + (f - 3), -1.5 + u, v), (-1 if f == 3 else 1, 0, 0)

HEADER = ("ply\nformat %s 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n"
          "property float nx\nproperty float ny\nproperty float nz\n"
          "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")

def cloud(name, n, seed, noise=0.004, ascii=False):
    r = random.Random(seed)
    rec = struct.Struct("<6f3B")
    with open(os.path.join(out, name), "wb") as f:
        f.write((HEADER % ("ascii" if ascii else "binary_little_endian", n)).encode())
        chunk = []
        for i in range(n):
            p, q = surface(r)
            p = [c + r.gauss(0, noise) for c in p]
            rgb = (int((p[0] + 5) * 25) & 255, int((p[1] + 4) * 30) & 255, int(p[2] * 90 + 20) & 255)
            if ascii:
                chunk.append(("%.5f %.5f %.5f %.5f %.5f %.5f %d %d %d\n" % (*p, *q, *rgb)).encode())
            else:
                chunk.append(rec.pack(*p, *q, *rgb))
            if len(chunk) == 65536:
                f.write(b"".join(chunk))
                chunk = []
        f.write(b"".join(chunk))

cloud("big.ply", 3_000_000, 1)
cloud("mid.ply", 120_000, 2)
cloud("ref.ply", 120_000, 3)
cloud("cad.ply", 250_000, 4)
cloud("ascii.ply", 300_000, 5, ascii=True)

r = random.Random(7)
walls, rooms, columns = [], [], []
for i in range(60):
    for j in range(60):
        x, y = i * 6.0, j * 5.0
        rooms.append({"id": "r%d-%d" % (i, j), "polygon": [[x, y], [x + 5.8, y], [x + 5.8, y + 4.8], [x, y + 4.8]],
                      "heightM": 3.0})
        walls.append({"a": [x, y], "b": [x + 5.8, y], "openings": [{"kind": "door", "offsetM": 1.0, "widthM": 0.9}]})
        walls.append({"a": [x, y], "b": [x, y + 4.8], "openings": []})
        if (i + j) % 7 == 0:
            columns.append({"center": [x + 2.9, y + 2.4], "radiusM": 0.3})
with open(os.path.join(out, "plan.json"), "w") as f:
    json.dump({"name": "grid", "rooms": rooms, "walls": walls, "columns": columns}, f)
