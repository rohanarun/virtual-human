"""Build the 3D anatomy used by the browser demo from published scan-derived meshes.

    pip install -e ".[anatomy]"
    python scripts/build_anatomy.py            # downloads the pinned sources with git (about 200 MB)

Writes web/data/anatomy_male.bin.gz, web/data/anatomy_female.bin.gz and the hashes that
the Python and JavaScript decoders are both tested against.
Then run scripts/validate_anatomy.py and scripts/build_demo.py.

Sources and licenses: data/anatomy/ATTRIBUTION.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vh.anatomy.codec import GRID_M, decode, encode  # noqa: E402
from vh.anatomy.mapping import map_female, map_male  # noqa: E402
from vh.anatomy.measure import body_field, sample_field  # noqa: E402

ATLAS = ("https://github.com/ashemag/human-atlas", "1c38bf35c254a891200d3cedecfd57abebe83d8d")   # BodyParts3D 4.0
ATLAS_F = "e6743fa"                                                                              # HRA female v1.5
BP3 = ("https://github.com/Kevin-Mattheus-Moerman/BodyParts3D", "2c83c698788cff57f6317bddcf712e7acfbea7d8")  # 3.0
STL = "assets/BodyParts3D_data/stl/{}.stl"
# Release 4.0 has the airways and vessels of the lungs but not the lung tissue; 3.0 has it.
FROM_V3 = {"FMA7333": ("Upper lobe of right lung", "lung"), "FMA7383": ("Middle lobe of right lung", "lung"),
           "FMA7337": ("Lower lobe of right lung", "lung"), "FMA7370": ("Upper lobe of left lung", "lung"),
           "FMA7371": ("Lower lobe of left lung", "lung")}
LANDMARK = re.compile(r"^((left|right) \w+ rib|\w+ thoracic vertebra|(first|second) lumbar vertebra|body of sternum|manubrium)$", re.I)
# largest surface error allowed when simplifying, millimetres
ERROR_MM = {"skin": 0.25, "muscle": 0.6, "skeleton": 0.45, "artery": 0.2, "vein": 0.2, "organ": 0.3}


def git(*a, cwd=None):
    subprocess.run(["git", *map(str, a)], cwd=cwd, check=True, stdout=subprocess.DEVNULL)


def clone(url, dest):
    if not (dest / ".git").exists():
        git("-c", "gc.auto=0", "clone", "-q", "--filter=blob:none", "--no-checkout", url, dest)
        git("config", "gc.auto", "0", cwd=dest)


def packed(path, rev, prefix, manifest):
    """Read the source viewer's packed meshes (f32 positions, u32 indices)."""
    d = path / f"models-{prefix}"
    if not (d / "public/models" / manifest).exists():
        d.mkdir(exist_ok=True)
        names = subprocess.run(["git", "ls-tree", "-r", "--name-only", rev, "public/models"], cwd=path, check=True,
                               capture_output=True, text=True).stdout.split()
        want = [n for n in names if n.endswith(manifest) or re.search(rf"/{prefix}-\d+\.bin$", n)]
        tar = subprocess.run(["git", "archive", rev, *want], cwd=path, check=True, capture_output=True).stdout
        subprocess.run(["tar", "x", "-C", str(d)], input=tar, check=True)
    m = json.loads((d / "public/models" / manifest).read_text())
    chunks = [(d / "public/models" / c["url"].split("/")[-1]).read_bytes() for c in m["chunks"]]

    def mesh(p):
        b = chunks[p["chunk"]]
        v = np.frombuffer(b, "<f4", p["vertexCount"] * 3, p["positions"]).reshape(-1, 3).astype(float)
        return v, np.frombuffer(b, "<u4", p["indexCount"], p["indices"]).reshape(-1, 3).astype(np.int64)
    return m, mesh


def read_stl(path):
    """Binary STL, millimetres and Z-up in; metres and Y-up out."""
    b = Path(path).read_bytes()
    n = int(np.frombuffer(b, "<u4", 1, 80)[0])
    rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    v = np.frombuffer(b, rec, n, 84)["v"].reshape(-1, 3).astype(float)
    return v[:, [0, 2, 1]] * [1, 1, -1] / 1000, np.arange(3 * n).reshape(-1, 3)


def centroid(v, t):
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    w = np.einsum("ij,ij->i", a, np.cross(b, c))
    return ((a + b + c) * w[:, None]).sum(0) / 4 / w.sum()


def weld(v, t):
    q, i = np.unique(np.round(v / 1e-6).astype(np.int64), axis=0, return_inverse=True)
    t = i.ravel()[t]
    ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])
    return q * 1e-6, t[ok]


def pieces(t, n):
    """Triangles of each connected piece."""
    g = coo_matrix((np.ones(2 * len(t)), (np.r_[t[:, 0], t[:, 1]], np.r_[t[:, 1], t[:, 2]])), shape=(n, n))
    lab = connected_components(g, directed=False)[1][t[:, 0]]
    order = np.argsort(lab, kind="stable")
    return np.split(t[order], np.flatnonzero(np.diff(lab[order])) + 1)


def simplify(v, t, err_mm):
    """Fewer triangles within `err_mm`, one connected piece at a time.

    The bound also shrinks with a piece's own thickness (2 volume / area), so thin
    vessels and small detached parts keep their shape instead of collapsing.
    Specks under 1 mm across are dropped.
    """
    import meshoptimizer as mo
    v, t = weld(v, t)
    out = []
    for f in pieces(t, len(v)):
        used, idx = np.unique(f, return_inverse=True)
        w, f = v[used], idx.reshape(-1, 3)
        extent = float(np.ptp(w, axis=0).max())
        if extent < 0.001:
            continue
        a, b, c = w[f[:, 0]] - w[0], w[f[:, 1]] - w[0], w[f[:, 2]] - w[0]
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2
        thick = 2 * abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6) / max(area, 1e-12)
        err = max(min(err_mm / 1000, 0.2 * thick), 1e-5)
        src = np.ascontiguousarray(f.ravel(), np.uint32)
        wf = np.ascontiguousarray(w, np.float32)
        dst = np.zeros_like(src)
        n = mo.simplify(dst, src, wf, target_index_count=12, target_error=err / extent)
        if n < 12:
            continue
        opt = np.zeros(n, np.uint32)
        mo.optimize_vertex_cache(opt, np.ascontiguousarray(dst[:n]), vertex_count=len(w))
        out.append(used[opt.reshape(-1, 3)])
    if not out:
        return np.zeros((0, 3), np.int64), np.zeros((0, 3), np.int64)
    t = np.concatenate(out).astype(np.int64)
    # vertices that fall on the same 0.1 mm grid point become one
    uq, i = np.unique(np.round(v / GRID_M).astype(np.int64), axis=0, return_inverse=True)
    t = i.ravel()[t]
    ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])
    return uq, t[ok]


LIVER_LABEL = {"FJ2822": "Liver, segment VI/VII", "FJ2823": "Liver, segment VIII/IX"}   # one mesh, two labels in the source


def nice(p):
    name = LIVER_LABEL.get(p["id"], p["name"]).replace("Hepatovenous segment", "Liver, segment")
    return name[:1].upper() + name[1:]


def encloses(t):
    """True when every directed edge is matched by its reverse, so inside and outside are well defined."""
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    n = int(t.max()) + 1
    a, b = np.sort(e[:, 0] * n + e[:, 1]), np.sort(e[:, 1] * n + e[:, 0])
    return bool((a == b).all())


def add(parts, info, v, t):
    q, s = simplify(v, t, ERROR_MM[info["layer"]])
    if len(s) >= 4:
        parts.append(({**info, "solid": int(encloses(s))}, q, s))


def register_v3(manifest, mesh, bp3):
    """Translation from release 3.0 to 4.0 from the bones around the lungs that both contain.

    The two releases pose the spine and limbs differently, so only the rib cage
    is used. A full warp was tried and placed the lobes no better.
    """
    have = set(re.findall(r"stl/(FMA\d+)\.stl", subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", BP3[1]], cwd=bp3, check=True, capture_output=True, text=True).stdout))
    by_id = {p["id"]: p for p in manifest["parts"]}
    pairs = {c["id"]: by_id[c["elements"][0]] for c in manifest["concepts"]
             if c["id"] in have and len(c["elements"]) == 1 and LANDMARK.match(c["name"])}
    git("checkout", BP3[1], "--", *[STL.format(k) for k in [*pairs, *FROM_V3]], cwd=bp3)
    a = np.array([centroid(*read_stl(bp3 / STL.format(k))) for k in pairs])
    b = np.array([centroid(*mesh(p)) for p in pairs.values()])
    n = len(a)
    loo = [float(np.linalg.norm(a[i] + (np.delete(b - a, i, 0)).mean(0) - b[i])) * 1000 for i in range(n)]
    return (b - a).mean(0), {"landmarks": n, "leave_one_out_rms_mm": round(float(np.sqrt(np.mean(np.square(loo)))), 2),
                             "leave_one_out_max_mm": round(max(loo), 2)}


def tuck_under_skin(field, v, depth=0.0025, band=0.007):
    """Bring a structure that reaches the skin back to `depth` below it; returns (v, points moved, largest move).

    Depths between `band` and the structure's highest point are compressed, not clamped,
    so the two faces of a thin sheet stay apart. Structures already deep enough are untouched.
    """
    s = sample_field(field, v)
    top = float(s.max())
    if top <= -depth:
        return v, 0, 0.0
    want = np.where(s > -band, -band + (s + band) * (band - depth) / (top + band), s)
    v, start = v.copy(), v
    eps = np.eye(3) * field[2]
    near = np.flatnonzero(s > -band)
    for _ in range(12):
        x = v[near]
        g = np.stack([sample_field(field, x + e) - sample_field(field, x - e) for e in eps], 1)
        g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
        v[near] = x - g * np.clip(sample_field(field, x) - want[near], 0, None)[:, None]
    move = np.linalg.norm(v - start, axis=1)
    return v, int((move > 1e-4).sum()), float(move.max())


def build_male(atlas, bp3):
    m, mesh = packed(atlas, ATLAS[1], "body", "atlas.json")
    sets = {}
    for want in ("heart", "brain", "muscle organ", "pulmonary artery", "pulmonary vein", "portal vein"):
        sets[want] = {e for c in m["concepts"] if c["name"] == want for e in c["elements"]}
        assert sets[want], want
    parts, left_out = [], []
    # In release 4.0 a few muscles and veins break through the skin; put them back under it.
    field = body_field(*mesh(next(p for p in m["parts"] if p["name"] == "Skin")))
    tuck = {"vertices": 0, "moved": 0, "largest_move_mm": 0.0}
    for p in m["parts"]:
        got = map_male(p, sets)
        if got is None:
            left_out.append(p["name"])
            continue
        tissue, layer, kind = got
        v, t = mesh(p)
        if layer in ("muscle", "artery", "vein"):
            v, n, far = tuck_under_skin(field, v)
            tuck["vertices"] += len(v)
            tuck["moved"] += n
            tuck["largest_move_mm"] = round(max(tuck["largest_move_mm"], far * 1000), 2)
        add(parts, {"name": nice(p), "fma": p["conceptId"], "tissue": tissue, "layer": layer, "kind": kind}, v, t)
    shift, reg = register_v3(m, mesh, bp3)
    for fma, (name, tissue) in FROM_V3.items():
        v, t = read_stl(bp3 / STL.format(fma))
        add(parts, {"name": name, "fma": fma, "tissue": tissue, "layer": "organ", "kind": tissue, "release": "3.0"}, v + shift, t)
    return parts, {"sex": "male", "source": "BodyParts3D 4.0 (lung lobes from 3.0)",
                   "credit": "BodyParts3D, © The Database Center for Life Science", "registration": reg, "tucked_under_skin": tuck,
                   "left_out": sorted(set(left_out))}


def build_female(atlas):
    m, mesh = packed(atlas, ATLAS_F, "female", "atlas-female.json")
    parts, left_out = [], []
    for p in m["parts"]:
        got = map_female(p)
        name = p["name"] if p["name"] != "-" else re.sub(r"^(VH_F|Allen)_", "", p["id"]).replace("_", " ")
        if got is None:
            left_out.append(name)
            continue
        tissue, layer, kind = got
        add(parts, {"name": name[:1].upper() + name[1:], "tissue": tissue, "layer": layer, "kind": kind}, *mesh(p))
    return parts, {"sex": "female", "source": "Human Reference Atlas, 3D Reference Organ Set for Female v1.5",
                   "credit": "Browne & Schlehlein, HuBMAP / NLM Visible Human", "left_out": sorted(set(left_out))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=ROOT / ".cache" / "anatomy")
    args = ap.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    atlas, bp3 = args.cache / "human-atlas", args.cache / "bodyparts3d-v3"
    clone(ATLAS[0], atlas)
    clone(BP3[0], bp3)
    ref = {}
    for key, (parts, meta) in (("male", build_male(atlas, bp3)), ("female", build_female(atlas))):
        skin = next(q for i, q, _ in parts if i["kind"] == "skin" and "kin" in i["name"])
        if key == "female":
            i = next(i for i, _, _ in parts if i["kind"] == "skin")
            i["solid"] = 0          # an outline of the whole body, not a layer of skin: nothing to fill when cut
        meta["height_m"] = round(float(np.ptp(skin[:, 1])) * GRID_M, 4)
        blob = encode(parts, meta)
        (ROOT / "web" / "data" / f"anatomy_{key}.bin.gz").write_bytes(blob)
        head, back = decode(blob)
        v0 = np.cumsum([0] + [len(v) for _, v, _ in back[:-1]])
        ref[key] = {
            "positions_sha256": hashlib.sha256(np.concatenate([np.round(v / GRID_M) for _, v, _ in back]).astype("<i2").tobytes()).hexdigest(),
            "indices_sha256": hashlib.sha256(np.concatenate([t + o for (_, _, t), o in zip(back, v0)]).astype("<u4").tobytes()).hexdigest()}
        by = {}
        for i, _, t in parts:
            by[i["layer"]] = by.get(i["layer"], 0) + len(t)
        print(f"{key}: {len(parts)} structures, {sum(by.values()):,} triangles, {len(blob) / 1e6:.2f} MB, "
              f"closed {sum(i['solid'] for i, _, _ in parts)}, height {meta['height_m']} m  {by}  {meta.get('registration', '')} {meta.get('tucked_under_skin', '')}")
    (ROOT / "web/data/anatomy_reference.json").write_text(json.dumps(ref, indent=1) + "\n")


if __name__ == "__main__":
    main()
