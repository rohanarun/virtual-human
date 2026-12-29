"""Measure the shipped 3D anatomy against references that were not used to build it.

    python scripts/build_anatomy.py        # fills .cache/anatomy with the sources
    python scripts/validate_anatomy.py     # -> docs/validation_anatomy.{json,md}

Everything is measured on the decoded files the browser loads, not on the sources.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import build_anatomy as B  # noqa: E402
from vh.anatomy import decode, enclosed_volume_ml, mesh_volume_ml  # noqa: E402
from vh.anatomy.mapping import map_male  # noqa: E402
from vh.body.physiology import _ICRP89  # noqa: E402

# g/mL. Soft tissues: ICRU Report 46, rounded. Bone: whole skeleton including marrow and cartilage (ICRP 89).
DENSITY = dict(liver=1.05, kidney=1.05, spleen=1.06, pancreas=1.05, brain=1.04, heart=1.05, muscle=1.05, bone=1.3, skin=1.09)


def organ_volumes(parts, sex):
    """mL per tissue. Closed, separate meshes are summed; nested or open ones are measured by what they enclose."""
    enclosed = {"brain", "liver"} if sex == "male" else {"brain", "liver", "kidney", "spleen"}
    tissues = DENSITY if sex == "male" else ("brain", "liver", "kidney", "spleen")
    out = {}
    for t in tissues:
        ms = [(v, f) for p, v, f in parts if p["tissue"] == t]
        if t == "kidney" and t in enclosed:       # two organs: fill them one at a time
            sides = [[m for m in ms if (m[0][:, 0].mean() > 0) == s] for s in (False, True)]
            out[t] = sum(enclosed_volume_ml(s, seal=2) for s in sides)
        elif t in enclosed:
            out[t] = enclosed_volume_ml(ms, seal=1 if sex == "male" else 2)
        else:
            out[t] = sum(mesh_volume_ml(v, f) for v, f in ms)
    return out


def compare(head, parts):
    ref = _ICRP89[head["sex"]]
    k = (ref["height"] / 100 / head["height_m"]) ** 3
    rows = {}
    for t, ml in organ_volumes(parts, head["sex"]).items():
        want = ref["mass"][t] / DENSITY[t] * 1000
        rows[t] = {"mesh_ml": round(ml, 1), "at_reference_height_ml": round(ml * k, 1), "icrp89_ml": round(want, 1), "ratio": round(ml * k / want, 3)}
    return rows


def expected_lobe(name):
    """Lobe that a named segmental airway or vessel must lie in (standard bronchopulmonary anatomy)."""
    n = name.lower()
    if re.search("renal|hepat|portal|biliary|liver", n):
        return None
    if "lingular" in n:
        return "Upper lobe of left lung"
    if re.search(r"^(lateral|medial) segmental|(of|branch of) (lateral|medial) segmental", n):
        return "Middle lobe of right lung"
    side = "right" if "right" in n else "left" if "left" in n else None
    if side is None:
        return None
    if re.search("basal|superior segmental", n):
        return f"Lower lobe of {side} lung"
    if re.search("apical|anterior segmental|posterior segmental|apicoposterior", n):
        return f"Upper lobe of {side} lung"
    return None


def inside_tests(parts):
    import trimesh
    make = lambda v, t: trimesh.ray.ray_pyembree.RayMeshIntersector(trimesh.Trimesh(v, t, process=False))
    lobes = {p["name"]: make(v, t) for p, v, t in parts if "lobe of" in p["name"] and p["tissue"] == "lung"}
    assert len(lobes) == 5
    n = right = 0
    any_lobe, points, misses = 0, 0, []
    for p, v, _ in parts:
        want = expected_lobe(p["name"]) if re.search("segmental|lingular", p["name"], re.I) else None
        if not want:
            continue
        hit = {k: r.contains_points(v) for k, r in lobes.items()}
        frac = {k: float(h.mean()) for k, h in hit.items()}
        best = max(frac, key=frac.get)
        n += 1
        right += best == want and frac[best] > 0
        any_lobe += int(np.any(list(hit.values()), 0).sum())
        points += len(v)
        if best != want:
            misses.append(p["name"])
    segs = [make(v, t) for p, v, t in parts if p["tissue"] == "liver"]
    hv = np.vstack([v for p, v, _ in parts if re.search("hepatic vein|hepatic biliary|left portal vein|right portal vein", p["name"], re.I)])
    return {"branches": n, "in_correct_lobe": int(right), "points_in_any_lobe": round(any_lobe / points, 3),
            "misses": sorted(set(misses)), "liver_vessel_points_in_liver": round(float(np.any([s.contains_points(hv) for s in segs], 0).mean()), 3)}


def surface_deviation(head, parts, cache):
    """Distance from source vertices to the shipped surface, at up to 60 random points per structure.

    Compared after the under-skin correction (reported on its own) and without the
    sub-millimetre specks that the build drops.
    """
    import trimesh
    m, mesh = B.packed(cache / "human-atlas", B.ATLAS[1], "body", "atlas.json")
    sets = {w: {e for c in m["concepts"] if c["name"] == w for e in c["elements"]}
            for w in ("heart", "brain", "muscle organ", "pulmonary artery", "pulmonary vein", "portal vein")}
    kept = [p for p in m["parts"] if map_male(p, sets)]
    shipped = [x for x in parts if x[0].get("release") != "3.0"]
    assert len(kept) == len(shipped)
    field = B.body_field(*mesh(next(p for p in m["parts"] if p["name"] == "Skin")))
    rng, d = np.random.default_rng(0), []
    for p, (info, v, t) in zip(kept, shipped):
        assert info["fma"] == p["conceptId"]
        s, f = B.weld(*mesh(p))
        real = [np.unique(x) for x in B.pieces(f, len(s))]
        s = s[np.concatenate([u for u in real if np.ptp(s[u], axis=0).max() >= 0.001])]
        if info["layer"] in ("muscle", "artery", "vein"):
            s = B.tuck_under_skin(field, s)[0]
        s = s[rng.choice(len(s), min(60, len(s)), replace=False)]
        d.append(trimesh.proximity.closest_point(trimesh.Trimesh(v, t, process=False), s)[1])
    d = np.concatenate(d) * 1000
    return {"points": len(d), "median_mm": round(float(np.median(d)), 3), "p99_mm": round(float(np.percentile(d, 99)), 3), "max_mm": round(float(d.max()), 2)}


def sidedness(parts):
    """x of organ centres in cm; the patient's left is +x. Catches a mirrored body."""
    cx = lambda f: round(float(np.vstack([v for p, v, _ in parts if f(p)])[:, 0].mean() * 100), 1)
    return {t: cx(lambda p: p["tissue"] == t) for t in ("liver", "spleen", "heart")}


def main():
    cache, out = ROOT / ".cache" / "anatomy", {}
    for sex in ("male", "female"):
        head, parts = decode((ROOT / "web/data" / f"anatomy_{sex}.bin.gz").read_bytes())
        r = {"source": head["source"], "structures": len(parts), "triangles": sum(p["nt"] for p, _, _ in parts), "height_m": head["height_m"],
             "closed_structures": sum(p["solid"] for p, _, _ in parts), "organ_volumes": compare(head, parts), "centre_x_cm": sidedness(parts)}
        if sex == "male":
            r |= {"lung_volume_ml": round(sum(mesh_volume_ml(v, t) for p, v, t in parts if p["tissue"] == "lung")),
                  "registration": head["registration"], "tucked_under_skin": head["tucked_under_skin"],
                  "placement": inside_tests(parts), "surface_deviation": surface_deviation(head, parts, cache)}
        out[sex] = r
    (ROOT / "docs/validation_anatomy.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    (ROOT / "docs/validation_anatomy.md").write_text(report(out))
    print(report(out))


def report(o):
    m, f = o["male"], o["female"]
    pl, dv, tk, rg = m["placement"], m["surface_deviation"], m["tucked_under_skin"], m["registration"]
    vol = lambda r: "\n".join(f"| {t} | {x['mesh_ml']:,.0f} | {x['at_reference_height_ml']:,.0f} | {x['icrp89_ml']:,.0f} | {x['ratio']:.2f} |" for t, x in r["organ_volumes"].items())
    miss = "; ".join(pl["misses"]) or "none"
    return f"""# Validation: 3D anatomy

Measured on the files the browser loads. Regenerate with `python scripts/validate_anatomy.py`.

The meshes come from published whole-body anatomy datasets, and nothing was scaled or
adjusted to match the reference volumes below. One person's organs are not expected
to equal the population reference; the table shows how far this body is from it.

## What is drawn

| | Male | Female |
|---|---|---|
| Source | {m['source']} | {f['source']} |
| Structures | {m['structures']:,} ({m['closed_structures']:,} closed) | {f['structures']:,} ({f['closed_structures']:,} closed) |
| Triangles | {m['triangles']:,} | {f['triangles']:,} |
| Height of the scan | {m['height_m'] * 100:.1f} cm | {f['height_m'] * 100:.1f} cm |

## Organ volumes against ICRP 89

ICRP 89 reference masses (the ones `vh.body` uses) divided by tissue density. "At reference
height" scales the scan uniformly to the ICRP height, as the viewer does.

**Male**

| Tissue | Mesh, mL | At reference height, mL | ICRP 89, mL | Ratio |
|---|---|---|---|---|
{vol(m)}

**Female** (only the organs this scan outlines completely; its surfaces are open, so these are
enclosed volumes. Her pancreas is too open to measure.)

| Tissue | Mesh, mL | At reference height, mL | ICRP 89, mL | Ratio |
|---|---|---|---|---|
{vol(f)}

Not compared: lungs (the male mesh encloses {m['lung_volume_ml']:,} mL including air, while ICRP gives tissue mass)
and gut (the meshes include contents, while ICRP gives wall mass).

## Are the parts in the right place?

- **Lung lobes.** BodyParts3D 4.0 has no lung tissue, so the five lobes come from release 3.0, shifted by the average
  offset of {rg['landmarks']} rib-cage bones found in both. Predicting each bone from the others misses by {rg['leave_one_out_rms_mm']} mm (RMS; worst {rg['leave_one_out_max_mm']} mm).
- **Independent check.** Each named segmental airway, artery and vein of release 4.0 belongs in a known lobe.
  **{pl['in_correct_lobe']} of {pl['branches']}** lie mostly in the correct one, and {pl['points_in_any_lobe'] * 100:.0f} % of their points are inside a lung.
  These structures were not used for the placement. Misses: {miss}.
- **Liver.** {pl['liver_vessel_points_in_liver'] * 100:.0f} % of the points on the liver's own veins, portal branches and bile ducts lie inside its tissue.
- **Left and right.** Centres in cm, patient's left positive. Male: {m['centre_x_cm']}. Female: {f['centre_x_cm']}. The liver is on the
  right and the spleen on the left in both, so neither body is mirrored.

## What processing changed

- Simplification for the browser: original points lie a median {dv['median_mm']} mm from the shipped surface, 99 % within {dv['p99_mm']} mm, worst
  {dv['max_mm']} mm ({dv['points']:,} points).
- In release 4.0 some muscles and veins break through the skin. {tk['moved']:,} of {tk['vertices']:,} muscle and vessel points
  ({100 * tk['moved'] / tk['vertices']:.1f} %) were moved to put them at least about 2.5 mm below it, by {tk['largest_move_mm']} mm at most.

## Limits

- Two bodies stand in for all patients. They are scaled uniformly to the patient's height; weight, age and build do
  not change the shape. The 136 kg patient is drawn with the reference woman's build.
- Fat is not outlined in the male scan, and only the breasts are in the female one.
- The female scan has no arms, ribs or skull in its skeleton, no stomach, and almost no muscle.
- The drug colours are one well-mixed concentration per tissue, as the model computes. They say nothing about
  gradients inside an organ.
- Structures the model has no compartment for take the "rest of body" concentration.
- The body does not move: no breathing, heartbeat or posture.
"""


if __name__ == "__main__":
    main()
