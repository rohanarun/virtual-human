"""The 3D anatomy shipped to the browser: format, tissue mapping, orientation and organ size."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from vh.anatomy import decode, encode, enclosed_volume_ml, mesh_volume_ml, open_edge_fraction
from vh.anatomy.mapping import LAYERS
from vh.body.physiology import _ICRP89, TISSUES

WEB = Path(__file__).resolve().parents[1] / "web" / "data"


@pytest.fixture(scope="module", params=["male", "female"])
def body(request):
    head, parts = decode((WEB / f"anatomy_{request.param}.bin.gz").read_bytes())
    return request.param, head, parts


@pytest.fixture(scope="module")
def male():
    return decode((WEB / "anatomy_male.bin.gz").read_bytes())[1]


def sphere(r, n=48):
    a, b = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, 2 * n, endpoint=False), indexing="ij")
    v = r * np.stack([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(2 * n), indexing="ij")
    k = lambda i, j: (i * 2 * n + j % (2 * n)).ravel()
    return v, np.concatenate([np.stack([k(i, j), k(i + 1, j), k(i + 1, j + 1)], 1), np.stack([k(i, j), k(i + 1, j + 1), k(i, j + 1)], 1)])


def test_volume_measures_against_exact_sphere():
    v, t = sphere(0.05)
    exact = 4 / 3 * np.pi * 0.05**3 * 1e6
    assert mesh_volume_ml(v, t) == pytest.approx(exact, rel=5e-3)
    assert enclosed_volume_ml([(v, t)]) == pytest.approx(exact, rel=1e-2)
    # still right when the surface is not closed
    assert enclosed_volume_ml([(v, np.delete(t, 2000, 0))]) == pytest.approx(exact, rel=1e-2)


def test_codec_round_trip():
    rng = np.random.default_rng(0)
    parts = []
    for k in range(3):
        q = np.unique(rng.integers(-9000, 17000, (400, 3)), axis=0)
        t = np.stack([rng.choice(len(q), 3, replace=False) for _ in range(700)])
        parts.append(({"name": f"p{k}"}, q, t))
    head, back = decode(encode(parts, {"sex": "x"}))
    assert head["sex"] == "x"
    for (_, q, t), (_, v, s) in zip(parts, back):
        np.testing.assert_allclose(v[s], q[t] * head["grid_m"], atol=1e-12)


def test_shipped_file_matches_reference_hash(body):
    """web/test_engines.mjs compares the JavaScript decoder with the same hashes."""
    sex, head, parts = body
    ref = json.loads((WEB / "anatomy_reference.json").read_text())[sex]
    v0 = np.cumsum([0] + [len(v) for _, v, _ in parts[:-1]])
    pos = np.concatenate([np.round(v / head["grid_m"]) for _, v, _ in parts]).astype("<i2")
    idx = np.concatenate([t + o for (_, _, t), o in zip(parts, v0)]).astype("<u4")
    assert hashlib.sha256(pos.tobytes()).hexdigest() == ref["positions_sha256"]
    assert hashlib.sha256(idx.tobytes()).hexdigest() == ref["indices_sha256"]


def test_every_structure_has_a_known_tissue_and_layer(body):
    sex, _, parts = body
    tissues = {p["tissue"] for p, _, _ in parts}
    assert tissues <= set(TISSUES) | {"arterial", "venous"}
    assert {p["layer"] for p, _, _ in parts} <= set(LAYERS)
    missing = set(TISSUES) - tissues
    assert missing == ({"adipose"} if sex == "male" else set())


def test_body_is_not_mirrored(body):
    """Patient's left is +x: liver on the right, spleen and heart on the left."""
    _, _, parts = body
    x = lambda t: np.vstack([v for p, v, _ in parts if p["tissue"] == t])[:, 0].mean()
    assert x("liver") < -0.02 and x("spleen") > 0.05 and x("heart") > 0.01


def test_head_is_up_and_face_is_forward(male):
    c = {p["name"]: v.mean(0) for p, v, _ in male}
    assert c["Mandible"][1] > c["Sacrum"][1] > c["Left patella"][1]
    assert c["Mandible"][2] > c["Occipital bone"][2]
    assert c["Left patella"][0] > 0 > c["Right patella"][0]


def test_structures_the_source_viewer_files_under_the_wrong_system(male):
    t = {p["name"]: p["tissue"] for p, _, _ in male}
    for m in ("Right tibialis anterior", "Left fibularis longus", "Right subscapularis"):
        assert t[m] == "muscle"
    assert {p["tissue"] for p, _, _ in male if p["name"].startswith("Liver, segment")} == {"liver"}
    # oxygenation, not vessel type
    assert t["Pulmonary trunk"] == t["Right pulmonary artery"] == t["Cavity of right ventricle"] == "venous"
    assert t["Ascending aorta"] == t["Cavity of left ventricle"] == "arterial"
    assert t["Left lateral ventricle"] == "rest"      # of the brain, not the heart


def test_male_meshes_are_closed(male):
    assert np.mean([open_edge_fraction(v, t) == 0 for _, v, t in male if len(t) > 100]) > 0.7
    assert np.mean([p["solid"] for p, _, _ in male]) > 0.99
    assert all(mesh_volume_ml(v, t) > 0 for p, v, t in male if p["solid"] and len(t) > 200)


@pytest.mark.parametrize("tissue,density", [("kidney", 1.05), ("spleen", 1.06), ("heart", 1.05), ("skin", 1.09), ("muscle", 1.05), ("bone", 1.3), ("pancreas", 1.05)])
def test_male_organ_volumes_within_twofold_of_icrp89(male, tissue, density):
    ml = sum(mesh_volume_ml(v, t) for p, v, t in male if p["tissue"] == tissue)
    ratio = ml * (1.76 / 1.7194) ** 3 / (_ICRP89["male"]["mass"][tissue] / density * 1000)
    assert 0.5 < ratio < 2.0


def test_male_liver_and_brain_close_to_icrp89(male):
    for tissue, density in (("liver", 1.05), ("brain", 1.04)):
        ml = enclosed_volume_ml([(v, t) for p, v, t in male if p["tissue"] == tissue])
        assert ml * (1.76 / 1.7194) ** 3 == pytest.approx(_ICRP89["male"]["mass"][tissue] / density * 1000, rel=0.25)
