"""Volume and topology measurements on triangle meshes (metres in, millilitres out)."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def mesh_volume_ml(v, t) -> float:
    """Signed volume of a closed mesh by the divergence theorem."""
    v = v - v.mean(0)
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6 * 1e6)


def open_edge_fraction(v, t) -> float:
    """Fraction of edges not shared by exactly two triangles (0 = watertight)."""
    _, i = np.unique(v, axis=0, return_inverse=True)
    t = i.ravel()[t]
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    _, n = np.unique(e, axis=0, return_counts=True)
    return float((n != 2).mean())


def _surface_points(v, t, spacing):
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    longest = np.max([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)], 0)
    n = np.maximum(1, np.ceil(longest / spacing).astype(int))
    out = []
    for k in np.unique(n):
        s = n == k
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        keep = i + j <= k
        u, w = (i[keep] / k)[None, :, None], (j[keep] / k)[None, :, None]
        out.append((a[s, None] * (1 - u - w) + b[s, None] * u + c[s, None] * w).reshape(-1, 3))
    return np.concatenate(out)


def enclosed_volume_ml(meshes, h=0.0015, seal=1) -> float:
    """Volume enclosed by a group of surfaces that need not be closed or disjoint.

    Marks every voxel the surfaces touch, closes gaps up to `seal` voxels,
    fills what cannot be reached from outside, then removes the half of the
    surface layer that lies outside. Cavities inside the group count as filled.
    """
    pts = np.concatenate([_surface_points(v, t, h / 2) for v, t in meshes])
    lo = pts.min(0) - (seal + 2) * h
    ijk = np.floor((pts - lo) / h).astype(int)
    grid = np.zeros(ijk.max(0) + seal + 3, bool)
    grid[tuple(ijk.T)] = True
    closed = ndimage.binary_closing(grid, iterations=seal) if seal else grid
    solid = ndimage.binary_fill_holes(closed)
    # surface voxels facing the outside are on average half inside
    outside = ~solid
    shell = solid & ndimage.binary_dilation(outside, structure=np.ones((3, 3, 3), bool)) & grid
    return float((solid.sum() - 0.5 * shell.sum()) * h**3 * 1e6)


def body_field(v, t, h=0.002):
    """Signed distance (m, positive outside) to the filled body, from its skin mesh.

    The skin is a thin shell joined at its openings, so "inside the mesh" is not
    "inside the body"; the shell is voxelized and filled instead.
    Returns (field, origin, h).
    """
    pts = np.concatenate([np.unique(np.floor(_surface_points(v, t[k:k + 8000], h / 2) / h).astype(np.int64), axis=0)
                          for k in range(0, len(t), 8000)])
    lo = pts.min(0) - 6
    grid = np.zeros(pts.max(0) - lo + 7, bool)
    grid[tuple((pts - lo).T)] = True
    body = ndimage.binary_fill_holes(ndimage.binary_closing(grid, iterations=3))
    sd = ndimage.distance_transform_edt(~body, sampling=h).astype(np.float32)
    sd -= ndimage.distance_transform_edt(body, sampling=h).astype(np.float32)
    return sd, lo * h, h


def sample_field(field, x):
    sd, lo, h = field
    return ndimage.map_coordinates(sd, ((x - lo) / h - 0.5).T, order=1, mode="nearest")
