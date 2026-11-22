"""Camera arithmetic in the Rust engine's order of operations (``multiview/camera.rs``), over the
same :class:`animalpose.multiview.camera.Camera`. ``Camera.project`` multiplies matrices, whose
rounding can differ from the scalar sums here by an ulp; the assay rules compare against
thresholds, so they use these.
"""

from __future__ import annotations

import numpy as np

from animalpose.multiview.camera import Camera


def project(cam: Camera, X) -> np.ndarray:
    """``Camera::project`` for points ``(..., 3)``: pixels ``(..., 2)``."""
    X = np.asarray(X, np.float64)
    r, t, k = cam.R, cam.t, cam.K
    x, y, z = X[..., 0], X[..., 1], X[..., 2]
    c0 = r[0, 0] * x + r[0, 1] * y + r[0, 2] * z + t[0]
    c1 = r[1, 0] * x + r[1, 1] * y + r[1, 2] * z + t[1]
    c2 = r[2, 0] * x + r[2, 1] * y + r[2, 2] * z + t[2]
    zz = np.where(np.abs(c2) < 1e-9, 1e-9, c2)
    xd = _distort(cam, c0 / zz, c1 / zz)
    return np.stack([xd[0] * k[0, 0] + xd[1] * k[0, 1] + k[0, 2],
                     xd[0] * k[1, 0] + xd[1] * k[1, 1] + k[1, 2]], axis=-1)


def project1(cam: Camera, X) -> tuple[float, float]:
    p = project(cam, np.asarray(X, np.float64))
    return float(p[0]), float(p[1])


def _distort(cam: Camera, x, y):
    k1, k2, p1, p2, k3 = cam.dist
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    return (x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x),
            y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y)


def center(cam: Camera) -> tuple[float, float, float]:
    """``Camera::center``: ``-R^T t``."""
    r, t = cam.R, cam.t
    return tuple(-float(r[0, i] * t[0] + r[1, i] * t[1] + r[2, i] * t[2]) for i in range(3))


def undistort_point(cam: Camera, uv, iters: int = 10) -> tuple[float, float]:
    """``Camera::undistort_point``: one pixel to normalised, undistorted coordinates."""
    k = cam.K
    det = k[0, 0] * k[1, 1] - k[0, 1] * k[1, 0]
    inv = ((k[1, 1] / det, -k[0, 1] / det), (-k[1, 0] / det, k[0, 0] / det))
    u, v = uv[0] - k[0, 2], uv[1] - k[1, 2]
    xd = (inv[0][0] * u + inv[0][1] * v, inv[1][0] * u + inv[1][1] * v)
    if all(d == 0.0 for d in cam.dist):
        return float(xd[0]), float(xd[1])
    k1, k2, p1, p2, k3 = (float(d) for d in cam.dist)
    xn = xd
    for _ in range(iters):
        x, y = xn
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        xn = ((xd[0] - dx) / radial, (xd[1] - dy) / radial)
    return float(xn[0]), float(xn[1])


def ray(cam: Camera, xn) -> tuple[float, float, float]:
    """``mulv3(&transpose3(&R), &[x, y, 1])``: a camera ray in world coordinates."""
    r = cam.R
    v = (xn[0], xn[1], 1.0)
    return tuple(float(r[0, i] * v[0] + r[1, i] * v[1] + r[2, i] * v[2]) for i in range(3))
