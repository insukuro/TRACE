"""Perspective sphere rasterizer. All overlays live in the display layer."""
from functools import lru_cache
from typing import Literal, overload
from math import ceil, floor, pi, radians, tan
import numpy as np
import cv2
from .simulation import axes, angle, dot

W, H = 640, 360


def focal(fov):
    return W/2/tan(radians(fov)/2)


def project(v, basis, f):
    z = dot(basis[2], v)
    if z <= 1e-6:
        return None
    return (W/2+f*dot(basis[0], v)/z, H/2-f*dot(basis[1], v)/z)


def unproject(x, y, basis, f):
    return angle(tuple(a*(x-W/2)/f+b*(H/2-y)/f+c for a, b, c in zip(*basis)))


@lru_cache(8)
def background(mode):
    rgb = np.full((H, W, 3), (21, 31, 45), np.uint8)
    if mode == "Сетка":
        rgb[::32, :] = rgb[:, ::32] = (34, 48, 66)
    if mode == "Текстура":
        rgb += cv2.resize(np.random.default_rng(42).integers(0, 30,
                          (60, 100, 1), dtype=np.uint8), (W, H))[:, :, None]
    return rgb


def grid_phase(aim, f):
    # Integer number of cells around the horizon keeps the seam at ±180° continuous.
    cells = max(1, round(2*pi*f/32))
    return tuple(round(a*cells*32/360) % 32 for a in reversed(aim))


def clean_background(mode, aim, f):
    if mode != "Сетка":
        return background(mode).copy()
    dx, dy = grid_phase(aim, f)
    rgb = background("Однотонный").copy()
    rgb[(-dy) % 32::32, :] = rgb[:, (-dx) % 32::32] = (34, 48, 66)
    return rgb


@overload
def render(balls, aim, cfg, truth: Literal[False] = False) -> np.ndarray: ...


@overload
def render(balls, aim, cfg, truth: Literal[True]) -> tuple[np.ndarray, dict]: ...


def render(balls, aim, cfg, truth=False):
    basis = axes(*aim)
    f = focal(cfg["fov"])
    rgb = clean_background(cfg["background"], aim, f)
    color = np.array(bytes_to_rgb(cfg["color"]))
    labels = np.full((H, W), -1, np.int32) if truth else None
    centers = {}
    depth = None
    for i, v, r in balls:
        x, y, z = [dot(a, v) for a in basis]
        if z <= r:
            continue
        point = project(v, basis, f)
        if point is None:
            continue
        cx, cy = point
        rad = f*r/(z-r)*(1+max(abs(x), abs(y))/z)
        l, u = max(0, floor(cx-rad)), max(0, floor(cy-rad))
        h, b = min(W, ceil(cx+rad+1)), min(H, ceil(cy+rad+1))
        if h <= l or b <= u:
            continue
        dy, dx = np.ogrid[u:b, l:h]
        dx = (dx-W/2)/f
        dy = (H/2-dy)/f
        a = 1+dx*dx+dy*dy
        q = x*dx+y*dy+z
        discr = q*q-a*(dot(v, v)-r*r)
        mask = discr >= 0
        root = np.sqrt(discr.clip(min=0))
        if len(balls) > 1:
            if depth is None:
                depth = np.full((H, W), np.inf, np.float32)
            local = depth[u:b, l:h]
            dist = (q-root)/a
            mask &= dist < local
            local[mask] = dist[mask]
        shade = .70+.30*root[mask]/(r*np.sqrt(a[mask]))
        rgb[u:b, l:h][mask] = (shade[:, None]*color).clip(0, 255)
        if labels is not None:
            labels[u:b, l:h][mask] = i
            centers[i] = (cx, cy, f*r/z)
    if labels is not None:
        return rgb, {i: p for i, p in centers.items() if (labels == i).any()}
    return rgb


def bytes_to_rgb(color):
    return tuple(bytes.fromhex(color.lstrip("#")))
