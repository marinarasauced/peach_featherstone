"""
terrain.py

Date : 2026-12-26
Created by : Marina NELSON

Builds peach_featherstone distance-field terrains from a Newton model's ground shape (horizontal
plane or triangle mesh).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import newton
import warp as wp

import newton_peach_ext as ext

from .model import quat_matrix_xyzw, quat_rotate_xyzw


@wp.kernel(enable_backward=False)
def mesh_heights_kernel(
    mesh: wp.uint64,
    shape_xf: wp.transform,
    origin_x: float,
    origin_y: float,
    spacing: float,
    columns: int,
    top: float,
    depth: float,
    empty: float,
    heights: wp.array[float],
) -> None:
    """Samples terrain mesh heights on a regular grid using vertical downward rays."""
    i = wp.tid()
    x = origin_x + spacing * float(i % columns)
    y = origin_y + spacing * float(i // columns)
    inv = wp.transform_inverse(shape_xf)
    start = wp.transform_point(inv, wp.vec3(x, y, top))
    direction = wp.transform_vector(inv, wp.vec3(0.0, 0.0, -1.0))
    q = wp.mesh_query_ray(mesh, start, direction, depth)
    if q.result:
        heights[i] = top - q.t
    else:
        heights[i] = empty


@dataclass
class Terrain:
    """Device arrays of a peach distance field and its descriptor for ``newton_peach_ext.step``."""

    arrays: ext.TerrainArrays
    points: wp.array
    distances: wp.array
    heights: wp.array
    origin: tuple[float, float]
    spacing: float
    columns: int
    rows: int

    @property
    def bytes(self) -> int:
        """Total device memory occupied by the points, distances, and height arrays in bytes."""
        return (self.points.size + self.distances.size + self.heights.size) * 4


def from_heights(
    heights: wp.array,
    columns: int,
    rows: int,
    spacing: float,
    origin: tuple[float, float],
    *,
    voxel: float,
    riser: float,
    radius: float,
    margin: float = 0.05,
) -> Terrain:
    """
    Builds a distance field from a row-major height grid (``x`` along columns).

    Parameters
    ----------
    heights : wp.array
        Flat device array of ``columns * rows`` heights in meters.
    columns : int
        Number of samples along ``x``.
    rows : int
        Number of samples along ``y``.
    spacing : float
        Horizontal grid spacing in meters.
    origin : tuple[float, float]
        World-frame ``(x0, y0)`` of grid index ``(0, 0)``.
    voxel : float
        Vertical distance-field voxel size in meters.
    riser : float
        Minimum height jump treated as a vertical step edge.
    radius : float
        Largest collision sphere radius supported cleanly above the surface.
    margin : float, optional
        Vertical padding below/above the terrain bounds in meters.

    Returns
    -------
    Terrain
        Allocated device terrain buffers and native descriptor.
    """
    h = heights.numpy()
    bottom = float(h.min()) - margin
    layers = int(math.ceil((float(h.max()) + radius + margin - bottom) / voxel)) + 1
    layers = max(layers, 2)
    n_points, n_distances = ext.terrain_lengths(columns, rows, spacing, voxel, layers)
    device = heights.device
    points = wp.empty(n_points, dtype=float, device=device)
    distances = wp.empty(n_distances, dtype=float, device=device)
    stream = wp.get_stream(device)
    arrays = ext.build_terrain(
        heights.ptr,
        columns,
        rows,
        spacing,
        origin[0],
        origin[1],
        riser,
        voxel,
        bottom,
        layers,
        radius,
        points.ptr,
        distances.ptr,
        stream.cuda_stream,
    )
    wp.synchronize_stream(stream)
    return Terrain(arrays, points, distances, heights, origin, spacing, columns, rows)


def distance_field_bytes(
    columns: int,
    rows: int,
    spacing: float,
    voxel: float,
    height_range: float,
    radius: float,
    margin: float = 0.05,
) -> int:
    """Estimates the device memory required for a distance field in bytes."""
    layers = max(int(math.ceil((height_range + radius + 2 * margin) / voxel)) + 1, 2)
    n_points, n_distances = ext.terrain_lengths(columns, rows, spacing, voxel, layers)
    return 4 * (n_points + n_distances + columns * rows)


def from_model(
    model: newton.Model,
    shape: int,
    *,
    spacing: float = 0.05,
    voxel: float = 0.05,
    riser: float = 0.03,
    radius: float,
    bounds: tuple[float, float, float, float] | None = None,
    crop_margin: float | None = 1.0,
    max_bytes: int = 1 << 30,
) -> Terrain:
    """
    Samples the ground shape of a Newton model on a grid and builds its distance field.

    A plane gives a 3 x 3 grid because queries clamp to the grid. A mesh is sampled by vertical
    rays within ``bounds`` (defaulting to the mesh bounds); missed rays take the lowest mesh
    height. If ``crop_margin`` is not ``None``, the grid is cropped to points differing from the
    corner height plus ``crop_margin``, and a completely flat mesh collapses to a 3 x 3 plane.

    Parameters
    ----------
    model : newton.Model
        Newton model owning the ground shape.
    shape : int
        Index of the ground shape, or ``-1`` for a flat plane at ``z = 0``.
    spacing : float, optional
        Horizontal grid spacing in meters.
    voxel : float, optional
        Requested distance-field voxel size in meters (clamped to ``spacing``).
    riser : float, optional
        Vertical step-edge threshold in meters.
    radius : float
        Largest collision sphere radius in meters.
    bounds : tuple[float, float, float, float] | None, optional
        Optional ``(x0, y0, x1, y1)`` crop bounds for mesh sampling.
    crop_margin : float | None, optional
        Border margin retained around non-flat mesh regions, or ``None`` to disable cropping.
    max_bytes : int, optional
        Maximum allowed distance-field allocation in bytes.

    Returns
    -------
    Terrain
        Allocated device terrain buffers and native descriptor.
    """
    device = model.device
    eff_voxel = min(voxel, spacing)
    if shape < 0:
        return _flat(0.0, spacing, eff_voxel, riser, radius, device)
    gtype = int(model.shape_type.numpy()[shape])
    xf = model.shape_transform.numpy()[shape]
    if gtype == int(newton.GeoType.PLANE):
        normal = quat_rotate_xyzw(xf[3:7], np.array([0.0, 0.0, 1.0]))
        if not np.allclose(normal, [0.0, 0.0, 1.0], atol=1.0e-5):
            raise ValueError("peach supports horizontal ground planes only")
        return _flat(float(xf[2]), spacing, eff_voxel, riser, radius, device)
    if gtype == int(newton.GeoType.HFIELD):
        return _from_heightfield(model, shape, xf, spacing, voxel, riser, radius, bounds, crop_margin, max_bytes, device)
    if gtype != int(newton.GeoType.MESH):
        raise ValueError(f"peach terrain supports PLANE, HFIELD and MESH ground shapes, not type {gtype}")

    src = model.shape_source[shape]
    scale = model.shape_scale.numpy()[shape]
    if not np.allclose(scale, 1.0):
        raise ValueError("peach terrain requires a mesh scale of 1")
    vertices = np.asarray(src.vertices, dtype=np.float64)
    rot = quat_matrix_xyzw(xf[3:7])
    world = vertices @ rot.T + xf[:3]
    lo, hi = world.min(axis=0), world.max(axis=0)
    x0, y0, x1, y1 = bounds if bounds is not None else (lo[0], lo[1], hi[0], hi[1])
    columns = int(math.floor((x1 - x0) / spacing)) + 1
    rows = int(math.floor((y1 - y0) / spacing)) + 1
    mesh_id = int(model.shape_source_ptr.numpy()[shape])
    heights = wp.empty(columns * rows, dtype=float, device=device)
    top = float(hi[2]) + 1.0
    wp.launch(
        mesh_heights_kernel,
        dim=columns * rows,
        inputs=[
            wp.uint64(mesh_id),
            wp.transform(xf[:3], xf[3:7]),
            float(x0),
            float(y0),
            float(spacing),
            columns,
            top,
            float(hi[2] - lo[2]) + 2.0,
            float(lo[2]),
        ],
        outputs=[heights],
        device=device,
    )
    origin = (float(x0), float(y0))
    if crop_margin is not None:
        h = heights.numpy().reshape(rows, columns)
        flat = float(np.median([h[0, 0], h[0, -1], h[-1, 0], h[-1, -1]]))
        ys, xs = np.nonzero(np.abs(h - flat) > 1.0e-4)
        if xs.size == 0:
            return _flat(flat, spacing, eff_voxel, riser, radius, device)
        m = int(math.ceil(crop_margin / spacing))
        c0, c1 = max(int(xs.min()) - m, 0), min(int(xs.max()) + m, columns - 1)
        r0, r1 = max(int(ys.min()) - m, 0), min(int(ys.max()) + m, rows - 1)
        h = np.ascontiguousarray(h[r0:r1 + 1, c0:c1 + 1])
        origin = (float(x0) + c0 * spacing, float(y0) + r0 * spacing)
        rows, columns = h.shape
        heights = wp.array(h.reshape(-1), dtype=float, device=device)
    hv = heights.numpy()
    need = distance_field_bytes(columns, rows, spacing, eff_voxel, float(hv.max() - hv.min()), radius)
    if need > max_bytes:
        raise MemoryError(
            f"distance field of {columns} x {rows} points at voxel {eff_voxel} needs "
            f"{need / 2**30:.2f} GiB > max_bytes {max_bytes / 2**30:.2f} GiB"
        )
    return from_heights(heights, columns, rows, spacing, origin, voxel=eff_voxel, riser=riser, radius=radius)


def _resample_heightfield(h: np.ndarray, dx: float, dy: float, spacing: float) -> np.ndarray:
    """Bilinearly resamples a heightfield with non-square cells onto a square grid."""
    src_rows, src_cols = h.shape
    span_x = dx * (src_cols - 1)
    span_y = dy * (src_rows - 1)
    columns = max(2, int(math.floor(span_x / spacing)) + 1)
    rows = max(2, int(math.floor(span_y / spacing)) + 1)
    xs = np.clip(np.arange(columns, dtype=np.float64) * spacing / dx, 0.0, src_cols - 1.0)
    ys = np.clip(np.arange(rows, dtype=np.float64) * spacing / dy, 0.0, src_rows - 1.0)
    ix = np.clip(np.floor(xs).astype(np.int64), 0, src_cols - 2)
    iy = np.clip(np.floor(ys).astype(np.int64), 0, src_rows - 2)
    fx = (xs - ix)[None, :]
    fy = (ys - iy)[:, None]
    h00 = h[iy[:, None], ix[None, :]]
    h01 = h[iy[:, None], ix[None, :] + 1]
    h10 = h[iy[:, None] + 1, ix[None, :]]
    h11 = h[iy[:, None] + 1, ix[None, :] + 1]
    return ((1.0 - fy) * ((1.0 - fx) * h00 + fx * h01) + fy * ((1.0 - fx) * h10 + fx * h11)).astype(np.float32)


def _from_heightfield(
    model: newton.Model,
    shape: int,
    xf: np.ndarray,
    spacing: float,
    voxel: float,
    riser: float,
    radius: float,
    bounds: tuple[float, float, float, float] | None,
    crop_margin: float | None,
    max_bytes: int,
    device: wp.DeviceLike,
) -> Terrain:
    if not np.allclose(quat_matrix_xyzw(xf[3:7]), np.eye(3), atol=1.0e-5):
        raise ValueError("peach terrain requires unrotated heightfields")
    scale = model.shape_scale.numpy()[shape]
    if not np.allclose(scale, 1.0):
        raise ValueError("peach terrain requires a heightfield scale of 1")
    hf = model.shape_source[shape]
    rows, columns = int(hf.nrow), int(hf.ncol)
    h = (
        float(xf[2])
        + float(hf.min_z)
        + np.asarray(hf.data, dtype=np.float32).reshape(rows, columns) * float(hf.max_z - hf.min_z)
    )
    hx, hy = float(hf.hx), float(hf.hy)
    x0, y0 = float(xf[0]) - hx, float(xf[1]) - hy
    dx = 2.0 * hx / (columns - 1)
    dy = 2.0 * hy / (rows - 1)
    if abs(dx - dy) <= 1.0e-5:
        grid_spacing = dx
    else:
        grid_spacing = float(spacing)
        h = _resample_heightfield(h, dx, dy, grid_spacing)
        rows, columns = h.shape
    if bounds is not None:
        bx0, by0, bx1, by1 = bounds
        c0 = max(0, int(math.floor((bx0 - x0) / grid_spacing)))
        c1 = min(columns - 1, int(math.ceil((bx1 - x0) / grid_spacing)))
        r0 = max(0, int(math.floor((by0 - y0) / grid_spacing)))
        r1 = min(rows - 1, int(math.ceil((by1 - y0) / grid_spacing)))
        if c1 <= c0 or r1 <= r0:
            raise ValueError(f"heightfield bounds {bounds} lie outside the heightfield extent")
        h = np.ascontiguousarray(h[r0:r1 + 1, c0:c1 + 1])
        x0 += c0 * grid_spacing
        y0 += r0 * grid_spacing
        rows, columns = h.shape
    eff_voxel = min(voxel, grid_spacing)
    origin = (float(x0), float(y0))
    if crop_margin is not None:
        flat = float(np.median([h[0, 0], h[0, -1], h[-1, 0], h[-1, -1]]))
        ys, xs = np.nonzero(np.abs(h - flat) > 1.0e-4)
        if xs.size == 0:
            return _flat(flat, grid_spacing, eff_voxel, riser, radius, device)
        m = int(math.ceil(crop_margin / grid_spacing))
        c0, c1 = max(int(xs.min()) - m, 0), min(int(xs.max()) + m, columns - 1)
        r0, r1 = max(int(ys.min()) - m, 0), min(int(ys.max()) + m, rows - 1)
        h = np.ascontiguousarray(h[r0:r1 + 1, c0:c1 + 1])
        origin = (float(x0) + c0 * grid_spacing, float(y0) + r0 * grid_spacing)
        rows, columns = h.shape
    need = distance_field_bytes(columns, rows, grid_spacing, eff_voxel, float(h.max() - h.min()), radius)
    if need > max_bytes:
        raise MemoryError(
            f"distance field of {columns} x {rows} points at voxel {eff_voxel} needs "
            f"{need / 2**30:.2f} GiB > max_bytes {max_bytes / 2**30:.2f} GiB"
        )
    heights = wp.array(np.ascontiguousarray(h, dtype=np.float32).reshape(-1), dtype=float, device=device)
    return from_heights(heights, columns, rows, grid_spacing, origin, voxel=eff_voxel, riser=riser, radius=radius)


def _flat(z: float, spacing: float, voxel: float, riser: float, radius: float, device: wp.DeviceLike) -> Terrain:
    heights = wp.full(9, z, dtype=float, device=device)
    return from_heights(heights, 3, 3, spacing, (-spacing, -spacing), voxel=voxel, riser=riser, radius=radius)
