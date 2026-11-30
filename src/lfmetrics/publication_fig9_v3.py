from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .beam_metrics import weighted_percentile
from .constants import E_CHARGE_C
from .field_slices import MeshPlaneData, read_mesh_plane
from .publication_particles import (
    PublicationParticleFrame,
    read_publication_particle_frame,
    read_tracked_particle_ids,
    _select_particle_plane_with_membership,
)
from .wake_fields import _assert_plane_compatible


PUBLICATION_FIG9_SCHEMA = "multichannel_publication_fig9_snapshot_v3"


@dataclass(frozen=True)
class PublicationFig9SnapshotResult:
    step: int
    time_s: float
    output_png: str
    manifest_json: str
    particle_h5: str
    field_h5: str
    tracked_ids_npy: str
    n_electrons_total: int
    n_tracked_requested: int
    n_tracked_present: int
    n_tracked_missing: int
    tracked_charge_present_pC: float
    center_x_m: float
    center_y_m: float
    center_z_m: float
    z_front_grid_m: float
    center_xi_grid_m: float
    xi_limits_m: tuple[float, float]
    x_limits_m: tuple[float, float]
    y_limits_m: tuple[float, float]
    background_slab_half_width_m: float
    max_background_points_per_panel: int
    n_background_xz_available: int
    n_background_xz_plotted: int
    n_background_yz_available: int
    n_background_yz_plotted: int
    n_background_xy_available: int
    n_background_xy_plotted: int
    n_tracked_xz_plotted: int
    n_tracked_yz_plotted: int
    n_tracked_xy_plotted: int
    ez_color_limit_TV_m: float
    magnetic_color_min_kT: float
    magnetic_color_max_kT: float
    energy_color_min_MeV: float
    energy_color_max_MeV: float
    field_slice_method: str
    field_background_record: str
    field_background_unit: str
    xy_vector_overlay: str
    background_particle_mode: str
    tracked_particle_mode: str
    background_sampling: str
    particle_marker_size_mode: str
    quiver_representation: str


def _validated_positive_finite(name: str, value: float) -> float:
    result = float(value)
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _validated_percentile(name: str, value: float) -> float:
    result = float(value)
    if not np.isfinite(result) or result <= 0.0 or result > 100.0:
        raise ValueError(f"{name} must satisfy 0 < value <= 100")
    return result


def _cell_edges(centers_m: np.ndarray) -> np.ndarray:
    centers = np.asarray(centers_m, dtype=float)
    if centers.ndim != 1 or centers.size < 2:
        raise ValueError("Grid centers must be a 1D array with at least two entries")
    if not np.all(np.isfinite(centers)):
        raise ValueError("Grid centers must be finite")
    spacing = np.diff(centers)
    if not np.all(spacing > 0.0):
        raise ValueError("Grid centers must be strictly increasing")
    if not np.allclose(spacing, spacing[0], rtol=1.0e-12, atol=1.0e-18):
        raise ValueError("Publication snapshot requires uniform Cartesian axes")

    edges = np.empty(centers.size + 1, dtype=float)
    edges[1:-1] = 0.5 * (centers[:-1] + centers[1:])
    edges[0] = centers[0] - 0.5 * spacing[0]
    edges[-1] = centers[-1] + 0.5 * spacing[-1]
    return edges


def _plane_for_display(
    plane: MeshPlaneData,
    *,
    horizontal_axis: str,
    vertical_axis: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels = plane.axis_labels
    if set(labels) != {horizontal_axis, vertical_axis}:
        raise ValueError(
            f"Plane axes {labels} do not match requested display axes "
            f"({horizontal_axis}, {vertical_axis})"
        )

    horizontal = np.asarray(plane.coordinate(horizontal_axis), dtype=float)
    vertical = np.asarray(plane.coordinate(vertical_axis), dtype=float)
    values = np.asarray(plane.values_si, dtype=float)

    if labels == (vertical_axis, horizontal_axis):
        matrix = values
    elif labels == (horizontal_axis, vertical_axis):
        matrix = values.T
    else:
        raise AssertionError("Unexpected 2D axis ordering")

    expected = (vertical.size, horizontal.size)
    if matrix.shape != expected:
        raise ValueError(
            f"Display matrix shape {matrix.shape} does not match coordinates {expected}"
        )
    return horizontal, vertical, matrix


def _finite_nonzero_percentile(values: np.ndarray, percentile: float) -> float:
    array = np.asarray(values, dtype=float)
    selected = np.abs(array[np.isfinite(array) & (array != 0.0)])
    if selected.size == 0:
        return 1.0
    result = float(np.percentile(selected, percentile))
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError("Could not determine a positive finite field color limit")
    return result


def _positive_percentile_range(
    values: np.ndarray,
    lower_percentile: float,
    upper_percentile: float,
) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    selected = array[np.isfinite(array) & (array > 0.0)]
    if selected.size == 0:
        return 0.0, 1.0

    lower = float(np.percentile(selected, lower_percentile))
    upper = float(np.percentile(selected, upper_percentile))
    if not np.isfinite(upper) or upper <= 0.0:
        upper = float(np.max(selected))
    if not np.isfinite(lower) or lower < 0.0 or lower >= upper:
        lower = 0.0
    return lower, upper


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    result = weighted_percentile(values, 50.0, weights)
    if result is None or not np.isfinite(result):
        raise ValueError("Could not determine a finite charge-weighted median")
    return float(result)


def _tracked_frame_mask(
    frame: PublicationParticleFrame,
    tracked_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    present = np.isin(frame.ids, tracked_ids, assume_unique=True)
    # Only the small matched cohort is needed to derive missing target IDs.
    missing = tracked_ids[~np.isin(tracked_ids, frame.ids[present], assume_unique=True)]
    return np.asarray(present, dtype=bool), np.asarray(missing, dtype=np.uint64)


def _charge_pC(weights: np.ndarray, mask: np.ndarray) -> float:
    selected = np.asarray(weights, dtype=float)[np.asarray(mask, dtype=bool)]
    if not np.all(np.isfinite(selected)):
        raise ValueError("Selected particle weights must be finite")
    return float(np.sum(selected) * E_CHARGE_C * 1.0e12)


def _splitmix64(values: np.ndarray) -> np.ndarray:
    source = np.asarray(values, dtype=np.uint64)
    with np.errstate(over="ignore"):
        mixed = source + np.uint64(0x9E3779B97F4A7C15)
        mixed = (mixed ^ (mixed >> np.uint64(30))) * np.uint64(
            0xBF58476D1CE4E5B9
        )
        mixed = (mixed ^ (mixed >> np.uint64(27))) * np.uint64(
            0x94D049BB133111EB
        )
        mixed = mixed ^ (mixed >> np.uint64(31))
    return mixed


def deterministic_background_indices(
    mask: np.ndarray,
    ids: np.ndarray,
    *,
    max_points: int,
) -> np.ndarray:
    """Return an ID-hash sample without altering the physical selection mask."""

    if not isinstance(max_points, int) or max_points <= 0:
        raise ValueError("max_points must be a positive integer")
    selection = np.asarray(mask, dtype=bool)
    particle_ids = np.asarray(ids, dtype=np.uint64)
    if selection.shape != particle_ids.shape:
        raise ValueError("mask and ids must have the same shape")

    indices = np.flatnonzero(selection)
    if indices.size <= max_points:
        return indices

    hashes = _splitmix64(particle_ids[indices])
    chosen_local = np.argpartition(hashes, max_points - 1)[:max_points]
    chosen = indices[chosen_local]
    order = np.argsort(hashes[chosen_local], kind="stable")
    return np.asarray(chosen[order], dtype=np.int64)


def _view_mask(
    horizontal: np.ndarray,
    vertical: np.ndarray,
    horizontal_limits: tuple[float, float],
    vertical_limits: tuple[float, float],
) -> np.ndarray:
    h = np.asarray(horizontal, dtype=float)
    v = np.asarray(vertical, dtype=float)
    return (
        np.isfinite(h)
        & np.isfinite(v)
        & (h >= horizontal_limits[0])
        & (h <= horizontal_limits[1])
        & (v >= vertical_limits[0])
        & (v <= vertical_limits[1])
    )


def _cropped_matrix_values(
    horizontal: np.ndarray,
    vertical: np.ndarray,
    matrix: np.ndarray,
    horizontal_limits: tuple[float, float],
    vertical_limits: tuple[float, float],
) -> np.ndarray:
    hmask = (horizontal >= horizontal_limits[0]) & (horizontal <= horizontal_limits[1])
    vmask = (vertical >= vertical_limits[0]) & (vertical <= vertical_limits[1])
    if not np.any(hmask) or not np.any(vmask):
        raise ValueError("Requested publication view does not intersect the field grid")
    return np.asarray(matrix[np.ix_(vmask, hmask)], dtype=float)


def _particle_scatter_style(n_background_points: int) -> tuple[float, float]:
    if n_background_points <= 5_000:
        return 3.0, 0.55
    if n_background_points <= 20_000:
        return 1.8, 0.43
    if n_background_points <= 50_000:
        return 1.1, 0.34
    return 0.75, 0.28


def _top_colorbar(fig, ax, mappable, label: str):
    cax = ax.inset_axes([0.13, 1.025, 0.74, 0.045])
    colorbar = fig.colorbar(mappable, cax=cax, orientation="horizontal")
    colorbar.set_label(label, fontsize=8, labelpad=2)
    colorbar.ax.tick_params(labelsize=7, pad=1)
    cax.xaxis.set_ticks_position("top")
    cax.xaxis.set_label_position("top")
    return colorbar


def _panel_label(ax, label: str) -> None:
    ax.text(
        0.02,
        0.98,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=12,
        fontweight="bold",
        color="black",
        bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none"},
        zorder=8,
    )


def _validate_time_alignment(
    frame: PublicationParticleFrame,
    *planes: MeshPlaneData,
) -> None:
    for plane in planes:
        if plane.step != frame.step:
            raise ValueError("Particle and field diagnostic steps do not match")
        if plane.time_s is None or not np.isclose(
            plane.time_s,
            frame.time_s,
            rtol=1.0e-12,
            atol=1.0e-18,
        ):
            raise ValueError("Particle and field diagnostic times do not match")


def write_publication_fig9_snapshot(
    *,
    particle_h5: str | Path,
    field_h5: str | Path,
    tracked_ids_npy: str | Path,
    output_dir: str | Path,
    step: int,
    case_label: str,
    background_slab_half_width_m: float = 0.75e-6,
    transverse_half_width_m: float = 6.0e-6,
    xi_padding_back_m: float = 4.0e-6,
    xi_padding_front_m: float = 6.0e-6,
    max_background_points_per_panel: int = 80_000,
    field_percentile: float = 99.5,
    ez_color_limit_floor_TV_m: float = 5.0,
    magnetic_visible_percentile: float = 60.0,
    magnetic_color_percentile: float = 99.0,
    magnetic_length_gamma: float = 1.8,
    energy_percentile: float = 99.0,
    field_slice_method: str = "linear",
    quiver_max_arrows_per_axis: int = 23,
    dpi: int = 220,
    magnetic_style: str = "legacy",
    particle_cache_dir: str | Path | None = None,
    show_slice_markers: bool | None = None,
    require_particle_cache: bool = False,
) -> PublicationFig9SnapshotResult:
    """Write one refined three-panel field/particle snapshot.

    ``E_z`` remains the common scalar background in all panels. In ``xy``,
    ``(B_x, B_y)`` arrows are colored with ``inferno`` by ``|B_perp|`` and use
    thresholded nonlinear length scaling. Background and tracked particles use
    the same marker size within each panel.
    """

    particle_path = Path(particle_h5).resolve(strict=False)
    field_path = Path(field_h5).resolve(strict=False)
    tracked_path = Path(tracked_ids_npy).resolve(strict=False)
    output = Path(output_dir).resolve(strict=False)

    for source in (particle_path, field_path, tracked_path):
        if not source.is_file():
            raise FileNotFoundError(
                f"Required publication source does not exist: {source}"
            )
    if output.exists():
        raise FileExistsError(
            f"Refusing to overwrite publication output: {output}"
        )

    slab_half_width = _validated_positive_finite(
        "background_slab_half_width_m", background_slab_half_width_m
    )
    transverse_half_width = _validated_positive_finite(
        "transverse_half_width_m", transverse_half_width_m
    )
    xi_padding_back = _validated_positive_finite(
        "xi_padding_back_m", xi_padding_back_m
    )
    xi_padding_front = _validated_positive_finite(
        "xi_padding_front_m", xi_padding_front_m
    )
    field_pct = _validated_percentile("field_percentile", field_percentile)
    energy_pct = _validated_percentile("energy_percentile", energy_percentile)
    magnetic_visible_pct = _validated_percentile(
        "magnetic_visible_percentile", magnetic_visible_percentile
    )
    magnetic_color_pct = _validated_percentile(
        "magnetic_color_percentile", magnetic_color_percentile
    )
    if magnetic_visible_pct >= magnetic_color_pct:
        raise ValueError(
            "magnetic_visible_percentile must be smaller than magnetic_color_percentile"
        )
    ez_floor_v_m = _validated_positive_finite(
        "ez_color_limit_floor_TV_m", ez_color_limit_floor_TV_m
    ) * 1.0e12
    magnetic_gamma = _validated_positive_finite(
        "magnetic_length_gamma", magnetic_length_gamma
    )
    if (
        not isinstance(max_background_points_per_panel, int)
        or max_background_points_per_panel <= 0
    ):
        raise ValueError(
            "max_background_points_per_panel must be a positive integer"
        )
    if (
        not isinstance(quiver_max_arrows_per_axis, int)
        or quiver_max_arrows_per_axis < 2
    ):
        raise ValueError(
            "quiver_max_arrows_per_axis must be an integer >= 2"
        )
    if not isinstance(dpi, int) or dpi <= 0:
        raise ValueError("dpi must be a positive integer")

    if magnetic_style not in {"legacy", "circulation", "filtered"}:
        raise ValueError("magnetic_style must be legacy, circulation or filtered")
    if show_slice_markers is None:
        show_slice_markers = magnetic_style != "legacy"
    if type(show_slice_markers) is not bool:
        raise ValueError("show_slice_markers must be a boolean or None")
    started = time.perf_counter()
    cache_path, context, cached = None, None, None
    if particle_cache_dir is not None:
        from .publication_cache import cache_context, load_cache
        context = cache_context((particle_path, field_path, tracked_path), {
            "slab_half_width": slab_half_width, "transverse_half_width": transverse_half_width,
            "xi_padding_back": xi_padding_back, "xi_padding_front": xi_padding_front,
            "max_background_points": max_background_points_per_panel,
            "field_slice_method": field_slice_method,
        })
        cache_path = Path(particle_cache_dir) / f"step_{step:06d}.npz"
        cached = load_cache(cache_path, context)
    if cached is None and require_particle_cache:
        raise FileNotFoundError("A matching display-particle cache is required; raw reading disabled")
    if cached is None:
        frame = read_publication_particle_frame(particle_path, species="electrons", iteration=int(step))
        cache_metadata = None
    else:
        frame, cache_metadata = cached
    if frame.step != int(step):
        raise ValueError("Cached particle step does not match requested step")
    tracked_ids = read_tracked_particle_ids(tracked_path)
    tracked_present, missing_tracked = _tracked_frame_mask(frame, tracked_ids)
    if not np.any(tracked_present):
        raise ValueError("None of the tracked final-bunch IDs are present in this frame")
    if frame.particles.weighting is None:
        raise ValueError("Particle weighting is required for publication snapshots")

    weights = np.asarray(frame.particles.weighting, dtype=float)
    x_m = np.asarray(frame.particles.x_m, dtype=float)
    y_m = np.asarray(frame.particles.y_m, dtype=float)
    z_m = np.asarray(frame.particles.z_m, dtype=float)
    energy_MeV = np.asarray(frame.energy_MeV, dtype=float)

    tracked_weights = weights[tracked_present]
    center_x = _weighted_median(x_m[tracked_present], tracked_weights)
    center_y = _weighted_median(y_m[tracked_present], tracked_weights)
    center_z = _weighted_median(z_m[tracked_present], tracked_weights)

    ez_xy = read_mesh_plane(
        field_path, "E", "z", plane="xy", coordinate_m=center_z,
        method=field_slice_method, iteration=int(step)
    )
    ez_xz = read_mesh_plane(
        field_path, "E", "z", plane="xz", coordinate_m=center_y,
        method=field_slice_method, iteration=int(step)
    )
    ez_yz = read_mesh_plane(
        field_path, "E", "z", plane="yz", coordinate_m=center_x,
        method=field_slice_method, iteration=int(step)
    )
    bx_xy = read_mesh_plane(
        field_path, "B", "x", plane="xy", coordinate_m=center_z,
        method=field_slice_method, iteration=int(step)
    )
    by_xy = read_mesh_plane(
        field_path, "B", "y", plane="xy", coordinate_m=center_z,
        method=field_slice_method, iteration=int(step)
    )
    _assert_plane_compatible(ez_xy, bx_xy, candidate_label="B/x")
    _assert_plane_compatible(ez_xy, by_xy, candidate_label="B/y")
    _validate_time_alignment(frame, ez_xy, ez_xz, ez_yz, bx_xy, by_xy)

    x_xy, y_xy, ez_xy_matrix = _plane_for_display(
        ez_xy, horizontal_axis="x", vertical_axis="y"
    )
    z_xz, x_grid, ez_xz_matrix = _plane_for_display(
        ez_xz, horizontal_axis="z", vertical_axis="x"
    )
    z_yz, y_grid, ez_yz_matrix = _plane_for_display(
        ez_yz, horizontal_axis="z", vertical_axis="y"
    )
    x_xy_bx, y_xy_bx, bx_matrix = _plane_for_display(
        bx_xy, horizontal_axis="x", vertical_axis="y"
    )
    x_xy_by, y_xy_by, by_matrix = _plane_for_display(
        by_xy, horizontal_axis="x", vertical_axis="y"
    )

    for label, candidate_x, candidate_y in (
        ("B/x", x_xy_bx, y_xy_bx),
        ("B/y", x_xy_by, y_xy_by),
    ):
        if not np.allclose(
            x_xy, candidate_x, rtol=1.0e-12, atol=1.0e-18
        ) or not np.allclose(
            y_xy, candidate_y, rtol=1.0e-12, atol=1.0e-18
        ):
            raise ValueError(f"E/z and {label} transverse coordinates do not match")
    if not np.allclose(z_xz, z_yz, rtol=1.0e-12, atol=1.0e-18):
        raise ValueError("Longitudinal xz and yz z coordinates do not match")

    z_edges = _cell_edges(z_xz)
    z_front_grid = float(z_edges[-1])
    xi_grid = z_xz - z_front_grid
    xi_edges = z_edges - z_front_grid
    tracked_xi = z_m[tracked_present] - z_front_grid
    center_xi = center_z - z_front_grid

    xi_p01 = weighted_percentile(tracked_xi, 1.0, tracked_weights)
    xi_p99 = weighted_percentile(tracked_xi, 99.0, tracked_weights)
    if xi_p01 is None or xi_p99 is None:
        raise ValueError("Could not determine tracked longitudinal extent")
    xi_limits = (
        max(float(xi_edges[0]), float(xi_p01) - xi_padding_back),
        min(float(xi_edges[-1]), float(xi_p99) + xi_padding_front),
    )
    if xi_limits[0] >= xi_limits[1]:
        raise ValueError("Derived xi publication limits are empty")

    x_limits = (
        center_x - transverse_half_width,
        center_x + transverse_half_width,
    )
    y_limits = (
        center_y - transverse_half_width,
        center_y + transverse_half_width,
    )

    ez_xy_crop = _cropped_matrix_values(
        x_xy, y_xy, ez_xy_matrix, x_limits, y_limits
    )
    ez_xz_crop = _cropped_matrix_values(
        xi_grid, x_grid, ez_xz_matrix, xi_limits, x_limits
    )
    ez_yz_crop = _cropped_matrix_values(
        xi_grid, y_grid, ez_yz_matrix, xi_limits, y_limits
    )
    ez_limit_v_m = max(
        _finite_nonzero_percentile(
            np.concatenate(
                (ez_xy_crop.ravel(), ez_xz_crop.ravel(), ez_yz_crop.ravel())
            ),
            field_pct,
        ),
        ez_floor_v_m,
    )

    tracked_energy = energy_MeV[tracked_present]
    energy_vmax = weighted_percentile(
        tracked_energy, energy_pct, tracked_weights
    )
    if energy_vmax is None or not np.isfinite(energy_vmax) or energy_vmax <= 0.0:
        energy_vmax = float(np.max(tracked_energy))
    if not np.isfinite(energy_vmax) or energy_vmax <= 0.0:
        energy_vmax = 1.0e-6
    energy_vmin = 0.0

    selection_xy = _select_particle_plane_with_membership(
        frame, tracked_present, missing_tracked, plane="xy", coordinate_m=center_z,
        slab_half_width_m=slab_half_width
    )
    selection_xz = _select_particle_plane_with_membership(
        frame, tracked_present, missing_tracked, plane="xz", coordinate_m=center_y,
        slab_half_width_m=slab_half_width
    )
    selection_yz = _select_particle_plane_with_membership(
        frame, tracked_present, missing_tracked, plane="yz", coordinate_m=center_x,
        slab_half_width_m=slab_half_width
    )

    xi_particles = z_m - z_front_grid
    view_xy = _view_mask(x_m, y_m, x_limits, y_limits)
    view_xz = _view_mask(xi_particles, x_m, xi_limits, x_limits)
    view_yz = _view_mask(xi_particles, y_m, xi_limits, y_limits)

    background_xy_mask = selection_xy.background_mask & view_xy
    background_xz_mask = selection_xz.background_mask & view_xz
    background_yz_mask = selection_yz.background_mask & view_yz
    tracked_xy_mask = tracked_present & view_xy
    tracked_xz_mask = tracked_present & view_xz
    tracked_yz_mask = tracked_present & view_yz

    background_xy_indices = deterministic_background_indices(
        background_xy_mask, frame.ids,
        max_points=max_background_points_per_panel
    )
    background_xz_indices = deterministic_background_indices(
        background_xz_mask, frame.ids,
        max_points=max_background_points_per_panel
    )
    background_yz_indices = deterministic_background_indices(
        background_yz_mask, frame.ids,
        max_points=max_background_points_per_panel
    )
    tracked_xy_indices = np.flatnonzero(tracked_xy_mask)
    tracked_xz_indices = np.flatnonzero(tracked_xz_mask)
    tracked_yz_indices = np.flatnonzero(tracked_yz_mask)

    background_counts = {
        "xy": int(np.count_nonzero(background_xy_mask)),
        "xz": int(np.count_nonzero(background_xz_mask)),
        "yz": int(np.count_nonzero(background_yz_mask)),
    }
    total_particles = frame.size
    if cache_metadata is not None:
        background_counts = cache_metadata["background_counts"]
        total_particles = cache_metadata["n_electrons_total"]
        background_xy_indices = cache_metadata["background_indices"]["xy"]
        background_xz_indices = cache_metadata["background_indices"]["xz"]
        background_yz_indices = cache_metadata["background_indices"]["yz"]
    elif cache_path is not None:
        from .publication_cache import save_cache
        retained = np.unique(np.concatenate((np.flatnonzero(tracked_present),
                             background_xy_indices, background_xz_indices, background_yz_indices)))
        save_cache(cache_path, context, frame, retained, background_counts,
                   {"xy": background_xy_indices, "xz": background_xz_indices, "yz": background_yz_indices})
    preparation_seconds = time.perf_counter() - started
    draw_started = time.perf_counter()

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.25))
    ax_xy, ax_xz, ax_yz = axes
    fig.subplots_adjust(
        left=0.055, right=0.985, bottom=0.13, top=0.80, wspace=0.18
    )

    ez_vmin = -ez_limit_v_m / 1.0e12
    ez_vmax = ez_limit_v_m / 1.0e12
    ax_xy.pcolormesh(
        _cell_edges(x_xy) * 1.0e6,
        _cell_edges(y_xy) * 1.0e6,
        ez_xy_matrix / 1.0e12,
        shading="flat", cmap="RdBu_r", vmin=ez_vmin, vmax=ez_vmax,
        rasterized=True,
    )
    ez_xz_image = ax_xz.pcolormesh(
        xi_edges * 1.0e6,
        _cell_edges(x_grid) * 1.0e6,
        ez_xz_matrix / 1.0e12,
        shading="flat", cmap="RdBu_r", vmin=ez_vmin, vmax=ez_vmax,
        rasterized=True,
    )
    ax_yz.pcolormesh(
        (_cell_edges(z_yz) - z_front_grid) * 1.0e6,
        _cell_edges(y_grid) * 1.0e6,
        ez_yz_matrix / 1.0e12,
        shading="flat", cmap="RdBu_r", vmin=ez_vmin, vmax=ez_vmax,
        rasterized=True,
    )

    if magnetic_style in {"circulation", "filtered"}:
        x_candidates = np.flatnonzero((x_xy >= x_limits[0]) & (x_xy <= x_limits[1]))
        y_candidates = np.flatnonzero((y_xy >= y_limits[0]) & (y_xy <= y_limits[1]))
        if not x_candidates.size or not y_candidates.size:
            raise ValueError("Magnetic view does not intersect the field grid")
        count = max(31, quiver_max_arrows_per_axis) if magnetic_style == "circulation" else quiver_max_arrows_per_axis
        qx_indices = x_candidates[np.unique(np.linspace(0, x_candidates.size - 1,
                                     min(count, x_candidates.size)).astype(int))]
        qy_indices = y_candidates[np.unique(np.linspace(0, y_candidates.size - 1,
                                     min(count, y_candidates.size)).astype(int))]
    else:
        qx_indices = np.unique(np.linspace(0, x_xy.size - 1,
                              min(quiver_max_arrows_per_axis, x_xy.size)).astype(int))
        qy_indices = np.unique(np.linspace(0, y_xy.size - 1,
                              min(quiver_max_arrows_per_axis, y_xy.size)).astype(int))
    qx_grid, qy_grid = np.meshgrid(x_xy[qx_indices], y_xy[qy_indices])
    qbx = bx_matrix[np.ix_(qy_indices, qx_indices)]
    qby = by_matrix[np.ix_(qy_indices, qx_indices)]
    qmag = np.hypot(qbx, qby)
    qcolor_floor_t, qcolor_ceil_t = _positive_percentile_range(
        qmag, (1.0 if magnetic_style == "circulation" else magnetic_visible_pct), magnetic_color_pct
    )
    denominator = max(
        qcolor_ceil_t - qcolor_floor_t,
        np.finfo(float).eps,
    )
    qnorm = np.clip((qmag - qcolor_floor_t) / denominator, 0.0, 1.0)
    qamp = np.ones_like(qnorm) if magnetic_style == "circulation" else np.power(qnorm, magnetic_gamma)
    display_mask = (qmag > 0.0) if magnetic_style == "circulation" else (qnorm > 0.0)
    if magnetic_style == "filtered":
        display_mask &= qamp >= 0.05
    safe_qmag = np.where(qmag > 0.0, qmag, 1.0)
    u_direction = np.divide(
        qbx, safe_qmag, out=np.zeros_like(qbx), where=qmag > 0.0
    )
    v_direction = np.divide(
        qby, safe_qmag, out=np.zeros_like(qby), where=qmag > 0.0
    )
    qu = np.ma.masked_where(~display_mask, u_direction * qamp)
    qv = np.ma.masked_where(~display_mask, v_direction * qamp)
    qc = np.ma.masked_where(~display_mask, qmag / 1.0e3)
    arrow_spacing_um = min((x_limits[1] - x_limits[0]) / max(qx_indices.size - 1, 1),
                           (y_limits[1] - y_limits[0]) / max(qy_indices.size - 1, 1)) * 1e6
    if magnetic_style in {"circulation", "filtered"}:
        arrow_fraction = 0.75 if magnetic_style == "circulation" else 1.25
        qu = qu * (arrow_fraction * arrow_spacing_um)
        qv = qv * (arrow_fraction * arrow_spacing_um)
    magnetic_quiver = ax_xy.quiver(
        qx_grid * 1.0e6,
        qy_grid * 1.0e6,
        qu,
        qv,
        qc,
        cmap="inferno",
        angles="xy",
        scale_units="xy" if magnetic_style != "legacy" else "width",
        scale=1.0 if magnetic_style != "legacy" else 7.5,
        width=0.0022 if magnetic_style != "legacy" else 0.0042,
        headwidth=4.4,
        headlength=5.4,
        headaxislength=4.8,
        pivot="mid",
        alpha=0.96,
        zorder=7 if magnetic_style == "circulation" else 5,
    )
    magnetic_quiver.set_clim(
        qcolor_floor_t / 1.0e3,
        qcolor_ceil_t / 1.0e3,
    )

    panel_specs = (
        (ax_xy, background_xy_indices, tracked_xy_indices, x_m, y_m),
        (ax_xz, background_xz_indices, tracked_xz_indices, xi_particles, x_m),
        (ax_yz, background_yz_indices, tracked_yz_indices, xi_particles, y_m),
    )
    panel_marker_sizes: dict[str, float] = {}
    tracked_scatter = None
    for panel_name, spec in zip(("xy", "xz", "yz"), panel_specs):
        ax, background_indices, tracked_indices, horizontal, vertical = spec
        marker_size, background_alpha = _particle_scatter_style(
            int(background_indices.size)
        )
        panel_marker_sizes[panel_name] = float(marker_size)
        ax.scatter(
            horizontal[background_indices] * 1.0e6,
            vertical[background_indices] * 1.0e6,
            s=marker_size,
            c="0.18",
            alpha=background_alpha,
            edgecolors="none",
            rasterized=True,
            zorder=4,
        )
        tracked_scatter = ax.scatter(
            horizontal[tracked_indices] * 1.0e6,
            vertical[tracked_indices] * 1.0e6,
            s=marker_size,
            c=energy_MeV[tracked_indices],
            cmap="turbo",
            vmin=energy_vmin,
            vmax=energy_vmax,
            alpha=0.95,
            edgecolors="none",
            rasterized=True,
            zorder=6,
        )

    if tracked_scatter is None:
        raise AssertionError("Internal error: no tracked scatter was created")

    _top_colorbar(fig, ax_xy, magnetic_quiver, r"$|B_\perp|$ [kT]")
    _top_colorbar(fig, ax_xz, ez_xz_image, r"$E_z$ [TV/m]")
    _top_colorbar(
        fig, ax_yz, tracked_scatter,
        r"tracked bunch $E_{\mathrm{kin}}$ [MeV]"
    )

    ax_xy.set_xlabel(r"$x$ [$\mu$m]")
    ax_xy.set_ylabel(r"$y$ [$\mu$m]")
    ax_xz.set_xlabel(r"$\xi_{\mathrm{grid}}$ [$\mu$m]")
    ax_xz.set_ylabel(r"$x$ [$\mu$m]")
    ax_yz.set_xlabel(r"$\xi_{\mathrm{grid}}$ [$\mu$m]")
    ax_yz.set_ylabel(r"$y$ [$\mu$m]")

    ax_xy.set_xlim(*(value * 1.0e6 for value in x_limits))
    ax_xy.set_ylim(*(value * 1.0e6 for value in y_limits))
    ax_xz.set_xlim(*(value * 1.0e6 for value in xi_limits))
    ax_xz.set_ylim(*(value * 1.0e6 for value in x_limits))
    ax_yz.set_xlim(*(value * 1.0e6 for value in xi_limits))
    ax_yz.set_ylim(*(value * 1.0e6 for value in y_limits))
    ax_xy.set_aspect("equal", adjustable="box")

    _panel_label(ax_xy, "(a)")
    _panel_label(ax_xz, "(b)")
    _panel_label(ax_yz, "(c)")
    slice_annotations = None
    if show_slice_markers:
        from .publication_annotations import annotate_field_slices
        slice_annotations = annotate_field_slices(
            fig, (ax_xy, ax_xz, ax_yz), (ez_xy, ez_xz, ez_yz),
            z_front_grid_m=z_front_grid, slab_half_width_m=slab_half_width)
    fig.suptitle(
        f"{case_label} — step {frame.step}, t = {frame.time_s * 1.0e15:.2f} fs",
        fontsize=12,
        y=0.985,
    )

    output.mkdir(parents=True, exist_ok=False)
    output_png = output / f"fig9_like_step{frame.step:06d}.png"
    fig.savefig(output_png, dpi=dpi, facecolor="white")
    plt.close(fig)

    result = PublicationFig9SnapshotResult(
        step=frame.step,
        time_s=frame.time_s,
        output_png=str(output_png),
        manifest_json=str(output / "manifest.json"),
        particle_h5=str(particle_path),
        field_h5=str(field_path),
        tracked_ids_npy=str(tracked_path),
        n_electrons_total=total_particles,
        n_tracked_requested=int(tracked_ids.size),
        n_tracked_present=int(np.count_nonzero(tracked_present)),
        n_tracked_missing=int(missing_tracked.size),
        tracked_charge_present_pC=_charge_pC(weights, tracked_present),
        center_x_m=center_x,
        center_y_m=center_y,
        center_z_m=center_z,
        z_front_grid_m=z_front_grid,
        center_xi_grid_m=center_xi,
        xi_limits_m=(float(xi_limits[0]), float(xi_limits[1])),
        x_limits_m=(float(x_limits[0]), float(x_limits[1])),
        y_limits_m=(float(y_limits[0]), float(y_limits[1])),
        background_slab_half_width_m=slab_half_width,
        max_background_points_per_panel=max_background_points_per_panel,
        n_background_xz_available=background_counts["xz"],
        n_background_xz_plotted=int(background_xz_indices.size),
        n_background_yz_available=background_counts["yz"],
        n_background_yz_plotted=int(background_yz_indices.size),
        n_background_xy_available=background_counts["xy"],
        n_background_xy_plotted=int(background_xy_indices.size),
        n_tracked_xz_plotted=int(tracked_xz_indices.size),
        n_tracked_yz_plotted=int(tracked_yz_indices.size),
        n_tracked_xy_plotted=int(tracked_xy_indices.size),
        ez_color_limit_TV_m=ez_limit_v_m / 1.0e12,
        magnetic_color_min_kT=qcolor_floor_t / 1.0e3,
        magnetic_color_max_kT=qcolor_ceil_t / 1.0e3,
        energy_color_min_MeV=energy_vmin,
        energy_color_max_MeV=float(energy_vmax),
        field_slice_method=str(field_slice_method),
        field_background_record="E/z",
        field_background_unit="TV/m",
        xy_vector_overlay="B/x,B/y inferno quiver",
        background_particle_mode=(
            "physical slab around each field cut, then deterministic visual thinning"
        ),
        tracked_particle_mode=(
            "all present fixed final-bunch IDs projected into each panel; no thinning"
        ),
        background_sampling=(
            "smallest splitmix64 hashes of persistent particle IDs"
        ),
        particle_marker_size_mode=(
            "tracked and background particles use the same marker size per panel"
        ),
        quiver_representation=(
            "inferno color encodes B_perp magnitude; arrows below the requested "
            "magnitude percentile are hidden and visible lengths scale nonlinearly"
        ) if magnetic_style == "legacy" else (
            "fixed-length direction arrows in visible window; inferno color encodes B_perp magnitude"
            if magnetic_style == "circulation" else
            "thresholded nonlinear-length arrows in visible window; inferno color encodes B_perp magnitude"
        ),
    )

    manifest = {
        "schema": PUBLICATION_FIG9_SCHEMA,
        "result": asdict(result),
        "field_percentile": field_pct,
        "ez_color_limit_floor_TV_m": ez_color_limit_floor_TV_m,
        "energy_percentile": energy_pct,
        "field_background_record": "E/z",
        "field_background_unit": "TV/m",
        "field_background_shared_scale": True,
        "xy_vector_overlay": "B/x,B/y inferno quiver",
        "magnetic_quiver_colormap": "inferno",
        "magnetic_visible_percentile": magnetic_visible_pct,
        "magnetic_color_percentile": magnetic_color_pct,
        "magnetic_length_gamma": magnetic_gamma,
        "particle_marker_size_mode": "same size for background and tracked",
        "panel_marker_sizes_points_squared": panel_marker_sizes,
        "xi_definition": (
            "z_particle_or_cell_center - z_front_grid_from_field_edges"
        ),
        "background_particle_ids_plotted": {
            "xy": [int(value) for value in frame.ids[background_xy_indices]],
            "xz": [int(value) for value in frame.ids[background_xz_indices]],
            "yz": [int(value) for value in frame.ids[background_yz_indices]],
        },
        "tracked_particle_ids_plotted": {
            "xy": [int(value) for value in frame.ids[tracked_xy_indices]],
            "xz": [int(value) for value in frame.ids[tracked_xz_indices]],
            "yz": [int(value) for value in frame.ids[tracked_yz_indices]],
        },
        "missing_tracked_particle_ids": [
            int(value) for value in missing_tracked
        ],
    }
    if slice_annotations is not None:
        manifest["slice_annotations"] = slice_annotations
    if magnetic_style == "circulation":
        manifest["magnetic_style"] = {
            "name": magnetic_style, "sampling": "visible transverse window",
            "shape": list(qmag.shape), "visible_arrows": int(np.count_nonzero(display_mask)),
            "length": "fixed; direction only", "color": "B_perp magnitude [kT]",
            "color_floor_percentile": 1.0, "above_particles": True,
        }
        manifest["magnetic_visible_percentile"] = 0.0
        manifest["magnetic_length_gamma"] = None
        manifest["result"]["quiver_representation"] = (
            "fixed-length direction arrows in visible window; inferno color encodes B_perp magnitude")
    if magnetic_style == "filtered":
        manifest["magnetic_style"] = {
            "name": "filtered", "sampling": "visible transverse window",
            "shape": list(qmag.shape), "visible_arrows": int(np.count_nonzero(display_mask)),
            "length": "nonlinear magnitude above visibility percentile",
            "color": "B_perp magnitude [kT]",
            "minimum_display_length_fraction": 0.05,
            "above_particles": False,
            "direction_filter": "none; visibility depends only on magnitude",
        }
    if particle_cache_dir is not None:
        manifest["performance"] = {
            "particle_cache": str(cache_path), "cache_hit": cached is not None,
            "preparation_seconds": preparation_seconds,
            "drawing_seconds": time.perf_counter() - draw_started,
        }
        (output / "performance.json").write_text(json.dumps(manifest["performance"], indent=2) + "\n")
    manifest_path = output / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return result