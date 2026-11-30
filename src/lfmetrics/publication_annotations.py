"""Identify the actual field cuts without changing particle projections."""
from __future__ import annotations

import matplotlib.patheffects as effects


def _plane_metadata(plane):
    return {
        "normal_axis": plane.normal_axis,
        "requested_coordinate_m": float(plane.requested_coordinate_m),
        "actual_coordinate_m": float(plane.actual_coordinate_m),
        "method": plane.method,
        "source_indices": list(plane.source_indices),
        "source_coordinates_m": list(plane.source_coordinates_m),
        "source_weights": list(plane.source_weights),
    }


def annotate_field_slices(fig, axes, planes, *, z_front_grid_m, slab_half_width_m):
    """Mark xy at its effective z in both longitudinal views.

    Linear interpolation may combine two cells; nearest-cell selection can be
    displaced from the requested cohort median. Always mark the effective plane.
    No mask, field sample or particle coordinate is changed here.
    """
    ax_xy, ax_xz, ax_yz = axes
    xy, xz, yz = planes
    metadata = {name: _plane_metadata(plane)
                for name, plane in zip(("xy", "xz", "yz"), planes)}
    xi = float(xy.actual_coordinate_m - z_front_grid_m)
    metadata["xy"]["xi_grid_m"] = xi
    labels = (
        rf"$xy$: $z={xy.actual_coordinate_m * 1e6:.3f}\,\mu\mathrm{{m}}$"
        + "\n" + rf"$\xi_{{\mathrm{{grid}}}}={xi * 1e6:.3f}\,\mu\mathrm{{m}}$",
        rf"$xz$: $y={xz.actual_coordinate_m * 1e6:.3f}\,\mu\mathrm{{m}}$",
        rf"$yz$: $x={yz.actual_coordinate_m * 1e6:.3f}\,\mu\mathrm{{m}}$",
    )
    for ax, label in zip(axes, labels):
        ax.text(.98, .975, label, transform=ax.transAxes, ha="right", va="top",
                fontsize=7, color="black", zorder=12,
                bbox={"facecolor": "white", "alpha": .88, "edgecolor": "none", "pad": 2})
    for ax in (ax_xz, ax_yz):
        line = ax.axvline(xi * 1e6, color="black", linestyle=":", linewidth=1.1, zorder=10)
        line.set_gid("xy-field-cut")
        line.set_path_effects([effects.Stroke(linewidth=2.6, foreground="white"), effects.Normal()])
        ax.text(xi * 1e6, .025, "xy field cut", transform=ax.get_xaxis_transform(),
                rotation=90, ha="right", va="bottom", fontsize=6, zorder=12,
                bbox={"facecolor": "white", "alpha": .85, "edgecolor": "none", "pad": 1})
    fig.text(.055, .012,
             "Dotted vertical: xy field cut. Colored particles: final-bunch projection. "
             rf"Gray particles: slab $\pm {slab_half_width_m * 1e6:g}\,\mu\mathrm{{m}}$ about each requested cut.",
             ha="left", va="bottom", fontsize=6.5)
    metadata["center_rule"] = "charge-weighted median of present final-bunch particles"
    metadata["colored_particles"] = "projection of all present cohort particles; not restricted to field plane"
    metadata["gray_slab_half_width_m"] = float(slab_half_width_m)
    metadata["gray_slab_center"] = "requested cohort-median coordinate, before nearest-cell rounding"
    return metadata
