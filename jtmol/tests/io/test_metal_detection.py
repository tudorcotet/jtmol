"""Coordination geometry fitting and donor detection for metal ions.

The geometry tests follow ``tmol/tests/io/test_metal_geometry.py`` of tmol
1.0.0; the fitting code is numpy on both sides.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from jtmol.database.chemical import metal_table
from jtmol.io.metal_detection import (
    _assign_one,
    _choose_geometry,
    _fit_geometry,
    _unit,
)


def vertices_for():
    return {g["name"]: g["vertices"] for g in metal_table()["geometries"]}


def rotate(vectors, axis, degrees):
    """Rodrigues rotation, so a fit has to be rotation-invariant to pass."""
    axis = _unit(np.asarray(axis, dtype=np.float64))
    t = math.radians(degrees)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    rot = np.eye(3) + math.sin(t) * k + (1 - math.cos(t)) * (k @ k)
    return np.asarray(vectors, dtype=np.float64) @ rot.T


def test_a_perfect_polyhedron_fits_itself_exactly():
    for name, verts in vertices_for().items():
        if not verts:
            continue
        fit = _fit_geometry(np.asarray(verts), np.asarray(verts))
        assert fit.rms_angle == pytest.approx(0.0, abs=1e-6), name
        assert fit.n_open_sites == 0, name


def test_partial_occupancy_fits_whatever_the_orientation():
    # Waters are dropped on input, so most sites arrive empty: three of an
    # octahedron's six donors, turned arbitrarily, must still fit it.
    verts = np.asarray(vertices_for()["octahedral"])
    fit = _fit_geometry(rotate(verts[:3], [1.0, 1.0, 0.0], 21.0), verts)
    assert fit.rms_angle == pytest.approx(0.0, abs=1e-6)
    assert fit.n_open_sites == 3
    # the fitted rotation carries the vertices onto the donors
    turned = rotate(verts, [0.3, -0.7, 0.5], 37.0)
    fit = _fit_geometry(turned, verts)
    placed = verts[list(fit.vertex_for_donor)] @ fit.rotation.T
    assert np.allclose(placed, turned, atol=1e-6)


def test_more_donors_than_sites_does_not_fit():
    verts = np.asarray(vertices_for()["tetrahedral"])
    assert _fit_geometry(np.asarray(vertices_for()["octahedral"]), verts) is None


def test_tetrahedral_and_square_planar_are_told_apart():
    # the case the coordination number cannot resolve: four donors either way
    v = vertices_for()
    tet, sqp = np.asarray(v["tetrahedral"]), np.asarray(v["square_planar"])
    assert _fit_geometry(tet, tet).rms_angle < 1e-6
    assert _fit_geometry(tet, sqp).rms_angle > 20.0
    assert _fit_geometry(sqp, sqp).rms_angle < 1e-6
    assert _fit_geometry(sqp, tet).rms_angle > 20.0


TWO_AT_90 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]


@pytest.mark.parametrize(
    "donors, allowed, expected, why",
    [
        (
            vertices_for()["tetrahedral"],
            ["tetrahedral", "square_planar", "octahedral"],
            "tetrahedral",
            "directions",
        ),
        # A tie goes to the ion's first listed geometry: empty sites are not
        # evidence.
        (TWO_AT_90, ["square_planar", "octahedral"], "square_planar", "preference order"),
        (TWO_AT_90, ["octahedral", "square_planar"], "octahedral", "preference order"),
        (TWO_AT_90, ["irregular"], None, "untemplated"),
    ],
)
def test_choose_geometry(donors, allowed, expected, why):
    chosen, reason = _choose_geometry(np.asarray(donors), allowed, vertices_for())
    assert (None if chosen is None else chosen.geometry) == expected
    assert reason == why


def test_every_ion_can_be_fitted_from_a_single_donor():
    # A magnesium whose five waters were dropped: no fit can discriminate, so
    # the ion's first listed geometry carries it.
    v = vertices_for()
    donors = np.asarray([[0.0, 0.0, 1.0]])
    for ion in metal_table()["ions"]:
        chosen, _ = _choose_geometry(donors, ion["geometries"], v)
        if ion["geometries"] == ["irregular"]:
            assert chosen is None
        else:
            assert chosen.geometry == ion["geometries"][0], ion["name3"]


def zinc():
    return next(ion for ion in metal_table()["ions"] if ion["name3"] == "ZN")


def test_donors_past_the_tolerance_are_left_out_unless_required():
    table = metal_table()
    tet = np.asarray(vertices_for()["tetrahedral"])
    # three donors at 2.05 A on tetrahedral vertices, a fourth at 3.2 A
    xyz = np.vstack([2.05 * tet[:3], 3.2 * tet[3:]])
    got = _assign_one(np.zeros(3), zinc(), xyz, ["N", "N", "N", "O"], table)
    assert got.donors == (0, 1, 2)
    assert got.geometry == "tetrahedral" and got.n_open_sites == 1

    got = _assign_one(np.zeros(3), zinc(), xyz, ["N", "N", "N", "O"], table, required=[3])
    assert got.donors == (0, 1, 2, 3) and got.n_open_sites == 0


def test_more_donors_than_the_roomiest_geometry_drops_the_farthest():
    table = metal_table()
    octa = np.asarray(vertices_for()["octahedral"])
    extra = _unit(np.array([[1.0, 1.0, 1.0]]))
    xyz = np.vstack([2.1 * octa, 2.5 * extra])
    got = _assign_one(np.zeros(3), zinc(), xyz, ["O"] * 7, table)
    assert got.geometry == "octahedral"
    assert got.donors == (0, 1, 2, 3, 4, 5) and got.rejected == (6,)
