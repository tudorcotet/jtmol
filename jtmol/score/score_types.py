"""Enumeration of per-term score types.

Direct port of :mod:`tmol.score.score_types`. In upstream tmol this uses a
custom ``AutoNumber`` class based on ``enum.Enum``; this module uses the
standard library's :class:`enum.IntEnum`, so values are plain Python ints,
usable as dict keys, ``jax.jit``-static args, and indices into a per-type
weight vector.

The list below holds upstream tmol's members and jtmol's own channels,
which are marked where they are declared. The ``n_score_types`` sentinel follows upstream's convention
of using ``ScoreType.n_score_types.value`` to size per-type arrays.

Values are 0-indexed in declaration order. Address score types by name,
not by value: the values of the members that follow jtmol's own channels
differ from upstream's.
"""

from __future__ import annotations

from enum import IntEnum


class ScoreType(IntEnum):
    """All per-term energy channels that :class:`~jtmol.score.ScoreFunction`
    can weight and sum.

    One :class:`EnergyTerm` may provide several score types (for instance, the
    LJLK term provides ``fa_ljatr``, ``fa_ljrep``, and ``fa_lk``). The score
    function owns the weights; the terms own the unweighted evaluations.
    """

    # LJ / LK pair terms (LJLKEnergyTerm)
    fa_ljatr = 0
    fa_ljrep = 1
    fa_lk = 2

    # Electrostatics (ElecEnergyTerm)
    fa_elec = 3

    # Hydrogen bonding (HBondEnergyTerm)
    hbond = 4

    # Cartesian bonded (CartBondedEnergyTerm)
    cart_lengths = 5
    cart_angles = 6
    cart_torsions = 7
    cart_impropers = 8
    cart_hxltorsions = 9

    # Constraints (ConstraintEnergyTerm)
    constraint = 10

    # Disulfide bonds (DisulfideEnergyTerm)
    disulfide = 11

    # Backbone torsions (BackboneTorsionEnergyTerm)
    omega = 12
    rama = 13

    # Dunbrack rotamer library (DunbrackEnergyTerm)
    dunbrack_rot = 14
    dunbrack_rotdev = 15
    dunbrack_semirot = 16

    # Anisotropic lk (LKBallEnergyTerm)
    lk_ball_iso = 17
    lk_ball = 18
    lk_bridge = 19
    lk_bridge_uncpl = 20

    # Per-residue reference energies (RefEnergyTerm)
    ref = 21

    # Generic bonded torsions + impropers (GenBondedEnergyTerm)
    gen_torsions = 22

    # Generic bonded harmonic bond-stretch + bond-angle (GenBondedEnergyTerm).
    # jtmol extension beyond upstream tmol (which only ports the torsional
    # genbonded sub-term). Zero on canonical protein residues by the same
    # gate as gen_torsions (generic atom types only).
    gen_bond_length = 23
    gen_bond_angle = 24

    # Nucleic acid torsions and metal coordination. Upstream numbers these
    # directly after gen_torsions; here they follow jtmol's own channels so
    # that stored integer values stay valid.
    na_torsion = 25
    na_torsion_well = 26
    metal_coordination = 27

    # Sentinel - keep last. Upstream sizes arrays by this value.
    n_score_types = 28


__all__ = ["ScoreType"]
