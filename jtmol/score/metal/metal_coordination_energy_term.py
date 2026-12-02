"""Metal coordination restraints, after ``tmol.score.metal`` of tmol 1.0.0.

Three energies hold a coordinated metal in place:

* per filled site, a harmonic on the metal-donor distance about its ideal
  value, a harmonic on the donor's displacement off the ray from the metal
  through the site's virtual atom, and a well depth;
* per metal block, harmonics that keep the site virtuals at their ideal
  separations from the metal and from each other (the fan), so the fan
  turns as a rigid body;
* per pair of metals in different blocks bonded to one donor atom, a wall
  below the separation at which the metal-donor-metal angle reaches its
  floor.

Which sites are filled, and by what, is topology: it is read from the
pose's inter-residue connections in :meth:`setup_for_pose_stack`, so the
evaluation is a sum over fixed rows of atom indices.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any, Optional

import jax
import jax.numpy as jnp
import numpy as np

from jtmol.database.chemical import ideal_distances, metal_table
from jtmol.score.energy_term import EnergyTerm
from jtmol.score.score_types import ScoreType

# most in-residue metals one donor atom can satisfy
MAX_INTERNAL_METALS = 4


def _norm(v):
    """Length of ``v`` along its last axis, with a zero gradient at zero."""
    sq = jnp.sum(v * v, axis=-1)
    positive = sq > 0
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, sq, 1.0)), 0.0)


def site_energy(metal, virt, donor, d0, well_depth, radial_sd, lateral_sd, has_virt):
    """Radial and lateral harmonic on one filled site, plus its well depth.

    The lateral term measures the donor from the nearest point of the ray
    from the metal through the site virtual, the ray's origin included. A
    site without a virtual (``has_virt`` false) has no lateral term.
    """
    delta = donor - metal
    stretch = _norm(delta) - d0
    energy = (stretch / radial_sd) ** 2 + well_depth
    ray = jnp.where(has_virt[..., None], virt - metal, jnp.ones_like(metal))
    u = ray / _norm(ray)[..., None]
    along = jnp.maximum(jnp.sum(delta * u, axis=-1), 0.0)
    off_ray = delta - along[..., None] * u
    lateral = jnp.sum(off_ray * off_ray, axis=-1) / lateral_sd**2
    return energy + jnp.where(has_virt, lateral, 0.0)


def fan_energy(a, b, l0, sd):
    """Harmonic on one metal-virtual or virtual-virtual separation."""
    return ((_norm(a - b) - l0) / sd) ** 2


def bridge_energy(a, b, floor, sd):
    """Wall on the separation of two metals bridged by one donor atom."""
    short_by = jnp.maximum(floor - _norm(a - b), 0.0)
    return (short_by / sd) ** 2


class _BlockTypeTables:
    """What the term reads from one block type."""

    def __init__(self, n_conn: int, n_keys: int):
        # per connection: the metal atom whose site it is, the site's virtual
        # atom (-1 for an untemplated site), and whether it is a site at all
        self.conn_metal = np.full(n_conn, -1, dtype=np.int64)
        self.conn_virt = np.full(n_conn, -1, dtype=np.int64)
        self.conn_is_site = np.zeros(n_conn, dtype=bool)
        # per connection: the donor key of its atom, -1 if it cannot donate
        self.conn_key = np.full(n_conn, -1, dtype=np.int64)
        # per site connection and donor key: d0, well depth, radial sd, lateral sd
        self.site_params = np.zeros((n_conn, n_keys, 4))
        # (atom, atom, ideal separation)
        self.fan: list = []
        # per non-site connection: the block's own metals its atom satisfies,
        # as (metal atom, ideal distance)
        self.internal: list = [[] for _ in range(n_conn)]


class MetalCoordinationEnergyTerm(EnergyTerm):
    """Restraints on filled metal sites, site fans and bridged metals."""

    def __init__(self, param_db: Any):
        super().__init__(param_db)
        self.params = param_db.scoring.metal_coordination
        table = metal_table()
        self.ion_for_atom_type = {ion["atom_type"]: ion for ion in table["ions"]}
        self.donor_radii = table["donor_radii"]
        self.donor_keys = tuple(self.donor_radii)
        self.vertices_for = {g["name"]: g["vertices"] for g in table["geometries"]}
        self._bt_cache: dict = {}

    def score_types_provided(self) -> list[ScoreType]:
        return [ScoreType.metal_coordination]

    # ------------------------------------------------------------------ #
    # Parameters                                                         #
    # ------------------------------------------------------------------ #
    def _widths(self, atom_type: str):
        """Radial and lateral sd for a metal atom type."""
        radial = self.params.global_parameters.radial_sd
        lateral = self.params.global_parameters.lateral_sd
        for ion in self.params.ions:
            if ion.atom_type == atom_type:
                radial = ion.radial_sd if ion.radial_sd is not None else radial
                lateral = ion.lateral_sd if ion.lateral_sd is not None else lateral
        return radial, lateral

    def _well_depth(self, atom_type: str, donor: str) -> float:
        for well in self.params.well_depths:
            if well.atom_type == atom_type and well.donor == donor:
                return well.depth
        return 0.0

    def _bridge_floor(self, donor: str) -> float:
        """Smallest metal-donor-metal angle, radians, for a donor key; 0 if unset."""
        for row in self.params.bridge_floors:
            if row.donor == donor:
                return float(np.radians(row.floor))
        return 0.0

    def _donor_key(self, atom_type) -> int:
        """Index of an atom type's metal-donor distance key, or -1."""
        for name in (atom_type.name, atom_type.element):
            if name in self.donor_keys:
                return self.donor_keys.index(name)
        return -1

    # ------------------------------------------------------------------ #
    # Block types                                                        #
    # ------------------------------------------------------------------ #
    def _tables_for(self, bt: Any, atom_types: dict) -> _BlockTypeTables:
        tables = _BlockTypeTables(len(bt.connections), len(self.donor_keys))
        for c, conn in enumerate(bt.connections):
            atom = bt.atoms[bt.atom_to_idx[conn.atom]]
            tables.conn_key[c] = self._donor_key(atom_types[atom.atom_type])
        for site in bt.metal_sites:
            self._setup_site(bt, site, tables)
        self._setup_internal_bridges(bt, tables)
        return tables

    def _setup_site(self, bt: Any, site: Any, tables: _BlockTypeTables) -> None:
        """One metal's site connections, parameters and fan."""
        metal = bt.atom_to_idx[site.metal_atom]
        metal_type = bt.atoms[metal].atom_type
        virts = [bt.atom_to_idx[v] for v in site.site_virts]
        dist = ideal_distances(self.ion_for_atom_type[metal_type], self.donor_radii)
        radial_sd, lateral_sd = self._widths(metal_type)
        params = [
            (dist[key], self._well_depth(metal_type, key), radial_sd, lateral_sd)
            for key in self.donor_keys
        ]
        for k, name in enumerate(site.site_connections):
            c = bt.connection_to_cidx[name]
            tables.conn_metal[c] = metal
            tables.conn_virt[c] = virts[k] if virts else -1
            tables.conn_is_site[c] = True
            tables.site_params[c] = params
        if not virts:
            return
        if not site.internal_satisfiers:
            # a free ion's fan: the metal at the origin, each virtual on its
            # vertex at the distance its internal coordinate gives
            d = {ic.name: ic.d for ic in bt.icoors}
            verts = np.asarray(self.vertices_for[site.geometry], dtype=np.float64)
            verts /= np.linalg.norm(verts, axis=1, keepdims=True)
            ideal = {metal: np.zeros(3)}
            for vertex, name in zip(verts, site.site_virts):
                ideal[bt.atom_to_idx[name]] = vertex * d[name]
            for a, b in combinations(list(ideal), 2):
                tables.fan.append((a, b, np.linalg.norm(ideal[a] - ideal[b])))
            return
        # a cofactor's free sites hold their direction against its own atoms
        ideal = np.asarray(bt.ideal_coords, dtype=np.float64)  # in icoor order
        coords = {j: ideal[bt.icoors_index[bt.atoms[j].name]] for j in range(len(bt.atoms))}
        anchors = [metal, *(bt.atom_to_idx[a] for a in site.internal_satisfiers)]
        for n, v in enumerate(virts):
            for other in anchors + virts[:n]:
                tables.fan.append((v, other, np.linalg.norm(coords[v] - coords[other])))

    def _setup_internal_bridges(self, bt: Any, tables: _BlockTypeTables) -> None:
        """Metals of ``bt`` its own donating atoms satisfy, and their ideal distances."""
        if not bt.metal_sites:
            return
        ideal = np.asarray(bt.ideal_coords, dtype=np.float64)

        def at(name):
            return ideal[bt.icoors_index[name]]

        site_names = {n for site in bt.metal_sites for n in site.site_connections}
        for c, conn in enumerate(bt.connections):
            if conn.name in site_names:
                continue
            metals = [
                site.metal_atom for site in bt.metal_sites if conn.atom in site.internal_satisfiers
            ][:MAX_INTERNAL_METALS]
            tables.internal[c] = [
                (bt.atom_to_idx[m], float(np.linalg.norm(at(m) - at(conn.atom)))) for m in metals
            ]

    # ------------------------------------------------------------------ #
    # Setup                                                              #
    # ------------------------------------------------------------------ #
    def setup_for_pose_stack(self, pose_stack: Any, pbt: Any = None) -> dict[str, Any]:
        """The rows of atoms each energy is summed over.

        Each metal block owns its site connections, so every filled site is
        found once, from the metal's side. A bridge is found once, from the
        lower of its two metal blocks when the donor is in a third block, and
        from the block that holds both a metal and the donor when one of the
        metals is satisfied in its own block.
        """
        if pbt is None:
            pbt = pose_stack.packed_block_types
        bts = pbt.active_block_types
        tables = self._bt_cache.get(id(bts))
        if tables is None:
            atom_types = {at.name: at for at in pbt.chem_db.atom_types}
            # block types without metal sites are needed too: a donor's key
            # is read from its own connection
            tables = (bts, [self._tables_for(bt, atom_types) for bt in bts])
            self._bt_cache[id(bts)] = tables
        tables = tables[1]

        bti = np.asarray(pose_stack.block_type_ind)
        offset = np.asarray(pose_stack.block_coord_offset)
        irc = np.asarray(pose_stack.inter_residue_connections)
        fan_sd = self.params.global_parameters.fan_sd
        width = float(np.radians(self.params.global_parameters.bridge_width))
        floors = [self._bridge_floor(key) for key in self.donor_keys]

        fan, site, bridge = [], [], []

        def add_bridge(pose, atom1, atom2, d1, d2, key):
            # the floor is where the metal-donor-metal angle reaches its
            # minimum with both metals at their ideal donor distances; the
            # angular width maps onto the separation there
            angle = floors[key]
            floor_sq = d1 * d1 + d2 * d2 - 2 * d1 * d2 * np.cos(angle)
            if angle <= 0 or floor_sq <= 0:
                return
            floor = np.sqrt(floor_sq)
            bridge.append((pose, atom1, atom2, floor, d1 * d2 * np.sin(angle) / floor * width))

        for pose, block1 in zip(*np.nonzero(bti >= 0)):
            t1 = tables[bti[pose, block1]]
            bt1 = bts[bti[pose, block1]]
            off1 = int(offset[pose, block1])
            for a, b, l0 in t1.fan:
                fan.append((pose, off1 + a, off1 + b, l0, fan_sd))
            for conn1 in range(len(bt1.connections)):
                partner, pconn = irc[pose, block1, conn1]
                if partner < 0 or bti[pose, partner] < 0:
                    continue
                tp = tables[bti[pose, partner]]
                btp = bts[bti[pose, partner]]
                offp = int(offset[pose, partner])
                if t1.conn_is_site[conn1]:
                    key = tp.conn_key[pconn]
                    if key < 0:
                        raise ValueError("a metal site is bonded to an atom that is not a donor")
                    donor_atom = btp.atom_to_idx[btp.connections[pconn].atom]
                    virt = t1.conn_virt[conn1]
                    site.append(
                        (
                            pose,
                            off1 + t1.conn_metal[conn1],
                            off1 + virt if virt >= 0 else -1,
                            offp + donor_atom,
                            *t1.site_params[conn1, key],
                        )
                    )
                    # another metal on the same donor atom, in a later block
                    for c, conn in enumerate(btp.connections):
                        if c == pconn or btp.atom_to_idx[conn.atom] != donor_atom:
                            continue
                        other, oconn = irc[pose, partner, c]
                        if other <= block1 or bti[pose, other] < 0:
                            continue
                        to = tables[bti[pose, other]]
                        if not to.conn_is_site[oconn]:
                            continue
                        add_bridge(
                            pose,
                            off1 + t1.conn_metal[conn1],
                            int(offset[pose, other]) + to.conn_metal[oconn],
                            t1.site_params[conn1, key, 0],
                            to.site_params[oconn, key, 0],
                            key,
                        )
                elif tp.conn_is_site[pconn]:
                    # an atom of this block that satisfies one of its own
                    # metals also fills a site of the partner's
                    key = t1.conn_key[conn1]
                    if key < 0:
                        continue
                    for metal, d0 in t1.internal[conn1]:
                        add_bridge(
                            pose,
                            off1 + metal,
                            offp + tp.conn_metal[pconn],
                            d0,
                            tp.site_params[pconn, key, 0],
                            key,
                        )

        def rows(kind, values, n_index, n_real):
            values = np.asarray(values, dtype=np.float64).reshape(-1, 1 + n_index + n_real)
            # device_put, not jnp.asarray: the latter compiles a conversion
            # for every new array shape, and the row counts differ per structure.
            return {
                f"{kind}_pose": jax.device_put(values[:, 0].astype(np.int32)),
                f"{kind}_atoms": jax.device_put(values[:, 1 : 1 + n_index].astype(np.int32)),
                f"{kind}_params": jax.device_put(values[:, 1 + n_index :].astype(np.float32)),
            }

        return {
            **rows("fan", fan, 2, 2),
            **rows("site", site, 3, 4),
            **rows("bridge", bridge, 2, 2),
        }

    # ------------------------------------------------------------------ #
    # Evaluation                                                         #
    # ------------------------------------------------------------------ #
    def per_row(self, coords: jax.Array, term_state: dict[str, Any]) -> tuple:
        """Energies of the fan, site and bridge rows.

        A row whose first atom is -1 is padding and scores zero. Its other
        entries must be finite with non-zero widths, so that the masked
        energy has a finite gradient.
        """

        def read(kind):
            pose, atoms = term_state[f"{kind}_pose"], term_state[f"{kind}_atoms"]
            xyz = coords[pose[:, None], jnp.maximum(atoms, 0)]  # [rows, atoms, 3]
            p = term_state[f"{kind}_params"].astype(coords.dtype)
            return atoms[:, 0] >= 0, [xyz[:, k] for k in range(atoms.shape[1])], p.T

        real, (a, b), (l0, sd) = read("fan")
        fan = jnp.where(real, fan_energy(a, b, l0, sd), 0.0)

        real, (metal, virt, donor), (d0, depth, radial_sd, lateral_sd) = read("site")
        has_virt = term_state["site_atoms"][:, 1] >= 0
        site = jnp.where(
            real,
            site_energy(metal, virt, donor, d0, depth, radial_sd, lateral_sd, has_virt),
            0.0,
        )

        real, (a, b), (floor, sd) = read("bridge")
        bridge = jnp.where(real, bridge_energy(a, b, floor, sd), 0.0)
        return fan, site, bridge

    def __call__(
        self,
        pose_stack: Any,
        term_state: dict[str, Any],
        coords_override: Optional[jax.Array] = None,
    ) -> dict[ScoreType, jax.Array]:
        coords = coords_override if coords_override is not None else pose_stack.coords
        total = jnp.zeros((coords.shape[0],), dtype=coords.dtype)
        for kind, energy in zip(("fan", "site", "bridge"), self.per_row(coords, term_state)):
            total = total.at[term_state[f"{kind}_pose"]].add(energy)
        return {ScoreType.metal_coordination: total.astype(jnp.float32)}


__all__ = ["MetalCoordinationEnergyTerm"]
