"""Metal coordination at pose construction.

Decides which atoms coordinate each metal, the coordination geometry of a
free ion, and which site each donor fills, then places the site virtual
atoms. Candidates are gathered without a geometry; only then is one fitted.
Structure input drops waters, so the donor count cannot pick a geometry;
the donor directions do.

Follows ``tmol.io.details._metal_geometry`` and ``_metal_detection`` of tmol
1.0.0 in numpy. Geometries and sites declared by the caller are not read:
jtmol has no input that carries them.
"""

from __future__ import annotations

import logging
import math
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import permutations
from typing import Dict, Optional, Sequence, Tuple

import attr
import numpy

from jtmol.database.chemical import (
    Connection,
    VariantScope,
    VariantType,
    ideal_distances as _ideal_distances,
    is_metal_cluster as _is_metal_cluster,
    metal_table as _metal_table,
    special_case_key,
)

logger = logging.getLogger(__name__)


@attr.s(auto_attribs=True, frozen=True, slots=True)
class GeometryFit:
    """How well one candidate geometry explains a set of donor directions."""

    geometry: str
    # root-mean-square angle, degrees, between each donor and the vertex it was
    # matched to after the best rotation
    rms_angle: float
    # vertex index taken by each donor, in the order the donors were given
    vertex_for_donor: Tuple[int, ...]
    n_sites: int
    # carries the polyhedron's vertices onto the donors: vertex @ rotation.T
    rotation: Optional[numpy.ndarray] = attr.ib(default=None, eq=False)

    @property
    def n_open_sites(self) -> int:
        return self.n_sites - len(self.vertex_for_donor)


def _unit(v: numpy.ndarray) -> numpy.ndarray:
    norm = numpy.linalg.norm(v, axis=-1, keepdims=True)
    return v / numpy.where(norm == 0, 1.0, norm)


def _best_rotation(donors: numpy.ndarray, targets: numpy.ndarray) -> numpy.ndarray:
    """Rotation carrying ``donors`` onto ``targets``, both unit vectors (Kabsch)."""
    return _best_rotations(donors, targets[numpy.newaxis])[0]


# Wider than arccos amplification near cos=1, narrower than any angle that means
# something: two assignments this close are the same fit, differently rounded.
_FIT_TIE_DEG = 1e-4
_GEOMETRY_TIE_DEG = 5.0


def _best_rotations(donors: numpy.ndarray, targets: numpy.ndarray) -> numpy.ndarray:
    """Kabsch for a stack of target sets at once, ``targets`` shaped (n, k, 3)."""
    covariance = numpy.einsum("ki,nkj->nij", donors, targets)
    u, _, vt = numpy.linalg.svd(covariance)
    correction = numpy.zeros_like(u)
    correction[:, 0, 0] = correction[:, 1, 1] = 1.0
    correction[:, 2, 2] = numpy.sign(numpy.linalg.det(u @ vt))
    return u @ correction @ vt


def _rotation_group(verts: numpy.ndarray) -> numpy.ndarray:
    """Vertex permutations a rotation of the polyhedron realises, identity included:
    each is Kabsch-fitted and kept if exact to the vertices' six decimals.
    """
    group = []
    for candidate in permutations(range(len(verts))):
        image = verts[list(candidate)]
        rotation = _best_rotation(verts, image)
        if numpy.allclose(verts @ rotation, image, atol=1e-6):
            group.append(candidate)
    return numpy.array(group, dtype=int)


@lru_cache(maxsize=None)
def _assignments(vertex_key: tuple, n_donors: int) -> numpy.ndarray:
    """One injective donor-to-vertex map per orbit of the polyhedron's rotations, which
    fit identically: 720 maps for an octahedron become 30.
    """
    verts = numpy.array(vertex_key, dtype=numpy.float64).reshape(-1, 3)
    n_sites = len(verts)
    group = _rotation_group(verts)
    seen, keep = set(), []
    for candidate in permutations(range(n_sites), n_donors):
        if candidate in seen:
            continue
        keep.append(candidate)
        for symmetry in group:
            seen.add(tuple(int(symmetry[v]) for v in candidate))
    return numpy.array(keep, dtype=int)


def _fit_geometry(
    donor_directions: numpy.ndarray,
    vertices: numpy.ndarray,
) -> Optional[GeometryFit]:
    """Best donor-to-vertex assignment over all rotations, found exhaustively (at most
    six vertices); None when there are more donors than vertices.
    """
    donors = _unit(numpy.asarray(donor_directions, dtype=numpy.float64))
    verts = _unit(numpy.asarray(vertices, dtype=numpy.float64))
    n_donors, n_sites = len(donors), len(verts)
    if n_donors == 0 or n_donors > n_sites:
        return None

    candidates = _assignments(tuple(verts.ravel()), n_donors)
    targets = verts[candidates]
    rotations = _best_rotations(donors, targets)
    rotated = numpy.einsum("ki,nij->nkj", donors, rotations)
    cosines = numpy.clip(numpy.sum(rotated * targets, axis=2), -1.0, 1.0)
    rms = numpy.sqrt(numpy.mean(numpy.degrees(numpy.arccos(cosines)) ** 2, axis=1))
    # Equal fits differ by ~1e-6 degrees of SVD and arccos rounding, so take the
    # first assignment inside a window above that noise and below anything real.
    best = int(numpy.flatnonzero(rms <= rms.min() + _FIT_TIE_DEG)[0])
    return GeometryFit(
        geometry="",
        rms_angle=float(rms[best]),
        vertex_for_donor=tuple(int(v) for v in candidates[best]),
        n_sites=n_sites,
        # A row of the batch, which would otherwise hold the whole stack alive.
        rotation=rotations[best].copy(),
    )


def _choose_geometry(
    donor_directions: numpy.ndarray,
    allowed: Sequence[str],
    vertices_for: dict,
) -> Tuple[Optional[GeometryFit], str]:
    """The geometry best explaining the donors, and how it was picked: fits within
    ``_GEOMETRY_TIE_DEG`` of the best go to the ion's most-common-first order.
    """
    fits = []
    for name in allowed:
        verts = vertices_for[name]
        if not verts:  # untemplated: nothing to fit, and nothing to choose
            return None, "untemplated"
        fit = _fit_geometry(donor_directions, numpy.asarray(verts))
        if fit is not None:
            fits.append(attr.evolve(fit, geometry=name))
    if not fits:
        if len(donor_directions) == 0:
            return None, "no donors in range"
        return None, "no candidate geometry can hold this many donors"

    best_rms = min(f.rms_angle for f in fits)
    tied = [f for f in fits if f.rms_angle <= best_rms + _GEOMETRY_TIE_DEG]
    return tied[0], "directions" if len(tied) == 1 else "preference order"


@attr.s(auto_attribs=True, frozen=True, slots=True)
class MetalSiteAssignment:
    """One metal, the geometry chosen for it, and what fills its sites."""

    metal: int
    element: str
    oxidation_state: int
    # None when the ion is untemplated: distances are restrained, shape is not
    geometry: Optional[str]
    how_chosen: str
    # indices into the donor arrays, in site order
    donors: Tuple[int, ...]
    # the vertex each donor took; empty for an untemplated ion
    vertex_for_donor: Tuple[int, ...]
    n_open_sites: Optional[int]
    # candidates within range that no site could take
    rejected: Tuple[int, ...] = ()
    # (residue, canonical atom) of each donor, in site order
    donor_atoms: Tuple[Tuple[int, int], ...] = ()
    # carries the geometry's vertices onto the donors; None when nothing fixes it
    rotation: Optional[numpy.ndarray] = attr.ib(default=None, eq=False)
    # per cluster metal: row-vector map carrying its ideal atoms, about the
    #    metal, onto the observed ones; None where the metal was not fitted
    metal_rotations: Tuple[Optional[numpy.ndarray], ...] = attr.ib(default=(), eq=False)

    @property
    def n_donors(self) -> int:
        return len(self.donors)


def _gather_candidates(
    metal_xyz: numpy.ndarray,
    donor_xyz: numpy.ndarray,
    donor_elements: Sequence[str],
    distances: Dict[str, float],
    tolerance: float,
    required: Sequence[int] = (),
) -> Tuple[numpy.ndarray, numpy.ndarray]:
    """Donors within ``tolerance`` A past their ideal distance, and how far past it.
    Geometry-free, as choosing a geometry needs this set; ``required`` ones always stay.
    """
    if len(donor_xyz) == 0:
        return numpy.zeros(0, dtype=int), numpy.zeros(0)
    deltas = numpy.asarray(donor_xyz, dtype=numpy.float64) - numpy.asarray(
        metal_xyz, dtype=numpy.float64
    )
    dist = numpy.linalg.norm(deltas, axis=1)
    ideal = numpy.array(
        [distances.get(e, distances["O"]) for e in donor_elements], dtype=numpy.float64
    )
    excess = dist - ideal
    is_required = numpy.zeros(len(dist), dtype=bool)
    is_required[list(required)] = True
    keep = numpy.flatnonzero(((excess <= tolerance) & (dist > 1e-6)) | is_required)
    return keep, excess[keep]


def _assign_one(
    metal_xyz: numpy.ndarray,
    ion: dict,
    donor_xyz: numpy.ndarray,
    donor_elements: Sequence[str],
    table: dict,
    metal_index: int = 0,
    tolerance: float = 0.55,
    required: Sequence[int] = (),
) -> MetalSiteAssignment:
    """Gather, choose a geometry, then fill sites; required donors are always gathered
    and are the last dropped when there are more donors than sites.
    """
    vertices_for = {g["name"]: g["vertices"] for g in table["geometries"]}
    distances = _ideal_distances(ion, table["donor_radii"])
    element, ox = ion["element"], ion["oxidation_state"]

    keep, excess = _gather_candidates(
        metal_xyz, donor_xyz, donor_elements, distances, tolerance, required
    )
    directions = numpy.asarray(donor_xyz, dtype=numpy.float64)[keep] - numpy.asarray(
        metal_xyz, dtype=numpy.float64
    )

    fit, how = _choose_geometry(directions, ion["geometries"], vertices_for)
    geometry = fit.geometry if fit is not None else None

    if fit is None and how != "untemplated" and len(keep):
        # too crowded for any candidate geometry: take the roomiest, drop the excess
        geometry = max(
            (g for g in ion["geometries"] if vertices_for[g]),
            key=lambda g: len(vertices_for[g]),
            default=None,
        )
        if geometry is not None:
            return _assign_crowded(
                metal_index,
                element,
                ox,
                geometry,
                vertices_for[geometry],
                directions,
                keep,
                numpy.where(numpy.isin(keep, list(required)), -numpy.inf, excess),
            )

    if fit is None:
        # untemplated, or nothing in range: every candidate stands
        return MetalSiteAssignment(
            metal=metal_index,
            element=element,
            oxidation_state=ox,
            geometry=None,
            how_chosen=how,
            donors=tuple(int(i) for i in keep),
            vertex_for_donor=(),
            n_open_sites=None,
        )

    return MetalSiteAssignment(
        metal=metal_index,
        element=element,
        oxidation_state=ox,
        geometry=geometry,
        how_chosen=how,
        donors=tuple(int(i) for i in keep),
        vertex_for_donor=fit.vertex_for_donor,
        n_open_sites=fit.n_open_sites,
        rotation=fit.rotation,
    )


@attr.s(auto_attribs=True, frozen=True, slots=True)
class CanonicalMetalTables:
    """Per-equivalence-class lookups detection needs before a block type is chosen,
    keyed on io equivalence class and canonical atom index.
    """

    # equivalence class index -> its entry in metals.yaml, for the metal ions
    ion_for_class: Dict[int, dict]
    # equivalence class index -> canonical index of the metal atom itself
    metal_atom_index: Dict[int, int]
    # [n_classes, max_n_canonical_atoms], "" where the atom cannot donate
    donor_element: numpy.ndarray
    # equivalence class index -> its cluster's metals, for multi-metal cofactors
    cluster_for_class: Dict[int, "ClusterSites"] = attr.Factory(dict)
    # [n_classes, max_n_canonical_atoms, k], the hydrogens any type of the
    #    class bonds to each donor atom, -1 padded
    donor_hydrogens: Optional[numpy.ndarray] = None


@attr.s(auto_attribs=True, frozen=True, slots=True)
class ClusterMetal:
    """One metal of a cluster: where it is, what fills it, and its free sites."""

    atom: int
    ion: dict
    satisfiers: Tuple[int, ...]
    # the cluster's global index of each free site
    sites: Tuple[int, ...]
    # ideal positions of the metal, its satisfiers, then its free-site virtuals
    ideal: numpy.ndarray = attr.ib(eq=False)


@attr.s(auto_attribs=True, frozen=True, slots=True)
class ClusterSites:
    """A cofactor holding several metals, each with sites its own atoms fill."""

    geometry: str
    # the cluster type's special_case_key
    variant: str
    metals: Tuple[ClusterMetal, ...]
    # every metal atom, those without sites (a calcium among manganese) too
    metal_atoms: Tuple[int, ...] = ()

    @property
    def n_sites(self) -> int:
        return sum(len(m.sites) for m in self.metals)


def _build_canonical_metal_tables(
    canonical_ordering, chemical_db, table: dict
) -> CanonicalMetalTables:
    """Fold the chemical database down to what detection reads per atom, cached on the
    identity of its immutable inputs.
    """
    global _LAST_METAL_TABLES
    if _LAST_METAL_TABLES is not None:
        ordering, database, parameters, built = _LAST_METAL_TABLES
        if ordering is canonical_ordering and database is chemical_db and parameters is table:
            return built
    built = _build_canonical_metal_tables_impl(canonical_ordering, chemical_db, table)
    _LAST_METAL_TABLES = (canonical_ordering, chemical_db, table, built)
    return built


# one entry, compared by identity: id() can be reused once an object is collected
_LAST_METAL_TABLES: Optional[tuple] = None


def _build_canonical_metal_tables_impl(
    canonical_ordering, chemical_db, table: dict
) -> CanonicalMetalTables:
    """Fold the chemical database down to what detection reads per atom."""
    atom_type = {at.name: at for at in chemical_db.atom_types}
    ion_for_name3 = {ion["name3"]: ion for ion in table["ions"]}
    radii = table["donor_radii"]

    members = defaultdict(list)
    for res in chemical_db.residues:
        members[res.io_equiv_class].append(res)

    classes = canonical_ordering.restype_io_equiv_classes
    n_atoms = canonical_ordering.max_n_canonical_atoms
    donor_element = numpy.full((len(classes), n_atoms), "", dtype=object)
    hydrogens_on = defaultdict(set)
    ion_for_class, metal_atom_index, cluster_for_class = {}, {}, {}

    for i, equiv_class in enumerate(classes):
        index_of = canonical_ordering.restypes_atom_index_mapping[equiv_class]
        # an atom donates if any type in its class lets it: the residue's
        # hydrogens say which of those types it is
        for res in members.get(equiv_class, ()):
            for atom in res.atoms:
                at = atom_type.get(atom.atom_type)
                if at is None or not at.is_metal_donor:
                    continue
                j = index_of.get(atom.name)
                if j is not None:
                    donor_element[i, j] = at.name if at.name in radii else at.element
        # Bound H excludes donors only in types where that atom cannot donate.
        for res in members.get(equiv_class, ()):
            element_of = {
                a.name: getattr(atom_type.get(a.atom_type), "element", "") for a in res.atoms
            }
            donates = {
                a.name
                for a in res.atoms
                if getattr(atom_type.get(a.atom_type), "is_metal_donor", False)
            }
            for a, b, *_ in res.bonds:
                for heavy, h in ((a, b), (b, a)):
                    if (
                        element_of.get(h) == "H"
                        and heavy in index_of
                        and h in index_of
                        and donor_element[i, index_of[heavy]]
                        and heavy not in donates
                    ):
                        hydrogens_on[i, index_of[heavy]].add(index_of[h])
        if equiv_class in ion_for_name3:
            sites = [r.metal_sites[0] for r in members[equiv_class] if r.metal_sites]
            ion_for_class[i] = ion_for_name3[equiv_class]
            metal_atom_index[i] = index_of[sites[0].metal_atom]
            continue
        cluster = next(
            (r for r in members.get(equiv_class, ()) if _is_metal_cluster(r)),
            None,
        )
        if cluster is not None:
            cluster_for_class[i] = _cluster_sites(cluster, index_of, atom_type, table)
    width = max((len(h) for h in hydrogens_on.values()), default=0)
    donor_hydrogens = numpy.full((len(classes), n_atoms, width), -1, dtype=numpy.int64)
    for (i, j), h in hydrogens_on.items():
        donor_hydrogens[i, j, : len(h)] = sorted(h)
    return CanonicalMetalTables(
        ion_for_class,
        metal_atom_index,
        donor_element,
        cluster_for_class,
        donor_hydrogens,
    )


def _cluster_sites(res, index_of, atom_type, table):
    """Detection's view of a cluster: each metal, its satisfiers and free sites."""
    ion_for_atom_type = {ion["atom_type"]: ion for ion in table["ions"]}
    types = {a.name: a.atom_type for a in res.atoms}
    ideal = {
        ic.name: numpy.asarray(res.ideal_coords[i], dtype=numpy.float64)
        for i, ic in enumerate(res.icoors)
    }
    metals, first = [], 0
    for site in res.metal_sites:
        names = (site.metal_atom, *site.internal_satisfiers, *site.site_virts)
        metals.append(
            ClusterMetal(
                atom=index_of[site.metal_atom],
                ion=ion_for_atom_type[types[site.metal_atom]],
                satisfiers=tuple(index_of[a] for a in site.internal_satisfiers),
                sites=tuple(range(first, first + len(site.site_connections))),
                ideal=numpy.array([ideal[n] for n in names]),
            )
        )
        first += len(site.site_connections)
    return ClusterSites(
        geometry=res.metal_sites[0].geometry,
        variant=special_case_key(res),
        metals=tuple(metals),
        metal_atoms=tuple(index_of[a.name] for a in res.atoms if a.atom_type in ion_for_atom_type),
    )


def _pose_donor_table(pose, rt, xyz, excluded, tables):
    """Every donor atom in one pose, in residue then atom order; built once per pose."""
    types = rt[pose]
    live = (types >= 0) & ~excluded[pose]
    if not live.any():
        return numpy.zeros((0, 3)), [], [], numpy.zeros(0, dtype=int)

    # the per-class donor table indexed by residue, masked to observed coordinates
    n_atoms = min(tables.donor_element.shape[1], xyz.shape[2])
    element = tables.donor_element[types][:, :n_atoms].copy()
    element[~live] = ""
    finite = numpy.isfinite(xyz[pose]).all(-1)
    keep = (element != "") & finite[:, :n_atoms]
    residue, atom = numpy.nonzero(keep)
    # an atom presenting a hydrogen of its own cannot donate
    hydrogens = tables.donor_hydrogens[types[residue], atom]
    held = ((hydrogens >= 0) & finite[residue[:, None], hydrogens]).any(-1)
    residue, atom = residue[~held], atom[~held]
    return (
        numpy.ascontiguousarray(xyz[pose][residue, atom], dtype=numpy.float64).reshape(-1, 3),
        [str(e) for e in element[residue, atom]],
        list(zip(residue.tolist(), atom.tolist())),
        residue.astype(int),
    )


def _donors_excluding(donor_table, res):
    """The pose's donors with residue ``res`` left out, order preserved."""
    donor_xyz, donor_elements, donor_atoms, donor_residue = donor_table
    if not len(donor_residue):
        return numpy.zeros((0, 3)), [], []
    keep = numpy.flatnonzero(donor_residue != res)
    return (
        donor_xyz[keep],
        [donor_elements[i] for i in keep],
        [donor_atoms[i] for i in keep],
    )


def _assign_cluster_site(
    pose, res, cluster, xyz, donor_table, table, required_donors, tolerance, find_additional
):
    """A cluster's donors, detected around it."""
    donor_xyz, donor_elements, donor_atoms = _donors_excluding(donor_table, res)
    wanted = (required_donors or {}).get((pose, res), set())
    return _cluster_assignment(
        res,
        cluster,
        xyz[pose, res],
        donor_xyz,
        donor_elements,
        donor_atoms,
        wanted,
        table,
        tolerance,
        find_additional,
    )


def _cluster_assignment(
    res,
    cluster,
    xyz,
    donor_xyz,
    donor_elements,
    donor_atoms,
    wanted,
    table,
    tolerance,
    find_additional,
):
    """Fill each metal's free sites, declared donors first, then the closest to ideal.
    A site takes the donor it faces best; a donor near several metals bridges them.
    """
    donor_xyz = numpy.asarray(donor_xyz, dtype=numpy.float64).reshape(-1, 3)
    sites, chosen, rotations = [], [], []
    metal_xyz = [xyz[a] for a in cluster.metal_atoms]
    for m in cluster.metals:
        center = xyz[m.atom]
        frame = numpy.array([center, *(xyz[a] for a in m.satisfiers)])
        if not numpy.isfinite(frame).all() or not len(m.sites):
            rotations.append(None)
            continue
        distances = _ideal_distances(m.ion, table["donor_radii"])
        reach = max(distances.values()) + tolerance + 1e-3
        near = numpy.linalg.norm(donor_xyz - center, axis=1) <= reach
        order = []
        for i, element in enumerate(donor_elements):
            # a donor out of reach of this metal takes a site only if wanted
            if not near[i] and donor_atoms[i] not in wanted:
                continue
            r = numpy.linalg.norm(donor_xyz[i] - center)
            nearest = numpy.argmin([numpy.linalg.norm(donor_xyz[i] - c) for c in metal_xyz])
            excess = r - distances.get(element, distances["O"])
            if donor_atoms[i] in wanted and (
                cluster.metal_atoms[nearest] == m.atom or excess <= tolerance
            ):
                order.append((-1.0, i))
            elif find_additional and excess <= tolerance:
                order.append((excess, i))
        order = [i for _, i in sorted(order)][: len(m.sites)]
        rotation = _metal_rotation(m, xyz, donor_xyz[order])
        rotations.append(rotation)
        n_frame = 1 + len(m.satisfiers)
        rays = _unit((m.ideal[n_frame:] - m.ideal[0]) @ rotation)
        free = list(range(len(m.sites)))
        for i in order:
            direction = _unit(donor_xyz[i] - center)
            best = max(free, key=lambda k: float(rays[k] @ direction))
            free.remove(best)
            sites.append(m.sites[best])
            chosen.append(i)
    first = cluster.metals[0].ion
    return MetalSiteAssignment(
        metal=res,
        element=first["element"],
        oxidation_state=first["oxidation_state"],
        geometry=cluster.geometry,
        how_chosen="cluster",
        donors=tuple(range(len(chosen))),
        vertex_for_donor=tuple(sites),
        n_open_sites=cluster.n_sites - len(chosen),
        donor_atoms=tuple(donor_atoms[i] for i in chosen),
        metal_rotations=tuple(rotations),
    )


def _metal_rotation(metal, xyz, donors, assigned=None):
    """Row-vector map about the metal carrying its ideal atoms onto ``xyz``: satisfiers
    fix what they can, donors (on their ``assigned`` site, else best) choose the rest.
    """
    n_frame = 1 + len(metal.satisfiers)
    center = numpy.asarray(xyz[metal.atom], dtype=numpy.float64)
    b = numpy.array([xyz[j] for j in metal.satisfiers], dtype=numpy.float64)
    b = b.reshape(-1, 3) - center
    if not numpy.isfinite(center).all() or not numpy.isfinite(b).all():
        return None
    donors = numpy.asarray(donors, dtype=numpy.float64).reshape(-1, 3)
    placed = numpy.isfinite(donors).all(axis=1)
    donors = _unit(donors[placed] - center)
    if assigned is not None:
        assigned = numpy.asarray(assigned, dtype=numpy.int64)[placed]
    a = metal.ideal[1:n_frame] - metal.ideal[0]
    free = _unit(metal.ideal[n_frame:] - metal.ideal[0])
    candidates = _frame_candidates(a, b, free, donors)
    if len(candidates) == 1 or not len(donors):
        return candidates[0]

    def score(rotation):
        dots = donors @ (free @ rotation).T
        if assigned is not None:
            return float(dots[numpy.arange(len(donors)), assigned].sum())
        return float(dots.max(axis=1).sum())

    return max(candidates, key=score)


def _frame_candidates(a, b, free, donors):
    """Maps carrying satisfiers ``a`` onto ``b``, spun toward unit ``donors``."""
    if len(a) == 0:
        # no satisfiers: some site faces the first donor, spun toward the rest
        if not len(donors):
            return [numpy.eye(3)]
        out = []
        for r in free:
            out += _spins(_aligning(r, donors[0]), donors[0], free, donors[1:])
        return out
    u, s, vt = numpy.linalg.svd(a.T @ b)
    if s[1] < 1e-6 * s[0]:
        # collinear satisfiers fix an axis only
        axis = _unit(b[0])
        return _spins(_aligning(_unit(a[0]), axis), axis, free, donors)
    if s[2] < 1e-6 * s[0]:
        # coplanar satisfiers leave a mirror through their plane: both sides are
        # candidates, and the caller scores them.
        return [u @ vt, u @ numpy.diag([1.0, 1.0, -1.0]) @ vt]
    # non-coplanar satisfiers fix the frame, reflection included: 2FDN names its
    #    SF4 atoms in the mirror sense of the template
    return [u @ vt]


def _spins(start, axis, free, donors):
    """``start``, and ``start`` spun about ``axis`` to put a site on each donor."""
    out = [start]
    for d in donors:
        q = d - (d @ axis) * axis
        for r in free @ start:
            p = r - (r @ axis) * axis
            theta = math.atan2(float(axis @ numpy.cross(p, q)), float(p @ q))
            out.append(start @ _about(axis, theta).T)
    return out


def _about(axis, theta):
    """Column-vector rotation by ``theta`` about unit ``axis``."""
    k = numpy.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return numpy.eye(3) + math.sin(theta) * k + (1.0 - math.cos(theta)) * (k @ k)


def _aligning(u, v):
    """Row-vector rotation carrying unit ``u`` onto unit ``v``."""
    axis = numpy.cross(u, v)
    sin = numpy.linalg.norm(axis)
    if sin < 1e-9:
        if u @ v > 0:
            return numpy.eye(3)
        axis = numpy.cross(u, numpy.eye(3)[numpy.argmin(numpy.abs(u))])
        sin = 0.0
    return _about(_unit(axis), math.atan2(sin, float(u @ v))).T


def find_metal_geometries(
    canonical_ordering,
    chemical_db,
    res_types,
    coords,
    tolerance: float = 0.55,
    excluded_donor_residues=None,
    find_additional: bool = True,
    required_donors: Optional[Dict[Tuple[int, int], set]] = None,
):
    """Each metal residue's form and its assignment.

    ``res_types`` is ``int[n_poses, n_res]`` over the ordering's classes and
    ``coords`` ``float[n_poses, n_res, n_canonical_atoms, 3]`` with nan for an
    absent atom. Returns ``{(pose, res): special_case_key}`` and a list of
    ``((pose, res), MetalSiteAssignment)``. ``required_donors`` maps a metal
    to the ``(residue, canonical atom)`` donors the input bonds it to; they
    stay whatever their distance. With ``find_additional`` false only those
    are bonded.
    """
    table = _metal_table()
    table_vertices = {g["name"]: g["vertices"] for g in table["geometries"]}
    tables = _build_canonical_metal_tables(canonical_ordering, chemical_db, table)
    forms: Dict[Tuple[int, int], str] = {}
    if not tables.ion_for_class and not tables.cluster_for_class:
        return forms, []

    rt = numpy.asarray(res_types)
    is_metal_class = numpy.isin(rt, [*tables.ion_for_class, *tables.cluster_for_class])
    if not is_metal_class.any():
        return forms, []
    xyz = numpy.asarray(coords)
    excluded = (
        numpy.zeros(rt.shape, dtype=bool)
        if excluded_donor_residues is None
        else numpy.asarray(excluded_donor_residues)
    )
    assignments = []
    donor_tables = {}

    for pose, res in zip(*numpy.nonzero(is_metal_class)):
        pose, res = int(pose), int(res)
        if pose not in donor_tables:
            donor_tables[pose] = _pose_donor_table(pose, rt, xyz, excluded, tables)
        donor_table = donor_tables[pose]
        cls = int(rt[pose, res])
        if cls in tables.cluster_for_class:
            cluster = tables.cluster_for_class[cls]
            forms[pose, res] = cluster.variant
            got = _assign_cluster_site(
                pose,
                res,
                cluster,
                xyz,
                donor_table,
                table,
                required_donors,
                tolerance,
                find_additional,
            )
            assignments.append(((pose, res), got))
            continue
        ion = tables.ion_for_class[cls]
        metal_xyz = xyz[pose, res, tables.metal_atom_index[cls]]
        if not numpy.all(numpy.isfinite(metal_xyz)):
            continue

        donor_xyz, donor_elements, donor_atoms = _donors_excluding(donor_table, res)
        wanted = (required_donors or {}).get((pose, res), set())
        for missing in wanted - set(donor_atoms):
            logger.warning(
                "declared bond from residue %d to atom %d of residue %d is not "
                "to a resolved metal donor; ignored",
                res,
                missing[1],
                missing[0],
            )
        if not find_additional:
            kept = [i for i, atom in enumerate(donor_atoms) if atom in wanted]
            donor_xyz = [donor_xyz[i] for i in kept]
            donor_elements = [donor_elements[i] for i in kept]
            donor_atoms = [donor_atoms[i] for i in kept]
        required = [i for i, atom in enumerate(donor_atoms) if atom in wanted]

        got = _assign_one(
            metal_xyz,
            ion,
            numpy.asarray(donor_xyz).reshape(-1, 3),
            donor_elements,
            table,
            metal_index=res,
            tolerance=tolerance,
            required=required,
        )
        # an untemplated ion, or one with nothing in range, still needs a block
        # type: fall back on the ion's most common geometry
        geometry = got.geometry or ion["geometries"][0]
        n_sites = len(table_vertices[geometry])
        if got.geometry is None and n_sites:
            got = attr.evolve(
                got,
                geometry=geometry,
                how_chosen=got.how_chosen + "; default geometry",
                n_open_sites=n_sites - got.n_donors,
            )
        forms[pose, res] = geometry
        got = attr.evolve(got, donor_atoms=tuple(donor_atoms[i] for i in got.donors))
        assignments.append(((pose, res), got))
    return forms, assignments


def _metal_donor_patch(base_name: str, atom: str, n_metals: int = 1) -> VariantType:
    """A patch giving ``atom`` a connection per metal: metal_<atom>, metal2_<atom>, ...
    Named for its last connection, so a patched type's name is one of its connections.
    """
    names = [f"metal_{atom}"] + [f"metal{k}_{atom}" for k in range(2, n_metals + 1)]
    prefix = f"metal{n_metals}" if n_metals > 1 else "metal"
    return VariantType(
        name=f"{prefix}_{base_name}_{atom}",
        display_name=names[-1],
        pattern="",
        remove_atoms=(),
        add_atoms=(),
        add_atom_aliases=(),
        modify_atoms=(),
        add_connections=tuple(
            Connection(name=name, atom=f"<{atom}>", kinematic=False) for name in names
        ),
        add_bonds=(),
        icoors=(),
        applies_to=VariantScope(base_names=(base_name,)),
    )


def donor_patches(canonical_ordering, chemical_db, res_types, assignments):
    """One patch per (base type, atom, metal count) an assigned donor needs, on every
    base type of the class where that atom donates (the residue's is chosen later).
    """
    atom_type = {at.name: at for at in chemical_db.atom_types}
    bases = defaultdict(list)
    for res in chemical_db.residues:
        if res.name == res.base_name:
            bases[res.io_equiv_class].append(res)
    classes = canonical_ordering.restype_io_equiv_classes
    n_metals = Counter(
        (pose, res, atom) for (pose, _), got in assignments for res, atom in got.donor_atoms
    )
    patches = {}
    for (pose, res, atom), n in n_metals.items():
        equiv_class = classes[int(res_types[pose, res])]
        name = canonical_ordering.restypes_ordered_atom_names[equiv_class][atom]
        for base in bases[equiv_class]:
            # the atom may be the base's own or one a variant adds (a C-terminal OXT)
            atoms = [
                *base.atoms,
                *(
                    a
                    for v in chemical_db.variants
                    if v.applies_to.matches(base)
                    for a in v.add_atoms
                ),
            ]
            if any(a.name == name and atom_type[a.atom_type].is_metal_donor for a in atoms):
                patches[(base.name, name, n)] = _metal_donor_patch(base.name, name, n)
    return tuple(patches.values())


def metal_connection_rows(assignments):
    """(pose, metal, site, donor, donor canonical atom) per filled site; an
    untemplated ion's donors fill its sites in order.
    """
    rows = []
    for (pose, metal), got in assignments:
        sites = got.vertex_for_donor or range(len(got.donor_atoms))
        for site, (res, atom) in zip(sites, got.donor_atoms):
            rows.append((pose, metal, int(site), int(res), int(atom)))
    return rows


def _assign_crowded(metal_index, element, ox, geometry, vertices, directions, keep, excess):
    """More candidates than sites: keep those closest to ideal and drop the rest."""
    n_sites = len(vertices)
    order = numpy.argsort(excess)
    chosen = numpy.sort(order[:n_sites])
    dropped = numpy.sort(order[n_sites:])
    fit = _fit_geometry(directions[chosen], numpy.asarray(vertices))
    logger.info(
        "%s%d+ has %d candidates for %d sites; dropped %d beyond ideal",
        element,
        ox,
        len(keep),
        n_sites,
        len(dropped),
    )
    return MetalSiteAssignment(
        metal=metal_index,
        element=element,
        oxidation_state=ox,
        geometry=geometry,
        how_chosen="directions, crowded",
        donors=tuple(int(keep[i]) for i in chosen),
        vertex_for_donor=fit.vertex_for_donor if fit else (),
        n_open_sites=fit.n_open_sites if fit else None,
        rejected=tuple(int(keep[i]) for i in dropped),
        rotation=fit.rotation if fit else None,
    )


def _place_cluster_virtuals(bt, coords, missing, rotations):
    """Carry each metal's ideal free-site virtuals by its fitted rotation."""
    ideal = numpy.asarray(bt.ideal_coords, dtype=numpy.float64)  # in icoor order
    for site, rotation in zip(bt.metal_sites, rotations):
        virts = [bt.atom_to_idx[v] for v in site.site_virts]
        if rotation is None or not virts or not missing[virts].any():
            continue
        metal = coords[bt.atom_to_idx[site.metal_atom]].astype(numpy.float64)
        template = ideal[bt.icoors_index[site.metal_atom]]
        for j in virts:
            offset = ideal[bt.icoors_index[bt.atoms[j].name]] - template
            coords[j] = metal + offset @ rotation
            missing[j] = False


def place_site_virtuals(bt, coords, missing, got: MetalSiteAssignment) -> None:
    """Place one metal block's site virtuals along its fitted directions.

    ``coords`` (``[n_atoms, 3]``) and ``missing`` (``bool[n_atoms]``) are the
    block's own atoms and are edited in place. A site virtual has no frame of
    bonded atoms to be built from, so it is placed here.
    """
    if _is_metal_cluster(bt):
        _place_cluster_virtuals(bt, coords, missing, got.metal_rotations)
        return
    site = bt.metal_sites[0]
    if not site.site_virts or site.internal_satisfiers:
        return
    if {a.name for a in bt.atoms} != {site.metal_atom, *site.site_virts}:
        return  # a cofactor orients its virtuals from its own atoms
    vertices_for = {g["name"]: g["vertices"] for g in _metal_table()["geometries"]}
    rotation = got.rotation if got.geometry == site.geometry else None
    rotation = numpy.eye(3) if rotation is None else rotation
    dist = {ic.name: ic.d for ic in bt.icoors}
    verts = numpy.asarray(vertices_for[site.geometry], dtype=numpy.float64)
    verts /= numpy.linalg.norm(verts, axis=1, keepdims=True)
    metal = coords[bt.atom_to_idx[site.metal_atom]].astype(numpy.float64)
    for vertex, name in zip(verts @ rotation.T, site.site_virts):
        j = bt.atom_to_idx[name]
        coords[j] = metal + vertex * dist[name]
        missing[j] = False


__all__ = [
    "MetalSiteAssignment",
    "find_metal_geometries",
    "donor_patches",
    "metal_connection_rows",
    "place_site_virtuals",
]
