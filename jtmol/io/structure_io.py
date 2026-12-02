"""Conversion between structure files, AtomArrays and PoseStacks.

Counterpart of ``tmol.io._structure_io``. Every file goes through a biotite
AtomArray: a file is read into one and a pose is built from it, and a pose is
written by way of one.

Reading uses biotite alone, where upstream reads through AtomWorks. What that
leaves out:

* Alternate locations: the first one listed per atom is kept. Upstream keeps
  one per group of linked residues.
* No component-dictionary supplementation: an unresolved atom is absent from
  the array instead of being present with NaN coordinates, and no hydrogens
  are added for a pH.
* ``.zst`` compression is not read; ``.gz`` is.
* MOL2 needs RDKit, which is an optional dependency. A MOL2 molecule takes
  the residue name of its substructure record, as upstream documents;
  upstream 1.0.0 itself names every molecule "L_1" unless told otherwise.
"""

from __future__ import annotations

import gzip
import io
from pathlib import Path
from typing import IO, Any, Optional, Union

import biotite.structure as struc
import biotite.structure.io.mol as mol
import biotite.structure.io.pdbx as pdbx
import numpy as np
from biotite.structure.io.pdb import PDBFile

READ_FORMATS = ("pdb", "cif", "mol2", "sdf")
WRITE_FORMATS = ("pdb", "cif")

StructureSource = Union[str, Path, IO]

_FORMAT_FOR_EXTENSION = {
    ".pdb": "pdb",
    ".ent": "pdb",
    ".cif": "cif",
    ".mmcif": "cif",
    ".bcif": "cif",
    ".mol2": "mol2",
    ".sdf": "sdf",
    ".mol": "sdf",
}
_GZIP_EXTENSIONS = (".gz", ".gzip")
_PDB_RECORDS = ("ATOM  ", "HETATM", "HEADER", "MODEL ", "CRYST1", "REMARK", "COMPND")
_MISSING_CIF_VALUE = ("", ".", "?")


def _is_text(source) -> bool:
    """True for a str holding file contents and not a path."""
    return isinstance(source, str) and "\n" in source


def _format_from_extension(path) -> Optional[str]:
    """The format a path's extension names, ignoring a compression suffix."""
    path = Path(path)
    if path.suffix.lower() in _GZIP_EXTENSIONS:
        path = path.with_suffix("")
    return _FORMAT_FOR_EXTENSION.get(path.suffix.lower())


def _format_from_contents(text: str) -> Optional[str]:
    """The format text is written in, from its leading records."""
    if "@<TRIPOS>" in text:
        return "mol2"
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    if lines[0].startswith("data_") or "\n_atom_site." in text:
        return "cif"
    if (
        "M  END" in text
        or "$$$$" in text
        or any(line.rstrip().endswith(("V2000", "V3000")) for line in lines[:5])
    ):
        return "sdf"
    if any(line.startswith(_PDB_RECORDS) for line in lines):
        return "pdb"
    return None


def _read_contents(source) -> Union[str, bytes]:
    """Text of a str-contents, stream or path source; bytes for binary CIF."""
    if _is_text(source):
        return source
    if isinstance(source, (str, Path)):
        data = Path(source).read_bytes()
        if Path(source).suffix.lower() in _GZIP_EXTENSIONS:
            data = gzip.decompress(data)
    else:
        data = source.read()
        if hasattr(source, "seek"):
            source.seek(0)
    if isinstance(data, bytes):
        try:
            return data.decode()
        except UnicodeDecodeError:
            return data
    return data


def _validate_format(fmt, allowed):
    if fmt not in allowed:
        raise ValueError(f"format must be one of {allowed}, not {fmt!r}")


def atom_array_from_file(
    source: StructureSource,
    format: Optional[str] = None,
    *,
    model: int = 1,
    assembly_id: Optional[str] = None,
    res_name: Optional[str] = None,
) -> struc.AtomArray:
    """Read a PDB, CIF, MOL2 or SDF structure into an AtomArray.

    Names, coordinates, hydrogens, occupancies and B-factors are kept as
    supplied, and the array carries bonds: those the file declares, and for
    PDB and CIF those biotite's component dictionary gives each residue.

    Args:
        source: A path, the file's text, or a stream. Paths may be gzip
            compressed. CIF may be binary CIF.
        format: One of "pdb", "cif", "mol2", "sdf". Inferred from the
            extension, or else the contents, when None.
        model: Model to read from a PDB or CIF.
        assembly_id: Biological assembly to build from a CIF. Chains are
            named "<author chain>_<copy number>".
        res_name: Residue name for a MOL2 or SDF molecule. When None, the name
            in a MOL2 file's substructure record, or else "L_1".
    """
    fmt = format
    if fmt is None and isinstance(source, (str, Path)) and not _is_text(source):
        fmt = _format_from_extension(source)
    contents = _read_contents(source)
    if fmt is None:
        # binary CIF is the only binary format read
        fmt = "cif" if isinstance(contents, bytes) else _format_from_contents(contents)
        if fmt is None:
            raise ValueError(
                f"Cannot infer the structure format; pass format= as one of {READ_FORMATS}"
            )
    _validate_format(fmt, READ_FORMATS)
    if fmt == "pdb":
        if assembly_id is not None:
            raise ValueError("assembly_id needs a CIF; a PDB file is read as written")
        return PDBFile.read(io.StringIO(contents)).get_structure(
            model=model,
            extra_fields=["b_factor", "occupancy", "charge"],
            include_bonds=True,
        )
    if fmt == "cif":
        return _atom_array_from_cif(contents, model, assembly_id)
    if assembly_id is not None:
        raise ValueError("assembly_id needs a CIF")
    return _atom_array_from_small_molecule(contents, fmt, res_name)


def _atom_array_from_cif(contents, model, assembly_id):
    if isinstance(contents, bytes):
        cif = pdbx.BinaryCIFFile.read(io.BytesIO(contents))
    else:
        cif = pdbx.CIFFile.read(io.StringIO(contents))
    site = cif.block["atom_site"]
    extra = [
        field
        for field, column in (
            ("b_factor", "B_iso_or_equiv"),
            ("occupancy", "occupancy"),
            ("charge", "pdbx_formal_charge"),
        )
        if column in site
    ]
    kwargs = dict(model=model, extra_fields=extra, include_bonds=True)
    if assembly_id is None:
        return pdbx.get_structure(cif, **kwargs)
    array = pdbx.get_assembly(cif, assembly_id=assembly_id, **kwargs)
    # Symmetry copies share an author chain id, and a chain id is what
    # separates chains when the pose is built. Upstream names each copy
    # "<label chain>_<copy>"; the author chain id is kept here as the stem.
    if "sym_id" in array.get_annotation_categories():
        copy = np.unique(array.sym_id, return_inverse=True)[1]
        array.chain_id = np.array([f"{c}_{n + 1}" for c, n in zip(array.chain_id, copy)])
    return array


def _unique_atom_names(names):
    """Names in order, a repeated one taking a numeric suffix (C2' then C2'2),
    which is how Rosetta's mol2genparams and upstream tell them apart."""
    seen: dict = {}
    reserved, used, out = set(names), set(), []
    for raw in names:
        seen[raw] = seen.get(raw, 0) + 1
        name = raw if seen[raw] == 1 else f"{raw}{seen[raw]}"
        while name in used or (seen[raw] > 1 and name in reserved):
            seen[raw] += 1
            name = f"{raw}{seen[raw]}"
        used.add(name)
        out.append(name)
    return out


def _atom_array_from_small_molecule(text, fmt, res_name):
    """A MOL2, SDF or MOL molecule as one hetero residue on chain L."""
    if fmt == "sdf":
        reader = mol.SDFile if "$$$$" in text else mol.MOLFile
        array = mol.get_structure(reader.read(io.StringIO(text)))
        elements = np.char.capitalize(array.element.astype(str))
        array.atom_name = np.array([f"{e}{i + 1}" for i, e in enumerate(elements)])
        file_name = None
    else:
        try:
            from rdkit import Chem
        except ImportError as exc:
            raise ImportError(
                "Reading MOL2 needs RDKit; install jtmol with the 'ligand' extra"
            ) from exc
        from biotite.interface import rdkit as rdkit_interface

        # A bond of undefined order leaves the chemistry to guesswork.
        bonds = text.partition("@<TRIPOS>BOND")[2].partition("@<TRIPOS>")[0]
        for fields in (line.split() for line in bonds.splitlines()):
            if len(fields) >= 4 and fields[3] not in ("1", "2", "3", "4", "ar", "am"):
                raise ValueError(
                    f"Undefined MOL2 bond order {fields[3]!r} between atom IDs "
                    f"{fields[1]} and {fields[2]}; supply explicit chemical bond orders"
                )
        molecule = Chem.MolFromMol2Block(text, removeHs=False)
        if molecule is None:
            raise ValueError("RDKit could not parse the MOL2 molecule")
        array = rdkit_interface.from_mol(molecule, add_hydrogen=False)
        if isinstance(array, struc.AtomArrayStack):
            array = array[0]
        array.atom_name = np.array(
            _unique_atom_names([atom.GetProp("_TriposAtomName") for atom in molecule.GetAtoms()])
        )
        # The record after the SUBSTRUCTURE tag reads "<id> <name> <root atom> ...".
        fields = text.partition("@<TRIPOS>SUBSTRUCTURE")[2].split()
        file_name = fields[1] if len(fields) > 1 else None
    array.res_name = np.full(len(array), res_name or file_name or "L_1")
    array.chain_id = np.full(len(array), "L")
    array.res_id = np.ones(len(array), dtype=int)
    array.hetero = np.ones(len(array), dtype=bool)
    return array


def _pdb_text(atom_array) -> str:
    pdb_file = PDBFile()
    pdb_file.set_structure(atom_array)
    output = io.StringIO()
    pdb_file.write(output)
    return output.getvalue()


def _cif_text(atom_array) -> str:
    cif = pdbx.CIFFile()
    pdbx.set_structure(
        cif, atom_array, data_block="jtmol", include_bonds=atom_array.bonds is not None
    )
    _number_label_seq_ids(cif.block)
    output = io.StringIO()
    cif.write(output)
    return output.getvalue()


def _number_label_seq_ids(block):
    """Number label_seq_id 1..N in each chain that has insertion codes.

    biotite writes the author residue number as label_seq_id, so residues told
    apart only by insertion code (Kabat 99, 99A) would share one label residue,
    which readers key on. Author numbering is left as written.
    """
    site = block["atom_site"]
    asym = site["label_asym_id"].as_array(str)
    seq = site["label_seq_id"].as_array(str)
    ins = site["pdbx_PDB_ins_code"].as_array(str)
    chains = set(asym[~np.isin(ins, _MISSING_CIF_VALUE)])
    if not chains:
        return
    label: dict = {}
    count = dict.fromkeys(chains, 0)
    for key in zip(asym, seq, ins):
        if key[0] in chains and key[1] not in _MISSING_CIF_VALUE and key not in label:
            count[key[0]] += 1
            label[key] = str(count[key[0]])
    site["label_seq_id"] = np.array([label.get(k, k[1]) for k in zip(asym, seq, ins)])
    if "struct_conn" not in block:
        return
    conn = block["struct_conn"]
    for p in ("1", "2"):
        n = len(conn[f"ptnr{p}_label_seq_id"].as_array(str))
        code = f"pdbx_ptnr{p}_PDB_ins_code"
        keys = zip(
            conn[f"ptnr{p}_label_asym_id"].as_array(str),
            conn[f"ptnr{p}_label_seq_id"].as_array(str),
            conn[code].as_array(str) if code in conn else [""] * n,
        )
        conn[f"ptnr{p}_label_seq_id"] = np.array([label.get(k, k[1]) for k in keys])


_WRITERS = {"pdb": _pdb_text, "cif": _cif_text}


def file_from_atom_array(
    atom_array: Union[struc.AtomArray, struc.AtomArrayStack],
    path: Optional[Union[str, Path]] = None,
    format: Optional[str] = None,
) -> Union[str, Path]:
    """Write an AtomArray as PDB or CIF; return the text when path is None.

    Args:
        atom_array: Structure to write.
        path: Where to write.
        format: "pdb" or "cif". Inferred from path's extension when None.
    """
    if format is None:
        if path is None:
            raise ValueError("Pass format= when writing without a path")
        format = _format_from_extension(path)
    _validate_format(format, WRITE_FORMATS)
    text = _WRITERS[format](atom_array)
    if path is None:
        return text
    path = Path(path)
    path.write_text(text)
    return path


def pose_stack_from_file(
    source: StructureSource,
    format: Optional[str] = None,
    *,
    model: int = 1,
    assembly_id: Optional[str] = None,
    residue_start: Optional[int] = None,
    residue_end: Optional[int] = None,
    **kwargs: Any,
):
    """Build a PoseStack from a PDB, CIF, MOL2 or SDF structure.

    Reads with :func:`atom_array_from_file` and builds with
    :func:`pose_stack_from_atom_array`, which takes the remaining keyword
    arguments. ``residue_start`` and ``residue_end`` select a half-open range
    of residues. Upstream's ``device`` argument has no counterpart: JAX places
    arrays itself.
    """
    from jtmol.io.pose_stack_from_biotite import pose_stack_from_atom_array

    array = atom_array_from_file(source, format, model=model, assembly_id=assembly_id)
    if residue_start is not None or residue_end is not None:
        boundaries = struc.get_residue_starts(array, add_exclusive_stop=True)
        start, stop, _ = slice(residue_start, residue_end).indices(len(boundaries) - 1)
        array = array[boundaries[start] : boundaries[stop]]
    return pose_stack_from_atom_array(array, **kwargs)


def file_from_pose_stack(
    pose_stack: Any,
    path: Optional[Union[str, Path]] = None,
    format: Optional[str] = None,
    **kwargs: Any,
) -> Union[str, Path]:
    """Write a PoseStack as PDB or CIF; return the text when path is None.

    Converts with :func:`atom_array_from_pose_stack`, which takes the
    remaining keyword arguments, and writes with :func:`file_from_atom_array`.
    """
    from jtmol.io.pose_stack_from_biotite import atom_array_from_pose_stack

    return file_from_atom_array(atom_array_from_pose_stack(pose_stack, **kwargs), path, format)


def pose_stack_from_pdb(pdb_input: Any, **kwargs: Any):
    """``pose_stack_from_file(pdb_input, "pdb")`` with ``no_optH=True`` as
    the default.

    Also takes the PDB as an iterable of lines. With ``no_optH=True`` the
    input's hydrogens stay where they are; :func:`pose_stack_from_file`
    packs them by default, as upstream does.
    """
    kwargs.setdefault("no_optH", True)
    if not isinstance(pdb_input, (str, Path)) and not hasattr(pdb_input, "read"):
        pdb_input = "".join(line.rstrip("\n") + "\n" for line in pdb_input)
    return pose_stack_from_file(pdb_input, "pdb", **kwargs)


def write_pose_stack_pdb(
    pose_stack: Any, path_or_file: Union[str, Path, IO], pose_index: Optional[int] = 0
) -> None:
    """Write one pose as PDB, or every pose as a MODEL when ``pose_index`` is None.

    An alias of ``file_from_pose_stack(..., format="pdb")``.
    """
    if pose_index is not None:
        pose_stack = pose_stack[pose_index]
    text = file_from_pose_stack(pose_stack, format="pdb")
    if hasattr(path_or_file, "write"):
        path_or_file.write(text)
    else:
        Path(path_or_file).write_text(text)


__all__ = [
    "READ_FORMATS",
    "WRITE_FORMATS",
    "atom_array_from_file",
    "file_from_atom_array",
    "file_from_pose_stack",
    "pose_stack_from_file",
    "pose_stack_from_pdb",
    "write_pose_stack_pdb",
]
