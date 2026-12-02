"""Shared pytest fixtures and loaders: paths to test structures and objects
built from them."""

from __future__ import annotations

import os

import pytest

import jtmol

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def from_pdb(*path):
    """A loader of ``(pose, beta2016 score function)`` for a file under ``data``."""
    return lambda: (
        jtmol.pose_stack_from_pdb(os.path.join(DATA, *path)),
        jtmol.beta2016_score_function(),
    )


def prepared_ligand():
    """``(pose, score function)`` of the HIV RT complex with its ligand prepared."""
    pytest.importorskip("rdkit")
    pytest.importorskip("openbabel")
    from jtmol.io.pose_stack_from_biotite import pose_stack_from_atom_array
    from jtmol.io.structure_io import atom_array_from_file

    pose, context = pose_stack_from_atom_array(
        atom_array_from_file(os.path.join(DATA, "ligand_tmol1", "hivrt_lg1.cif")),
        prepare_ligands=True, ligand_seed=0, no_optH=True, return_context=True,
    )  # fmt: skip
    return pose, jtmol.beta2016_score_function(param_db=context.parameter_database)


@pytest.fixture(scope="session")
def test_data_dir() -> str:
    """Absolute path to ``jtmol/tests/data``."""
    return DATA


@pytest.fixture(scope="session")
def pdb_1ubq(test_data_dir: str) -> str:
    return os.path.join(test_data_dir, "1ubq.pdb")


@pytest.fixture(scope="session")
def pdb_1qys(test_data_dir: str) -> str:
    return os.path.join(test_data_dir, "1qys.pdb")


@pytest.fixture(scope="session")
def default_score_function():
    from jtmol import beta2016_score_function

    return beta2016_score_function()


@pytest.fixture(scope="session")
def pose_stack_1ubq(pdb_1ubq: str):
    from jtmol.io import pose_stack_from_pdb

    return pose_stack_from_pdb(pdb_1ubq)
