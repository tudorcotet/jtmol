"""Block-pair energies of the LJ/LK term.

Upstream reference: ``ljlk_pose_score.impl.hh``. The energy of an atom pair
belongs to the pair of blocks the two atoms are in.
"""

from __future__ import annotations

from typing import Any

from jtmol.score.scoring_module import edge_list_energies, edge_list_setup


def setup(term: Any, pose_stack: Any, skin: float) -> dict[str, Any]:
    # LJ and LK are zero from max_dis on.
    cutoff = float(term.param_db.scoring.ljlk.global_parameters.max_dis)
    return edge_list_setup(term, pose_stack, cutoff, skin)


energies = edge_list_energies
