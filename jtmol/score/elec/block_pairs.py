"""Block-pair energies of the electrostatic term.

Upstream reference: ``elec_pose_score.impl.hh``. The energy of an atom pair
belongs to the pair of blocks the two atoms are in.
"""

from __future__ import annotations

from typing import Any

from jtmol.score.scoring_module import edge_list_energies, edge_list_setup


def setup(term: Any, pose_stack: Any, skin: float) -> dict[str, Any]:
    # fa_elec is zero from max_dis on.
    return edge_list_setup(term, pose_stack, float(term.global_params.max_dis), skin)


energies = edge_list_energies
