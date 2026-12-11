# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""IgGM common utilities."""

from .comm import all_logging_disabled, get_rand_str
from .csv_utils import (
    is_task_completed,
    read_ranking_csv,
    write_batch_summary,
    write_ranking_csv,
)
from .diff_util import (
    IGSO3Buffer,
    IsotropicGaussianSO3,
    calc_trsl_vec,
    ptr2ss,
    replace_with_mask,
    rota2quat,
    so3_scale,
    ss2ptr,
)
from .env import seed_all_rng, setup, setup_logger
from .file import download_file, get_tmp_dpath, jdump, jload
from .json_loader import (
    build_chains_from_fasta,
    build_chains_from_json_entry,
    infer_task_from_chains,
    load_json_entries,
)
from .registry import Registry
from .tensor import cdist, clone, to_device, to_tensor


def Rosetta_relax(pdb_file):
    """Run Rosetta FastRelax on a PDB file in place.

    PyRosetta is imported lazily so that environments without it can still
    import IgGM.utils.
    """
    import pyrosetta
    pyrosetta.init()
    from pyrosetta import create_score_function, pose_from_pdb
    from pyrosetta.rosetta.core.pack.task import TaskFactory, operation
    from pyrosetta.rosetta.core.select import residue_selector as selections
    from pyrosetta.rosetta.core.select.movemap import (
        MoveMapFactory,
        move_map_action,
    )
    from pyrosetta.rosetta.protocols.relax import FastRelax

    print(f'Rosetta processing {pdb_file} for Relax')

    pose = pose_from_pdb(pdb_file)
    scorefxn = create_score_function('ref2015')

    tf = TaskFactory()
    tf.push_back(operation.InitializeFromCommandline())
    tf.push_back(operation.RestrictToRepacking())
    tf.push_back(operation.PreventRepacking())

    all_residue_selector = selections.ResidueIndexSelector()
    if pose.num_chains() == 2:
        all_residue_selector.set_index_range(1, len(pose.chain_sequence(1)))
    else:
        all_residue_selector.set_index_range(
            1, len(pose.chain_sequence(1)) + len(pose.chain_sequence(2)))

    nbr_selector = selections.NeighborhoodResidueSelector()
    nbr_selector.set_focus_selector(all_residue_selector)
    nbr_selector.set_include_focus_in_subset(True)
    tf.push_back(operation.OperateOnResidueSubset(
        operation.PreventRepackingRLT(), nbr_selector, flip_subset=True))

    movemap = MoveMapFactory()
    movemap.add_bb_action(move_map_action.mm_enable, all_residue_selector)
    movemap.add_chi_action(move_map_action.mm_enable, nbr_selector)
    mm = movemap.create_movemap_from_pose(pose)

    fastrelax = FastRelax()
    fastrelax.set_scorefxn(scorefxn)
    fastrelax.set_movemap(mm)
    fastrelax.set_task_factory(tf)
    fastrelax.apply(pose)

    pose.dump_pdb(pdb_file)
