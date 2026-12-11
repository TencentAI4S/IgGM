# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""PDB file fixer wrappers around openmm/pdbfixer."""

import logging
import os
import shutil
import subprocess

from openmm.app import PDBFile
from pdbfixer import PDBFixer

from IgGM.utils import get_rand_str


class PdbFixer:
    """Add missing atoms / residues to a PDB file."""

    def __init__(self):
        self.n_repts = 2  # max number of CLI retries
        self.out_dpath = os.getenv('DEBUG_OUT_DIR')  # dump dir for problematic PDBs

    def add_atoms_cli(self, pdb_fpath_src, pdb_fpath_dst):
        """Add missing heavy atoms via the ``pdbfixer`` CLI.

        On failure, copy the source PDB to ``DEBUG_OUT_DIR`` for inspection and
        fall back to copying it as the output to keep the pipeline running.
        """
        os.makedirs(os.path.dirname(os.path.realpath(pdb_fpath_dst)), exist_ok=True)
        cmd_str = f'pdbfixer {pdb_fpath_src} --output {pdb_fpath_dst} --add-atoms heavy'
        for _ in range(self.n_repts):
            subprocess.call(cmd_str, shell=True)
            if os.path.exists(pdb_fpath_dst):
                break

        if not os.path.exists(pdb_fpath_dst):
            logging.warning('failed to add side-chain atoms for %s', pdb_fpath_src)
            if self.out_dpath:
                rand_str = get_rand_str()
                pdb_fpath_dbg = os.path.join(self.out_dpath, f'{rand_str}.pdb')
                os.makedirs(self.out_dpath, exist_ok=True)
                shutil.copyfile(pdb_fpath_src, pdb_fpath_dbg)
                logging.warning('problematic PDB file saved to %s', pdb_fpath_dbg)
            shutil.copyfile(pdb_fpath_src, pdb_fpath_dst)

    def add_atoms_api(self, pdb_fpath_src, pdb_fpath_dst, bb_only=False):
        """Add missing atoms via the ``pdbfixer`` Python API.

        Args:
            pdb_fpath_src: input PDB path.
            pdb_fpath_dst: output PDB path.
            bb_only: if True, only add the backbone oxygen atoms.
        """
        fixer = PDBFixer(filename=pdb_fpath_src)
        fixer.findMissingResidues()
        fixer.findMissingAtoms()
        if bb_only:
            for key, atoms in fixer.missingAtoms.items():
                fixer.missingAtoms[key] = [a for a in atoms if a.name == 'O']
            fixer.missingTerminals = {}
        fixer.addMissingAtoms()

        os.makedirs(os.path.dirname(os.path.realpath(pdb_fpath_dst)), exist_ok=True)
        with open(pdb_fpath_dst, 'w', encoding='UTF-8') as o_file:
            PDBFile.writeFile(fixer.topology, fixer.positions, o_file)
