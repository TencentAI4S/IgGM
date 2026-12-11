#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""Generate batch JSON files for IgGM predictions from real structure data.

This script reads a dataset directory containing FASTA and PDB files and
produces batch prediction JSON files compatible with the IgGM design.py JSON
input format.

Two task modes are supported:
  - seq2str: structure prediction (uses full native sequences, no X)
  - design:  sequence design (residues in the specified CDR region become X)

Dataset directory layout:
    dataset_dir/
    ├── prot_ids.txt                    # protein ID list (one per line)
    ├── pdb.files.native/               # native PDB files
    │   ├── 7trh_H_B_G.pdb
    │   └── ...
    ├── fasta.files.native/             # native FASTA files (full sequences)
    │   ├── 7trh_H_B_G.fasta
    │   └── ...
    └── fasta.files.design/             # design FASTA files (CDR marked with X)
        ├── h_cdr3/
        │   ├── 7trh_H_B_G.fasta
        │   └── ...
        ├── all_cdr/
        │   └── ...
        └── ...

Usage examples:
    # Structure prediction task (seq2str), with automatic epitope calculation
    python scripts/gen_batch_json.py \\
        --dataset_dir /data/IgGM/tests/public/SAb-23-H2-Ab \\
        --task seq2str \\
        --antigen_path_mode project_relative \\
        --calc_epitope \\
        --output batch_seq2str.json

    # Sequence design task (design), using the X markers in h_cdr3
    python scripts/gen_batch_json.py \\
        --dataset_dir /data/IgGM/tests/public/SAb-23-H2-Ab \\
        --task design \\
        --cdr_type h_cdr3 \\
        --antigen_path_mode project_relative \\
        --calc_epitope \\
        --output batch_design_h_cdr3.json

    # Specify the seed list and antigen chain ID
    python scripts/gen_batch_json.py \\
        --dataset_dir /data/IgGM/tests/public/SAb-23-H2-Ab \\
        --task seq2str \\
        --seeds 42 52 62 72 82 \\
        --antigen_path_mode absolute \\
        --antigen_id A \\
        --output batch_seq2str.json

Output JSON format:
    [
        {
            "name": "7trh_H_B_G",
            "modelSeeds": [42, 52, 62, 72, 82],
            "sequences": [
                {
                    "protein": {
                        "id": "H",
                        "sequence": "EVQLVESGG..."
                    }
                },
                {
                    "protein": {
                        "id": "L",
                        "sequence": "SYELTQSPS..."
                    }
                },
                {
                    "protein": {
                        "id": "A",
                        "sequence": "ASAPLHLGK...",
                        "antigen_path": "/path/to/7trh_H_B_G.pdb",
                        "antigen_id": "A",
                        "antigen_epitope": [5, 12, 13, 14, 55, 56]
                    }
                }
            ],
            "dialect": "IgGM",
            "version": 1
        },
        ...
    ]

Field descriptions:
    - antigen_path: antigen PDB file path (project-relative or absolute)
    - antigen_id: actual chain ID of the antigen in the PDB file (used by
      PdbParser.load to locate the chain). The user-provided PDB may contain
      only the antigen (the chain ID is not necessarily A) or a full complex;
      this field ensures the loader finds the antigen chain correctly.
    - antigen_epitope: list of epitope residue indices (1-indexed) marking
      antigen residues that bind the antibody. Can be computed automatically
      from a complex PDB with --calc_epitope (CA distance < 8 Å) or specified
      manually by the user.
"""

import argparse
import functools
import json
import logging
import os
import sys
from pathlib import Path

sys.path.append('.')


def _setup_torch():
    """Lazy import torch and patch torch.load."""
    import torch
    _original_torch_load = torch.load

    @functools.wraps(_original_torch_load)
    def _patched_torch_load(*args, **kwargs):
        kwargs['weights_only'] = False
        return _original_torch_load(*args, **kwargs)

    torch.load = _patched_torch_load
    return torch


def parse_fasta(fasta_path):
    """Parse a multi-chain FASTA file.

    Returns:
        sequences: list of sequences
        ids: list of chain IDs
    """
    from IgGM.protein.parser import parse_fasta as iggm_parse_fasta
    sequences, ids, _ = iggm_parse_fasta(fasta_path)
    return sequences, ids


def calc_epitope_from_complex(pdb_path, chain_ids, sequences, dist_thres=8.0):
    """Automatically compute antigen epitope residues from a complex PDB.

    Computes the minimum CA-atom distance between the antibody (ligand) and
    the antigen (receptor) chains, marking antigen residues closer than the
    threshold as epitope residues.

    Convention: the last chain in chain_ids and sequences is the antigen
    (receptor); all preceding chains are antibody chains (ligand).

    Args:
        pdb_path: complex PDB file path
        chain_ids: list of chain IDs, e.g. ['H', 'L', 'A']
        sequences: corresponding list of sequences
        dist_thres: distance threshold (Å), default 8.0

    Returns:
        epitope_indices: epitope residue indices (1-indexed), e.g.
            [5, 12, 13, 14, 55], or None if the calculation fails
    """
    import torch
    from IgGM.protein.parser import PdbParser
    from IgGM.protein import ProtStruct
    from IgGM.utils import cdist

    receptor_id = chain_ids[-1]
    ligand_ids = chain_ids[:-1]

    try:
        # Load ligand chain coordinates and concatenate
        ligand_seqs = []
        ligand_cords = []
        ligand_cmsks = []
        for cid, seq in zip(ligand_ids, sequences[:-1]):
            aa_seq, atom_cord, atom_cmsk, _, err = PdbParser.load(
                pdb_path, chain_id=cid, aa_seq=seq)
            if err is not None:
                aa_seq, atom_cord, atom_cmsk, _, err = PdbParser.load(
                    pdb_path, chain_id=cid)
            if err is not None:
                raise RuntimeError(f'Cannot load chain {cid}: {err}')
            ligand_seqs.append(aa_seq)
            ligand_cords.append(atom_cord)
            ligand_cmsks.append(atom_cmsk)

        ligand_seq = ''.join(ligand_seqs)
        ligand_cord = torch.cat(ligand_cords, dim=0)
        ligand_cmsk = torch.cat(ligand_cmsks, dim=0)

        # Load receptor (antigen) chain coordinates
        aa_seq_ag, atom_cord_ag, atom_cmsk_ag, _, err = PdbParser.load(
            pdb_path, chain_id=receptor_id, aa_seq=sequences[-1])
        if err is not None:
            aa_seq_ag, atom_cord_ag, atom_cmsk_ag, _, err = PdbParser.load(
                pdb_path, chain_id=receptor_id)
        if err is not None:
            raise RuntimeError(f'Cannot load antigen chain {receptor_id}: {err}')

        # Extract CA atom coordinates
        cord_ca_lig = ProtStruct.get_atoms(ligand_seq, ligand_cord, ['CA'])
        cmsk_ca_lig = ProtStruct.get_atoms(ligand_seq, ligand_cmsk, ['CA'])
        cord_ca_ag = ProtStruct.get_atoms(aa_seq_ag, atom_cord_ag, ['CA'])
        cmsk_ca_ag = ProtStruct.get_atoms(aa_seq_ag, atom_cmsk_ag, ['CA'])

        # Compute the distance matrix
        dist_mat = cdist(cord_ca_ag, cord_ca_lig)  # (L_ag, L_lig)
        dist_max = torch.max(dist_mat)
        dist_mat = dist_mat + dist_max * (1 - torch.outer(cmsk_ca_ag, cmsk_ca_lig))

        # Distance from each antigen residue to the nearest ligand residue
        dist_min = torch.min(dist_mat, dim=1)[0]  # (L_ag,)
        epitope_mask = torch.lt(dist_min, dist_thres)

        # Convert to a 1-indexed residue index list
        epitope_indices = (torch.where(epitope_mask)[0] + 1).tolist()

        return epitope_indices

    except Exception as e:
        logging.warning('Failed to calculate epitope (%s): %s', pdb_path, e)
        return None


def build_entry(name, sequences, ids, pdb_path, seeds, antigen_id=None, epitope=None):
    """Build the JSON entry for a single protein.

    Args:
        name: protein name (e.g. '7trh_H_B_G')
        sequences: list of sequences
        ids: list of chain IDs
        pdb_path: antigen PDB file path
        seeds: list of random seeds
        antigen_id: actual antigen chain ID in the PDB file
        epitope: optional list of epitope residue indices (1-indexed)

    Returns:
        entry: JSON entry dictionary
    """
    entry = {
        'name': name,
        'modelSeeds': seeds,
        'sequences': [],
        'dialect': 'IgGM',
        'version': 1,
    }

    for i, (seq, seq_id) in enumerate(zip(sequences, ids)):
        protein = {
            'id': seq_id,
            'sequence': seq,
        }

        # The last chain is the antigen
        if i == len(sequences) - 1:
            protein['antigen_path'] = pdb_path
            protein['antigen_id'] = antigen_id if antigen_id is not None else seq_id
            if epitope is not None and len(epitope) > 0:
                protein['antigen_epitope'] = epitope

        entry['sequences'].append({'protein': protein})

    return entry


def format_name_with_model_version(name, model_version):
    """Append model version to a JSON entry name for output filenames."""
    if not model_version:
        return name
    version = str(model_version).strip()
    if not version:
        return name
    suffix = f'_version-{version}'
    if name.endswith(suffix):
        return name
    return f'{name}{suffix}'


def format_antigen_path_for_json(pdb_abs_path, path_mode, project_root_path):
    """Format the antigen_path value written to JSON."""
    if path_mode == 'absolute':
        return pdb_abs_path

    rel_path = os.path.relpath(pdb_abs_path, start=project_root_path)
    if rel_path == '..' or rel_path.startswith(f'..{os.sep}'):
        logging.warning(
            'PDB file outside project dir, falling back to absolute path: %s',
            pdb_abs_path,
        )
        return pdb_abs_path
    return rel_path


def main():
    parser = argparse.ArgumentParser(
        description='Generate batch JSON files for IgGM design.py prediction',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        '--dataset_dir', '-d', type=str, required=True,
        help='Dataset root directory (containing prot_ids.txt, pdb.files.native/, fasta.files.native/, etc.)',
    )
    parser.add_argument(
        '--task', '-t', type=str, default='seq2str',
        choices=['seq2str', 'design'],
        help='Task type: seq2str (structure prediction) or design (sequence design, requires --cdr_type)',
    )
    parser.add_argument(
        '--cdr_type', type=str, default='h_cdr3',
        choices=['h_cdr1', 'h_cdr2', 'h_cdr3', 'l_cdr1', 'l_cdr2', 'l_cdr3', 'all_cdr'],
        help='CDR region type (only for design task, default: h_cdr3)',
    )
    parser.add_argument(
        '--seeds', type=int, nargs='+', default=[42, 52, 62, 72, 82],
        help='Random seed list (default: 42 52 62 72 82)',
    )
    parser.add_argument(
        '--model_version', '--model-version', type=str, default='v1.5',
        help='Model version token appended to JSON entry names so output '
             'filenames include it (default: v1.5)',
    )
    parser.add_argument(
        '--output', '-o', type=str, default=None,
        help='Output JSON file path (default: batch_{task}[_{cdr_type}].json)',
    )
    parser.add_argument(
        '--prot_ids', type=str, default=None,
        help='Protein ID list file path (default: {dataset_dir}/prot_ids.txt)',
    )
    parser.add_argument(
        '--max_count', type=int, default=None,
        help='Max number of entries to generate (for quick testing, default: unlimited)',
    )
    parser.add_argument(
        '--calc_epitope', '-ce', action='store_true', default=False,
        help='Auto-calculate epitope from complex PDB (CA distance < 8A).\n'
             'Requires PDB file to contain full antibody-antigen complex structure',
    )
    parser.add_argument(
        '--epitope_dist', type=float, default=8.0,
        help='Epitope calculation distance threshold (Angstrom, default: 8.0)',
    )
    parser.add_argument(
        '--antigen_id', type=str, default=None,
        help='Actual antigen chain ID in PDB file (default: use last chain ID from FASTA).\n'
             'Needed when PDB contains only antigen and chain ID differs from FASTA ID',
    )
    parser.add_argument(
        '--antigen_path_mode', type=str, default='project_relative',
        choices=['project_relative', 'absolute'],
        help='How antigen_path is written in JSON (default: project_relative;\n'
             'absolute writes full path)',
    )

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )

    # Patch torch.load for epitope calculation
    _setup_torch()

    dataset_dir = args.dataset_dir
    if not os.path.isdir(dataset_dir):
        logging.error('Dataset directory not found: %s', dataset_dir)
        sys.exit(1)

    # Read protein ID list
    prot_ids_path = args.prot_ids or os.path.join(dataset_dir, 'prot_ids.txt')
    if not os.path.exists(prot_ids_path):
        logging.error('Protein ID list file not found: %s', prot_ids_path)
        sys.exit(1)

    with open(prot_ids_path, 'r') as f:
        prot_ids = [line.strip() for line in f if line.strip()]

    logging.info('Read %d protein IDs', len(prot_ids))

    # Determine FASTA directory
    if args.task == 'seq2str':
        fasta_dir = os.path.join(dataset_dir, 'fasta.files.native')
    else:
        fasta_dir = os.path.join(dataset_dir, 'fasta.files.design', args.cdr_type)

    pdb_dir = os.path.join(dataset_dir, 'pdb.files.native')

    if not os.path.isdir(fasta_dir):
        logging.error('FASTA directory not found: %s', fasta_dir)
        sys.exit(1)
    if not os.path.isdir(pdb_dir):
        logging.error('PDB directory not found: %s', pdb_dir)
        sys.exit(1)

    # Generate JSON entries
    project_root_path = str(Path(__file__).parent.parent.resolve())
    entries = []
    skipped = 0
    epitope_count = 0

    for prot_id in prot_ids:
        if args.max_count is not None and len(entries) >= args.max_count:
            break

        fasta_path = os.path.join(fasta_dir, f'{prot_id}.fasta')
        pdb_path = os.path.join(pdb_dir, f'{prot_id}.pdb')

        if not os.path.exists(fasta_path):
            logging.warning('FASTA file not found, skipping: %s', fasta_path)
            skipped += 1
            continue
        if not os.path.exists(pdb_path):
            logging.warning('PDB file not found, skipping: %s', pdb_path)
            skipped += 1
            continue

        # Parse FASTA
        try:
            sequences, ids = parse_fasta(fasta_path)
        except Exception as e:
            logging.warning('Failed to parse FASTA, skipping %s: %s', prot_id, e)
            skipped += 1
            continue

        if len(sequences) not in (2, 3):
            logging.warning('FASTA chain count not 2 or 3, skipping %s (current: %d chains)',
                            prot_id, len(sequences))
            skipped += 1
            continue

        # Resolve to absolute path for file reading and epitope calculation
        pdb_abs_path = os.path.abspath(pdb_path)
        json_antigen_path = format_antigen_path_for_json(
            pdb_abs_path,
            args.antigen_path_mode,
            project_root_path,
        )

        # Determine antigen chain ID in PDB
        antigen_id = args.antigen_id if args.antigen_id is not None else ids[-1]

        # Auto-calculate epitope
        epitope = None
        if args.calc_epitope:
            # Epitope calculation needs native FASTA (full sequences, no X) to load PDB
            native_fasta_path = os.path.join(
                dataset_dir, 'fasta.files.native', f'{prot_id}.fasta')
            if os.path.exists(native_fasta_path):
                native_sequences, native_ids = parse_fasta(native_fasta_path)
            else:
                # Fallback to current FASTA (in seq2str mode it's already native)
                native_sequences, native_ids = sequences, ids

            epitope = calc_epitope_from_complex(
                pdb_abs_path, native_ids, native_sequences,
                dist_thres=args.epitope_dist,
            )
            if epitope is not None and len(epitope) > 0:
                epitope_count += 1
                logging.debug('%s: calculated %d epitope residues', prot_id, len(epitope))
            else:
                logging.warning('%s: epitope calculation failed or no epitope residues', prot_id)

        entry = build_entry(
            name=format_name_with_model_version(prot_id, args.model_version),
            sequences=sequences,
            ids=ids,
            pdb_path=json_antigen_path,
            seeds=args.seeds,
            antigen_id=antigen_id,
            epitope=epitope,
        )

        # For design task, verify sequences contain X
        if args.task == 'design':
            has_x = any('X' in seq for seq in sequences[:-1])
            if not has_x:
                logging.warning('design task but no X markers in sequence, skipping: %s', prot_id)
                skipped += 1
                continue

        entries.append(entry)

    logging.info('Generated %d entries, skipped %d', len(entries), skipped)
    if args.calc_epitope:
        logging.info('Epitope calculation success: %d / %d', epitope_count, len(entries))

    # Determine output path
    if args.output is None:
        if args.task == 'design':
            output_path = f'batch_{args.task}_{args.cdr_type}.json'
        else:
            output_path = f'batch_{args.task}.json'
    else:
        output_path = args.output

    # Write JSON
    output_dir = os.path.dirname(os.path.realpath(output_path))
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(entries, f, indent=4, ensure_ascii=False)

    logging.info('JSON file saved to: %s', output_path)

    # Print summary
    print(f'\n{"=" * 60}')
    print(f'Task type: {args.task}')
    if args.task == 'design':
        print(f'CDR type: {args.cdr_type}')
    print(f'Total entries: {len(entries)}')
    print(f'Random seeds: {args.seeds}')
    print(f'antigen_path mode: {args.antigen_path_mode}')
    if args.calc_epitope:
        print(f'Epitope calculation: enabled (dist_threshold={args.epitope_dist}A, success={epitope_count})')
    else:
        print(f'Epitope calculation: not enabled (use --calc_epitope to enable)')
    print(f'Output file: {output_path}')
    print(f'{"=" * 60}')


if __name__ == '__main__':
    main()
