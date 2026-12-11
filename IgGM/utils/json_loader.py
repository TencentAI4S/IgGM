# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""JSON input loading and chain building utilities for IgGM."""

import json
import logging
import os


def load_json_entries(json_path):
    """Load IgGM JSON input. Accepts a single dict or a list of dicts."""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if isinstance(data, dict):
        entries = [data]
    elif isinstance(data, list):
        entries = data
    else:
        raise ValueError(f'JSON format error, expected dict or list, got: {type(data)}')

    logging.info('Loaded %d entries from JSON file', len(entries))
    return entries


def _load_pdb(pdb_path, chain_id, sequence, label):
    """Load a PDB chain, retrying without `chain_id` on failure."""
    from IgGM.protein.parser import PdbParser

    if not os.path.exists(pdb_path):
        raise FileNotFoundError(f'{label} PDB file not found: {pdb_path}')

    aa_seq, atom_cord, atom_cmsk, _, error_msg = PdbParser.load(
        pdb_path, chain_id=chain_id, aa_seq=sequence)
    if error_msg is not None:
        logging.warning(
            'Failed to parse %s PDB (chain_id=%s): %s, retrying without chain ID',
            label, chain_id, error_msg)
        aa_seq, atom_cord, atom_cmsk, _, error_msg = PdbParser.load(
            pdb_path, aa_seq=sequence)
    if error_msg is not None:
        raise RuntimeError(f'Cannot parse {label} PDB: {pdb_path} ({error_msg})')
    return aa_seq, atom_cord, atom_cmsk


def build_chains_from_json_entry(entry, max_antigen_size=2000):
    """Build a chains list from a single JSON entry.

    Antibody chains may carry coordinate context via `pdb_path`; the antigen
    chain is the trailing record and uses `antigen_path` instead.

    Returns:
        (chains, task) where task is auto-inferred ('design' or 'seq2str').
    """
    import torch
    from IgGM.protein import crop_sequence_with_epitope

    sequences_data = entry['sequences']
    is_last_antigen = 'antigen_path' in sequences_data[-1]['protein']
    last_idx = len(sequences_data) - 1
    chains = []

    for i, seq_entry in enumerate(sequences_data):
        protein = seq_entry['protein']
        chain_id = protein['id']
        sequence = protein['sequence']

        if i == last_idx and is_last_antigen:
            antigen_path = protein['antigen_path']
            antigen_id = protein.get('antigen_id', chain_id)
            aa_seq, atom_cord, atom_cmsk = _load_pdb(
                antigen_path, antigen_id, sequence, label='antigen')

            epitope = None
            antigen_epitope = protein.get('antigen_epitope') or []
            if antigen_epitope:
                epitope = torch.zeros(len(aa_seq))
                for idx in antigen_epitope:
                    if 1 <= idx <= len(aa_seq):
                        epitope[idx - 1] = 1
                logging.info('  Antigen epitope: %d residues (of %d total)',
                             int(epitope.sum().item()), len(aa_seq))

            if len(aa_seq) > max_antigen_size:
                logging.warning(
                    'Antigen length %d exceeds max %d, cropping around epitope',
                    len(aa_seq), max_antigen_size)
                if epitope is not None:
                    aa_seq, atom_cord, atom_cmsk, epitope, _ = (
                        crop_sequence_with_epitope(
                            aa_seq, atom_cord, atom_cmsk, epitope,
                            max_len=max_antigen_size))
                else:
                    start = (len(aa_seq) - max_antigen_size) // 2
                    end = start + max_antigen_size
                    aa_seq = aa_seq[start:end]
                    atom_cord = atom_cord[start:end]
                    atom_cmsk = atom_cmsk[start:end]
                logging.info('  Cropped antigen length: %d', len(aa_seq))

            antigen_chain = {'id': chain_id, 'sequence': aa_seq,
                             'cord': atom_cord, 'cmsk': atom_cmsk}
            if epitope is not None:
                antigen_chain['epitope'] = epitope
            chains.append(antigen_chain)
            continue

        # Antibody chain (H or L)
        if 'pdb_path' in protein:
            aa_seq, atom_cord, atom_cmsk = _load_pdb(
                protein['pdb_path'],
                protein.get('pdb_id', chain_id),
                sequence,
                label=f'chain {chain_id}',
            )
            chains.append({'id': chain_id, 'sequence': aa_seq,
                           'cord': atom_cord, 'cmsk': atom_cmsk})
        else:
            chains.append({'id': chain_id, 'sequence': sequence})

    return chains, infer_task_from_chains(chains)


def _resolve_epitope(args, pdb_path, ids, sequences, aa_seq):
    """Resolve epitope from CLI arguments or auto-compute via PPI contacts."""
    import torch
    from IgGM.protein import cal_ppi

    if args.epitope is None:
        try:
            return cal_ppi(pdb_path, ids, sequences)
        except Exception:
            return None

    epitope = torch.zeros(len(aa_seq))
    for i in args.epitope:
        epitope[i - 1] = 1
    return epitope


def _build_affinity_maturation_batches(args, chains, replace_sequences, replace_ids):
    """Create per-position mutant batches for affinity maturation."""
    from copy import deepcopy

    if len(chains) == 3:
        mask_pos = [i for i, char in enumerate(
            chains[0]['sequence'] + chains[1]['sequence']) if char == 'X']
        if 'X' in replace_sequences[0]:
            replace_seq = chains[0]['sequence'] + replace_sequences[1]
        elif 'X' in replace_sequences[1]:
            replace_seq = replace_sequences[0] + chains[1]['sequence']
        else:
            replace_seq = replace_sequences[0] + replace_sequences[1]
    else:
        mask_pos = [i for i, char in enumerate(chains[0]['sequence']) if char == 'X']
        replace_seq = replace_sequences[0]

    h_seq_len = len(chains[0]['sequence'])
    batches = []
    for i in range(args.num_samples):
        for j in range(len(chains) - 1):
            for pos in mask_pos:
                # Skip positions belonging to the other chain.
                if j == 0 and pos >= h_seq_len:
                    continue
                if j == 1 and pos < h_seq_len:
                    continue

                new_seq = list(replace_seq)
                new_seq[pos] = 'X'
                new_seq = ''.join(new_seq)
                if len(chains) == 3:
                    chains[0]['sequence'] = new_seq[:h_seq_len]
                    chains[1]['sequence'] = new_seq[h_seq_len:]
                else:
                    chains[0]['sequence'] = new_seq
                batches.append({
                    'name': replace_ids[j],
                    'chains': deepcopy(chains),
                    'output': f'{args.output}/{replace_ids[j]}_{pos}_'
                              f'{i * args.num_samples + j}',
                    'replace_chain': replace_seq,
                })
    return batches


def build_chains_from_fasta(args):
    """Build inference batches from FASTA + antigen PDB (legacy interface).

    Args:
        args: parsed CLI arguments. Required attributes:
            fasta, antigen, cal_epitope, epitope, max_antigen_size,
            run_task, fasta_origin, num_samples, output.

    Returns:
        list of batch dicts, or None when `--cal_epitope` is set
        (which only prints the computed epitope and exits).
    """
    import torch
    from copy import deepcopy
    from IgGM.protein import cal_ppi, crop_sequence_with_epitope
    from IgGM.protein.parser import PdbParser, parse_fasta

    pdb_path = args.antigen
    fasta_path = args.fasta

    sequences, ids, _ = parse_fasta(fasta_path)
    assert len(sequences) in (1, 2, 3), 'must be 1, 2 or 3 chains in fasta file'

    chains = [{'sequence': seq, 'id': seq_id}
              for seq, seq_id in zip(sequences, ids) if seq_id != ids[-1]]
    name = os.path.splitext(os.path.basename(fasta_path))[0]

    if args.cal_epitope:
        epitope = cal_ppi(pdb_path, ids, sequences)
        epitope = torch.nonzero(epitope).flatten().tolist()
        logging.info('epitope: %s', ' '.join(str(i + 1) for i in epitope))
        return None

    aa_seq, atom_cord, atom_cmsk, _, _ = PdbParser.load(pdb_path, chain_id=ids[-1])
    epitope = _resolve_epitope(args, pdb_path, ids, sequences, aa_seq)

    if len(aa_seq) > args.max_antigen_size:
        aa_seq, atom_cord, atom_cmsk, epitope, _ = crop_sequence_with_epitope(
            aa_seq, atom_cord, atom_cmsk, epitope, max_len=args.max_antigen_size)

    chains.append({
        'sequence': aa_seq,
        'cord': atom_cord,
        'cmsk': atom_cmsk,
        'epitope': epitope,
        'id': ids[-1],
    })

    if args.run_task == 'affinity_maturation':
        replace_sequences, replace_ids, _ = parse_fasta(args.fasta_origin)
        return _build_affinity_maturation_batches(
            args, chains, replace_sequences, replace_ids)

    output_dir = os.path.join(args.output, name)
    os.makedirs(output_dir, exist_ok=True)
    return [
        {
            'name': name,
            'chains': deepcopy(chains),
            'output': f'{output_dir}/{name}_{i}',
            'seeds': [42],
        }
        for i in range(args.num_samples)
    ]


def infer_task_from_chains(chains, task_override=None):
    """Infer 'design' or 'seq2str' from antibody chains, unless overridden."""
    if task_override is not None:
        return task_override
    has_x = any('X' in c['sequence'] for c in chains[:-1])
    return 'design' if has_x else 'seq2str'
