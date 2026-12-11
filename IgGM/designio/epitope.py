#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convert PDB residue annotation IDs (epitope) to 1-based continuous indices,
and print the corresponding single-letter amino acid codes.

The mapping strategy replicates IgGM's PdbParser logic:
  1. Parse SEQRES records to obtain the reference sequence (fallback: build from ATOM records).
  2. Walk ATOM records to collect discontinuous segments (same as __get_segs).
  3. Align each segment to the reference sequence to compute per-segment offsets
     (same as __align_segs_to_seq).
  4. Continuous index (0-based) = idx_resd + n_resds_ins + offset.

Usage:
    python pdb_epitope_converter.py --pdb antigen.pdb --chain A --epitope 10 11 12 55 56
"""

import argparse
import warnings
from collections import OrderedDict

from Bio import BiopythonWarning
from Bio.PDB import PDBParser

# ---------------------------------------------------------------------------
# Residue name mappings (standard 20 amino acids)
# ---------------------------------------------------------------------------
RESD_MAP_1TO3 = OrderedDict([
    ('A', 'ALA'), ('R', 'ARG'), ('N', 'ASN'), ('D', 'ASP'), ('C', 'CYS'),
    ('Q', 'GLN'), ('E', 'GLU'), ('G', 'GLY'), ('H', 'HIS'), ('I', 'ILE'),
    ('L', 'LEU'), ('K', 'LYS'), ('M', 'MET'), ('F', 'PHE'), ('P', 'PRO'),
    ('S', 'SER'), ('T', 'THR'), ('W', 'TRP'), ('Y', 'TYR'), ('V', 'VAL'),
])
RESD_MAP_3TO1 = {v: k for k, v in RESD_MAP_1TO3.items()}
RESD_NAMES_3C = set(RESD_MAP_3TO1.keys())


# ---------------------------------------------------------------------------
# Step 1 – Reference sequence from SEQRES records
# ---------------------------------------------------------------------------
def get_aa_seq_from_seqres(pdb_path: str, chain_id: str):
    """Parse SEQRES records and return the reference amino-acid sequence.

    Returns None if no SEQRES records are found for the given chain.
    Raises ValueError if an unknown residue name is encountered.
    """
    resd_names = []
    with open(pdb_path, 'r', encoding='UTF-8') as fh:
        for line in fh:
            line = line.rstrip('\n')
            if not line.startswith('SEQRES'):
                continue
            if chain_id is not None and line[11] != chain_id:
                continue
            resd_names.extend(line[19:].split())

    if not resd_names:
        return None

    for name in resd_names:
        if name not in RESD_NAMES_3C:
            raise ValueError(f'Unknown residue name in SEQRES: {name!r}')

    return ''.join(RESD_MAP_3TO1[n] for n in resd_names)


# ---------------------------------------------------------------------------
# Step 2 – Collect discontinuous segments from ATOM records (__get_segs)
# ---------------------------------------------------------------------------
def get_segments(chain):
    """Walk ATOM records and collect discontinuous segments.

    Each segment is a dict with keys:
        ib  – inclusive start of (idx_resd + n_resds_ins)
        ie  – exclusive end
        seq – amino-acid sub-sequence for this segment

    Replicates PdbParser.__get_segs exactly.
    """
    seg_infos = []
    idx_resd_prev = -9999
    ins_code_prev = ' '
    n_resds_ins = 0

    for residue in chain:
        resd_name = residue.get_resname()
        het_flag, idx_resd, ins_code = residue.get_id()

        if het_flag.strip() != '':
            continue  # skip HETATM residues
        if resd_name not in RESD_NAMES_3C:
            continue  # skip unknown residues (e.g. modified AAs)

        # count insertion-code residues (same index, different ins_code)
        if (idx_resd == idx_resd_prev) and (ins_code != ins_code_prev):
            n_resds_ins += 1
        idx_resd_prev = idx_resd
        ins_code_prev = ins_code

        effective_idx = idx_resd + n_resds_ins  # adjusted index

        # extend the last segment if consecutive, otherwise start a new one
        if seg_infos and seg_infos[-1]['ie'] == effective_idx:
            seg_infos[-1]['ie'] += 1
            seg_infos[-1]['seq'] += RESD_MAP_3TO1[resd_name]
        else:
            seg_infos.append({
                'ib': effective_idx,
                'ie': effective_idx + 1,
                'seq': RESD_MAP_3TO1[resd_name],
            })

    return seg_infos


# ---------------------------------------------------------------------------
# Step 3 – Build reference sequence from segments (fallback, __build_seq_from_segs)
# ---------------------------------------------------------------------------
def build_seq_from_segs(seg_infos: list) -> str:
    """Build a full amino-acid sequence from discontinuous segments.

    Gaps between segments are filled with 'X'.
    Replicates PdbParser.__build_seq_from_segs.
    """
    seg_infos = sorted(seg_infos, key=lambda x: x['ib'])
    parts = []
    for i, seg in enumerate(seg_infos):
        if i != 0:
            gap = seg['ib'] - seg_infos[i - 1]['ie']
            parts.append('X' * gap)
        parts.append(seg['seq'])
    return ''.join(parts)


# ---------------------------------------------------------------------------
# Step 4 – Align segments to reference sequence (__align_segs_to_seq)
# ---------------------------------------------------------------------------
def _find_all_matches(seq_base: str, seq_query: str):
    """Find all (possibly overlapping) starting positions of seq_query in seq_base."""
    idx = 0
    positions = []
    while seq_query in seq_base[idx:]:
        pos = idx + seq_base[idx:].index(seq_query)
        positions.append(pos)
        idx = pos + 1
    return positions


def _align_impl(seg_infos: list, aa_seq: str, idx_seg: int, occupied: list) -> bool:
    """Recursive alignment of segments to the reference sequence.

    Replicates PdbParser.__align_segs_to_seq_impl.
    Sets seg['offset'] for each successfully aligned segment.
    """
    if idx_seg == len(seg_infos):
        return True

    seg = seg_infos[idx_seg]
    seg_len = len(seg['seq'])

    for start in _find_all_matches(aa_seq, seg['seq']):
        end = start + seg_len
        # do not allow backward alignment: no occupied position before 'end'
        if any(occupied[start:]):
            continue
        offset = start - seg['ib']
        # mark positions as occupied
        for p in range(start, end):
            occupied[p] = True
        if _align_impl(seg_infos, aa_seq, idx_seg + 1, occupied):
            seg['offset'] = offset
            return True
        # backtrack
        for p in range(start, end):
            occupied[p] = False

    return False


def align_segs_to_seq(seg_infos: list, aa_seq: str):
    """Align all segments to the reference sequence and set each seg['offset'].

    Replicates PdbParser.__align_segs_to_seq.
    Raises ValueError if alignment fails.
    """
    occupied = [False] * len(aa_seq)
    if not _align_impl(seg_infos, aa_seq, 0, occupied):
        raise ValueError(
            'Failed to align ATOM segments to the reference sequence. '
            'Check the PDB file or chain ID.'
        )


# ---------------------------------------------------------------------------
# Main mapping function
# ---------------------------------------------------------------------------
def build_pdb_id_to_continuous_idx(pdb_path: str, chain_id: str):
    """Build a mapping from PDB residue annotation ID to 0-based continuous index.

    Returns:
        mapping : dict  {pdb_res_id (int) -> continuous_idx_0based (int)}
        aa_seq  : str   reference amino-acid sequence
    """
    warnings.simplefilter('ignore', BiopythonWarning)

    # --- parse structure with BioPython ---
    parser = PDBParser()
    with open(pdb_path, 'r', encoding='UTF-8') as fh:
        structure = parser.get_structure('prot', fh)

    # find the target chain
    chain = None
    for model in structure:
        for c in model:
            if c.get_id() == chain_id:
                chain = c
                break
        if chain is not None:
            break
    if chain is None:
        raise ValueError(f'Chain {chain_id!r} not found in {pdb_path!r}')

    # --- obtain reference sequence (SEQRES first, then build from ATOM) ---
    aa_seq = get_aa_seq_from_seqres(pdb_path, chain_id)

    # --- collect discontinuous segments from ATOM records ---
    seg_infos = get_segments(chain)
    if not seg_infos:
        raise ValueError('No valid ATOM residues found for the specified chain.')

    if aa_seq is None:
        aa_seq = build_seq_from_segs(seg_infos)

    # --- align segments to reference sequence ---
    align_segs_to_seq(seg_infos, aa_seq)

    # --- build PDB res-id → 0-based continuous index mapping ---
    # Walk ATOM records again to replicate the exact index computation in __get_atoms.
    mapping = {}  # {pdb_res_id: continuous_idx_0based}
    idx_resd_prev = -9999
    ins_code_prev = ' '
    n_resds_ins = 0

    for residue in chain:
        het_flag, idx_resd, ins_code = residue.get_id()
        if het_flag.strip() != '':
            continue
        if residue.get_resname() not in RESD_NAMES_3C:
            continue

        if (idx_resd == idx_resd_prev) and (ins_code != ins_code_prev):
            n_resds_ins += 1
        idx_resd_prev = idx_resd
        ins_code_prev = ins_code

        effective_idx = idx_resd + n_resds_ins

        # find the segment that covers this effective index
        matched = [s for s in seg_infos if s['ib'] <= effective_idx < s['ie']]
        if len(matched) != 1:
            continue  # should not happen after successful alignment
        offset = matched[0]['offset']

        continuous_idx = effective_idx + offset  # 0-based

        # for residues sharing the same PDB ID (insertion codes), keep the first occurrence
        if idx_resd not in mapping:
            mapping[idx_resd] = continuous_idx

    return mapping, aa_seq


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def convert_epitope(pdb_path: str, chain_id: str, epitope_pdb_ids: list) -> None:
    """Convert PDB residue annotation IDs to 1-based continuous indices and print results."""
    mapping, aa_seq = build_pdb_id_to_continuous_idx(pdb_path, chain_id)

    print(f'Reference sequence length: {len(aa_seq)}')
    print(f'{"PDB Res ID":>12}  {"1-based Index":>14}  {"AA (1-letter)":>14}')
    print('-' * 46)

    continuous_ids_1based = []
    for pdb_id in epitope_pdb_ids:
        if pdb_id not in mapping:
            print(f'{pdb_id:>12}  {"NOT FOUND":>14}')
            continue
        idx_0based = mapping[pdb_id]
        idx_1based = idx_0based + 1
        aa = aa_seq[idx_0based]
        continuous_ids_1based.append(idx_1based)
        print(f'{pdb_id:>12}  {idx_1based:>14}  {aa:>14}')

    print()
    print('1-based continuous indices (ready for --epitope):')
    print(' '.join(str(i) for i in continuous_ids_1based))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description='Convert PDB residue annotation IDs to 1-based continuous indices '
                    'compatible with design.py --epitope.'
    )
    parser.add_argument('--pdb', '-p', type=str, required=True,
                        help='Path to the antigen PDB file')
    parser.add_argument('--chain', '-c', type=str, default='A',
                        help='Chain ID (default: A)')
    parser.add_argument('--epitope', '-e', nargs='+', type=int, required=True,
                        help='PDB residue annotation IDs, e.g.: 10 11 12 55 56')
    args = parser.parse_args()

    convert_epitope(args.pdb, args.chain, args.epitope)


if __name__ == '__main__':
    main()
