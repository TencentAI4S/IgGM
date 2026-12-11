#!/usr/bin/env python3
"""CLI wrapper for IgGM v1.5 humanization.

Two modes:
  1. Direct chimera mode:  --fasta chimeric.fasta
  2. BioPhi pipeline mode: --origin_fasta origin.fasta --biophi_fasta biophi.fasta

Example (direct):
  PYTHONPATH=. python scripts/run_humanization_v15.py \\
    --fasta examples/humanization/fasta.files.design.heavy_fr1/1vfb_B_A_C.fasta \\
    --antigen examples/humanization/pdb.files.native/1vfb_B_A_C.pdb \\
    --ckpt_path checkpoints/IgGM-v1.5.ckpt \\
    --plm_path checkpoints/esm2_t36_3B_UR50D.pt \\
    --igso3_buffer_path checkpoints/igso3_buffer.pth \\
    --output outputs/humanized \\
    --num_samples 4 --steps 50 --noise_strength 0.3

Example (BioPhi):
  PYTHONPATH=. python scripts/run_humanization_v15.py \\
    --origin_fasta examples/humanization/fasta.files/1vfb_B_A_C.fasta \\
    --biophi_fasta examples/humanization/fasta.files.biophi/1vfb_B_A_C.fasta \\
    --save_chimeric_fasta outputs/chimeric.fasta \\
    --antigen examples/humanization/pdb.files.native/1vfb_B_A_C.pdb \\
    --ckpt_path checkpoints/IgGM-v1.5.ckpt \\
    --plm_path checkpoints/esm2_t36_3B_UR50D.pt \\
    --igso3_buffer_path checkpoints/igso3_buffer.pth \\
    --output outputs/humanized \\
    --num_samples 4 --steps 50 --noise_strength 0.3
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import torch

from IgGM.deploy.humanization_designer import HumanizationDesigner
from IgGM.protein import crop_sequence_with_epitope
from IgGM.protein.parser import PdbParser
from IgGM.utils import setup_logger


def require_abnumber():
    try:
        from abnumber import Chain  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            'BioPhi pipeline mode requires abnumber (for IMGT FR/CDR partitioning). '
            'Please install abnumber, or use --fasta for direct chimera mode.'
        ) from exc
    return Chain


def parse_fasta_mult(path):
    """Parse multi-chain FASTA file. Returns (sequences, ids)."""
    seqs, ids = [], []
    cur_id, cur = None, []
    with open(path, 'r', encoding='utf-8') as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith('>'):
                if cur_id is not None:
                    seqs.append(''.join(cur))
                cur_id = line[1:].split()[0]
                ids.append(cur_id)
                cur = []
            else:
                cur.append(line)
        if cur_id is not None:
            seqs.append(''.join(cur))
    if len(seqs) < 2 or len(seqs) != len(ids):
        raise ValueError(f'Invalid FASTA: {path}')
    return seqs, ids


def build_chimeric_from_biophi(origin_seq, biophi_seq):
    """Build chimera using BioPhi FR + origin CDR (IMGT partition).

    Uses origin's CDR boundaries as positional indices, then extracts
    FR residues from biophi and CDR residues from origin at those positions.
    """
    Chain = require_abnumber()
    origin = Chain(origin_seq, scheme='imgt')

    # Get CDR boundaries as 0-indexed character positions from origin
    fr1_end = len(origin.fr1_seq)
    cdr1_end = fr1_end + len(origin.cdr1_seq)
    fr2_end = cdr1_end + len(origin.fr2_seq)
    cdr2_end = fr2_end + len(origin.cdr2_seq)
    fr3_end = cdr2_end + len(origin.fr3_seq)
    cdr3_end = fr3_end + len(origin.cdr3_seq)

    # Build chimera by position: FR from biophi, CDR from origin
    result = []
    for i in range(len(origin_seq)):
        if i < fr1_end:
            # FR1: from biophi (pad with origin if biophi shorter)
            result.append(biophi_seq[i] if i < len(biophi_seq) else origin_seq[i])
        elif i < cdr1_end:
            # CDR1: from origin
            result.append(origin_seq[i])
        elif i < fr2_end:
            # FR2: from biophi
            result.append(biophi_seq[i] if i < len(biophi_seq) else origin_seq[i])
        elif i < cdr2_end:
            # CDR2: from origin
            result.append(origin_seq[i])
        elif i < fr3_end:
            # FR3: from biophi
            result.append(biophi_seq[i] if i < len(biophi_seq) else origin_seq[i])
        elif i < cdr3_end:
            # CDR3: from origin
            result.append(origin_seq[i])
        else:
            # FR4: from biophi
            result.append(biophi_seq[i] if i < len(biophi_seq) else origin_seq[i])

    chimera = ''.join(result)

    if len(chimera) != len(origin_seq):
        raise ValueError(
            f'Chimera length mismatch: chimera={len(chimera)} origin={len(origin_seq)}'
        )
    return chimera


def build_smart_pmsk(origin_seq, design_seq):
    """Build smart mask: FR positions differing from origin = 1, rest = 0.

    Uses origin's IMGT CDR boundaries as positional indices to determine
    which positions are FR vs CDR. This avoids boundary shifts when abnumber
    parses the design (chimera) sequence differently.
    """
    Chain = require_abnumber()
    origin = Chain(origin_seq, scheme='imgt')

    if origin_seq is None:
        # Fallback: parse design sequence directly
        chain = Chain(design_seq, scheme='imgt')
        is_fr = (
            [True for _ in chain.fr1_seq]
            + [False for _ in chain.cdr1_seq]
            + [True for _ in chain.fr2_seq]
            + [False for _ in chain.cdr2_seq]
            + [True for _ in chain.fr3_seq]
            + [False for _ in chain.cdr3_seq]
            + [True for _ in chain.fr4_seq]
        )
        if len(is_fr) != len(design_seq):
            raise ValueError('FR/CDR partition length mismatch')
        mask = [1 if fr else 0 for fr in is_fr]
        return torch.tensor(mask, dtype=torch.int8)

    # Use origin's CDR boundaries as positions
    fr1_end = len(origin.fr1_seq)
    cdr1_end = fr1_end + len(origin.cdr1_seq)
    fr2_end = cdr1_end + len(origin.fr2_seq)
    cdr2_end = fr2_end + len(origin.cdr2_seq)
    fr3_end = cdr2_end + len(origin.fr3_seq)
    cdr3_end = fr3_end + len(origin.cdr3_seq)

    is_fr = []
    for i in range(len(design_seq)):
        if i < fr1_end:
            is_fr.append(True)
        elif i < cdr1_end:
            is_fr.append(False)
        elif i < fr2_end:
            is_fr.append(True)
        elif i < cdr2_end:
            is_fr.append(False)
        elif i < fr3_end:
            is_fr.append(True)
        elif i < cdr3_end:
            is_fr.append(False)
        else:
            # FR4: from cdr3_end to end
            is_fr.append(True)

    if len(is_fr) != len(design_seq):
        raise ValueError('FR/CDR partition length mismatch')

    if len(origin_seq) == len(design_seq):
        mask = [
            1 if (is_fr[i] and origin_seq[i] != design_seq[i]) else 0
            for i in range(len(design_seq))
        ]
    else:
        mask = [1 if fr else 0 for fr in is_fr]

    return torch.tensor(mask, dtype=torch.int8)


def write_fasta(path, ids, seqs):
    """Write multi-chain FASTA file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) if os.path.dirname(path) else '.', exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for cid, seq in zip(ids, seqs):
            f.write(f'>{cid}\n{seq}\n')


def main():
    p = argparse.ArgumentParser(
        description='IgGM v1.5 Antibody Humanization',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Direct mode
  %(prog)s --fasta chimera.fasta --antigen ag.pdb --ckpt_path model.ckpt

  # BioPhi mode
  %(prog)s --origin_fasta origin.fasta --biophi_fasta biophi.fasta --antigen ag.pdb --ckpt_path model.ckpt
        """,
    )
    p.add_argument('--fasta', default=None, help='Chimeric FASTA: H/L/A (direct mode)')
    p.add_argument('--origin_fasta', default=None, help='Origin antibody FASTA (BioPhi mode)')
    p.add_argument('--biophi_fasta', default=None, help='BioPhi humanization result FASTA (BioPhi mode)')
    p.add_argument('--save_chimeric_fasta', default=None, help='Save auto-built chimeric FASTA path')
    p.add_argument('--antigen', required=True, help='Antigen PDB path')
    p.add_argument('--ckpt_path', required=True, help='IgGM v1.5 checkpoint path')
    p.add_argument('--plm_path', default=None, help='ESM-3B PLM checkpoint path')
    p.add_argument('--igso3_buffer_path', default=None, help='IGSO3 buffer path')
    p.add_argument('--output', default='outputs/humanized', help='Output base path')
    p.add_argument('--num_samples', type=int, default=4, help='Number of candidates')
    p.add_argument('--steps', type=int, default=50, help='Denoising steps')
    p.add_argument('--noise_strength', type=float, default=0.3, help='SDEdit noise strength [0.0, 1.0]')
    p.add_argument('--max_antigen_len', type=int, default=384, help='Max antigen length')
    p.add_argument('--epitope', default=None, type=str,
                   help='Comma-separated 1-based antigen epitope residue indices '
                        '(e.g. "45,46,47,80"). When provided, long antigens are '
                        'cropped around the epitope instead of the center.')
    p.add_argument('--no_pdb', action='store_true', help='Skip PDB output')
    p.add_argument('--chunk_size', type=int, default=None, help='Evoformer chunk size')
    p.add_argument('--precision', default='fp32', choices=['fp32', 'fp16', 'bf16'],
                   help='Model precision')
    p.add_argument('--backbone_only', action='store_true', help='Output backbone atoms only')
    p.add_argument('--disable_conf_head', action='store_true', help='Disable ConfidenceHead')
    args = p.parse_args()

    # Validate mode
    use_direct = args.fasta is not None
    use_biophi = args.origin_fasta is not None and args.biophi_fasta is not None
    if use_direct == use_biophi:
        p.error(
            'Must choose exactly one mode:\n'
            '  1) Direct: --fasta\n'
            '  2) BioPhi: --origin_fasta + --biophi_fasta'
        )

    # Parse FASTA
    origin_seqs = None
    if use_direct:
        seqs, ids = parse_fasta_mult(args.fasta)
    else:
        origin_seqs, origin_ids = parse_fasta_mult(args.origin_fasta)
        biophi_seqs, biophi_ids = parse_fasta_mult(args.biophi_fasta)

        if origin_ids != biophi_ids:
            raise ValueError(
                f'Chain ID mismatch: origin={origin_ids} biophi={biophi_ids}'
            )

        # Build ligand chimera: BioPhi FR + origin CDR
        ligand_origin = origin_seqs[:-1]
        ligand_biophi = biophi_seqs[:-1]
        ligand_chimera = [
            build_chimeric_from_biophi(o, b)
            for o, b in zip(ligand_origin, ligand_biophi)
        ]

        seqs = ligand_chimera + [origin_seqs[-1]]
        ids = origin_ids

        if args.save_chimeric_fasta:
            write_fasta(args.save_chimeric_fasta, ids, seqs)
            logging.info('Chimeric FASTA saved: %s', args.save_chimeric_fasta)

    if len(seqs) not in (2, 3):
        raise ValueError(f'FASTA must contain 2 or 3 chains, got {len(seqs)}')

    # Build ligand chains
    chains = []
    for seq, cid in zip(seqs[:-1], ids[:-1]):
        chains.append({'id': cid, 'sequence': seq})

    # Load antigen PDB
    antigen_seq = seqs[-1]
    antigen_id = ids[-1]
    aa_seq, atom_cord, atom_cmsk, _, err = PdbParser.load(
        args.antigen, chain_id=antigen_id, aa_seq=antigen_seq,
    )
    if err is not None:
        aa_seq, atom_cord, atom_cmsk, _, err = PdbParser.load(
            args.antigen, aa_seq=antigen_seq,
        )
    if err is not None:
        raise RuntimeError(f'Failed to parse antigen PDB: {err}')

    # Truncate long antigens
    epitope = None
    if args.epitope:
        try:
            indices = [int(x.strip()) for x in args.epitope.split(',') if x.strip()]
        except ValueError:
            raise ValueError(f'--epitope must be comma-separated integers, got: {args.epitope}')
        epitope = torch.zeros(len(aa_seq))
        valid = 0
        for idx in indices:
            if 1 <= idx <= len(aa_seq):
                epitope[idx - 1] = 1
                valid += 1
        if valid == 0:
            logging.warning('All --epitope indices out of range [1, %d]; '
                            'falling back to centered crop', len(aa_seq))
            epitope = None
        elif valid < len(indices):
            logging.warning('Using %d/%d --epitope indices (%d out of range)',
                            valid, len(indices), len(indices) - valid)

    if len(aa_seq) > args.max_antigen_len:
        if epitope is None:
            logging.warning('Antigen length %d exceeds max %d, cropping center',
                            len(aa_seq), args.max_antigen_len)
        else:
            logging.warning('Antigen length %d exceeds max %d, cropping around epitope',
                            len(aa_seq), args.max_antigen_len)
        aa_seq, atom_cord, atom_cmsk, epitope, _ = crop_sequence_with_epitope(
            aa_seq, atom_cord, atom_cmsk, epitope, max_len=args.max_antigen_len)

    chains.append({
        'id': antigen_id,
        'sequence': aa_seq,
        'cord': atom_cord,
        'cmsk': atom_cmsk,
    })

    # Build pmsk_vec (ligand only)
    h_len = len(chains[0]['sequence'])
    l_len = len(chains[1]['sequence']) if len(chains) == 3 else 0

    ori_h = origin_seqs[0] if (origin_seqs is not None and len(origin_seqs) > 0) else None
    ori_l = origin_seqs[1] if (origin_seqs is not None and len(origin_seqs) > 1 and len(chains) == 3) else None

    h_mask = build_smart_pmsk(ori_h, chains[0]['sequence'])
    if len(chains) == 3:
        l_mask = build_smart_pmsk(ori_l, chains[1]['sequence'])
        pmsk_vec = torch.cat([h_mask, l_mask], dim=0)
    else:
        pmsk_vec = h_mask

    if len(pmsk_vec) != (h_len + l_len):
        raise ValueError(f'pmsk_vec length {len(pmsk_vec)} != ligand length {h_len + l_len}')

    # Build fr_diff_mask
    fr_diff_mask = torch.zeros_like(pmsk_vec)
    if use_biophi:
        # Compare chimera vs biophi at FR positions
        h_chimera = seqs[0]
        h_biophi = biophi_seqs[0] if use_biophi else None
        if h_biophi is not None:
            h_diff = torch.tensor(
                [1 if (h_mask[i] == 1 and h_chimera[i] != h_biophi[i]) else 0
                 for i in range(h_len)], dtype=torch.int8,
            )
            fr_diff_mask[:h_len] = h_diff
        if len(chains) == 3 and use_biophi:
            l_chimera = seqs[1]
            l_biophi = biophi_seqs[1]
            l_diff = torch.tensor(
                [1 if (l_mask[i] == 1 and l_chimera[i] != l_biophi[i]) else 0
                 for i in range(l_len)], dtype=torch.int8,
            )
            fr_diff_mask[h_len:] = l_diff
    else:
        fr_diff_mask = pmsk_vec.clone()

    # Setup device and precision
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dtype = {'fp32': None, 'fp16': torch.float16, 'bf16': torch.bfloat16}.get(args.precision)

    # Build config namespace
    from types import SimpleNamespace
    config = SimpleNamespace(
        c_s=2560 if args.plm_path else 1280,
        c_p=2560 if args.plm_path else 640,
        steps=args.steps,
        version='v1.5',
        pred_schn=True,
        use_conf_head=not args.disable_conf_head,
    )

    # Instantiate HumanizationDesigner
    logging.info('Loading IgGM v1.5 humanization model...')
    designer = HumanizationDesigner(
        config=config,
        ppi_path=None,
        design_path=args.ckpt_path,
        buffer_path=args.igso3_buffer_path,
        plm_type='esm' if args.plm_path else 'ppi',
        plm_path=args.plm_path,
    )
    designer.to(device)
    if dtype is not None:
        designer = designer.to(dtype=dtype)
    designer.eval()

    # Prepare output
    os.makedirs(args.output, exist_ok=True)
    out_pdb = str(Path(args.output) / 'humanized.pdb')

    # Run humanization
    logging.info('Starting humanization: %d samples, %d steps, noise=%.2f',
                args.num_samples, args.steps, args.noise_strength)

    designer.infer_humanization_pdb(
        chains=chains,
        filename=out_pdb,
        pmsk_vec=pmsk_vec,
        fr_diff_mask=fr_diff_mask,
        noise_strength=args.noise_strength,
        n_samples=args.num_samples,
        n_steps=args.steps,
        no_pdb=args.no_pdb,
        backbone_only=args.backbone_only,
        chunk_size=args.chunk_size,
    )

    logging.info('Done. Output directory: %s', args.output)


if __name__ == '__main__':
    setup_logger()
    main()
