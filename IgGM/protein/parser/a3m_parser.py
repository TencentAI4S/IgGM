# Copyright (c) 2026, IgGM. All rights reserved.
from typing import Sequence, Tuple

from .fasta_parser import parse_fasta_string

DeletionMatrix = Sequence[Sequence[int]]


def parse_a3m(a3m_string: str) -> Tuple[Sequence[str], DeletionMatrix]:
    """Parse sequences and deletion matrix from a3m format alignment.

    Args:
        a3m_string: The string contents of an a3m file. The first sequence
            should be the query sequence.

    Returns:
        A tuple of:
            * Aligned sequences (lowercase residues removed).
            * Deletion matrix where element [i][j] is the number of residues
              deleted from aligned sequence i at position j.
    """
    sequences, *_ = parse_fasta_string(a3m_string)
    deletion_matrix = []
    for msa_sequence in sequences:
        deletion_vec = []
        deletion_count = 0
        for j in msa_sequence:
            if j.islower():
                deletion_count += 1
            else:
                deletion_vec.append(deletion_count)
                deletion_count = 0
        deletion_matrix.append(deletion_vec)

    deletion_table = str.maketrans('', '', string.ascii_lowercase)
    aligned_sequences = [s.translate(deletion_table) for s in sequences]
    return aligned_sequences, deletion_matrix
