# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""IgGM antibody design & structure prediction script.

Supports subcommand-based CLI:
  python design.py design -f antibody.fasta -ag antigen.pdb --epitope 1 2 3 55
  python design.py denovo -j batch.json -o outputs/
  python design.py seq2str -f antibody.fasta -ag antigen.pdb
  python design.py inverse_design -f antibody.fasta -ag antigen.pdb --epitope 1 2 3
  python design.py affinity_maturation -f ab.fasta -fo origin.fasta -ag ag.pdb --epitope 1 2 3

Also supports legacy mode (backward compatible):
  python design.py --run_task design -f antibody.fasta -ag antigen.pdb --epitope 1 2 3 55

After `pip install -e .`, use the `iggm` command directly:
  iggm design -f antibody.fasta -ag antigen.pdb --epitope 1 2 3 55
"""

from IgGM.runner.cli import main

if __name__ == '__main__':
    main()