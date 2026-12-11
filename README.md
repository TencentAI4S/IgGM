<div align="center">

# A Generative Foundation Model for Antibody Design

[![Homepage](http://img.shields.io/badge/Homepage-IgGM-ff88dd.svg)](https://iggm.rubo.wang)
[![Journal Paper](http://img.shields.io/badge/Journal_paper-biorxiv-FFA876.svg)](https://www.biorxiv.org/content/10.1101/2025.09.12.675771)
[![Conference Paper](http://img.shields.io/badge/Conference_paper-ICLR2025-6B77FE.svg)](https://openreview.net/forum?id=zmmfsJpYcq)
[![Code License](https://img.shields.io/badge/Code%20License-MIT-green.svg)](https://github.com/TencentAI4S/IgGM/blob/master/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/IgGM.svg)](https://pypi.org/project/IgGM/)


![header](docs/IgGM_dynamic.gif)

</div>


--------------------------------------------------------------------------------
English | [简体中文](./README-zh.md)

## News

* **2026-12-11**: IgGM v1.5 is available on [PyPI](https://pypi.org/project/IgGM/): `pip install IgGM`.
* **2025-08-22**: IgGM won the top-three prize in the [AIntibody: an experimentally validated in silico antibody discovery design challenge](https://www.nature.com/articles/s41587-024-02469-9).
* **2025-08-21**: IgGM is updated to a generative foundation model for antibody design, supporting de novo antibody design, affinity maturation, inverse design, structure prediction, and humanization.
* **2025-01-15**: IgGM is accepted at ICLR 2025, with the paper titled "IgGM: A Generative Model for Functional Antibody and Nanobody Design".

## Introduction

This repository provides the implementation for the following two papers:

The ICLR 2025 paper, **"IgGM: A Generative Model for Functional Antibody and Nanobody Design,"** introduces IgGM, a model that designs CDR sequences and the overall antibody structure given a framework sequence, and supports epitope-targeted antibody design.

**"A Generative Foundation Model for Antibody Design"** further extends IgGM into a general-purpose foundation model supporting de novo antibody design, affinity maturation, inverse design, structure prediction, and humanization.

## Model Versions

IgGM supports two model versions:

| Feature | v1.0 | v1.5 |
|---------|------|------|
| PLM backbone | ESM-PPI | ESM-3B (or PPI) |
| Side-chain prediction | Optional (`--enable_sidechain`) | Enabled by default |
| Confidence metrics (pLDDT/ipTM/pTM) | Optional (`--enable_conf_head`) | Enabled by default |
| Checkpoint format | Plain state dict (`.pth`) | Wrapped checkpoint (`.ckpt`) |
| Task-specific checkpoints | Yes | Unified checkpoint |

## Getting Started

### 1. Clone the repository

```shell
git clone https://github.com/TencentAI4S/IgGM.git
cd IgGM
```

### 2. Install

#### Option A: Install from PyPI (recommended)

You do not need to clone the repository for this option.

```shell
pip install IgGM
```

This installs the `IgGM` package and the `iggm`, `iggm-expand-cdr`, and `iggm-epitope-convert` commands. Model weights are downloaded automatically on first use. For a CUDA build of PyTorch, install the matching `torch` wheel from the PyTorch index first, then run `pip install IgGM`.

#### Option B: Install from source (conda)

```shell
conda env create -n IgGM -f environment.yaml
conda activate IgGM
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.0.1+cu117.html
```

**Optional dependencies:**

For visualization of affinity maturation results:
```shell
pip install logomaker
conda install -y -c bioconda abnumber
```

For structure relaxation (PyRosetta):
```shell
pip install https://west.rosettacommons.org/pyrosetta/release/release/PyRosetta4.Release.python311.ubuntu.wheel/pyrosetta-0-cp311-cp311-linux_x86_64.whl
```

### 3. Download the model (optional)

Pretrained weights are downloaded automatically from HuggingFace on first run. You may also download them manually into the `./checkpoints` folder:

- [HuggingFace](https://huggingface.co/Wolkenwandler/IgGM)

## Input Format

Prepare a FASTA file and a PDB file. The FASTA file should have the following structure (see the `examples` folder):

```
>H  # Heavy chain
VQLVESGGGLVQPGGSLRLSCAASXXXXXXXYMNWVRQAPGKGLEWVSVVXXXXXTFYTDSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCARXXXXXXXXXXXXXXWGQGTMVTVSS
>L  # Light chain
DIQMTQSPSSLSASVGDRVSITCXXXXXXXXXXXWYQQKPGKAPKLLISXXXXXXXGVPSRFSGSGSGTDFTLTITSLQPEDFATYYCXXXXXXXXXXXFGGGTKVEIK
>A  # Antigen (must match chain ID in PDB)
NLCPFDEVFNATRFASVYAWNRKRISNCVADYSVLYNFAPFFAFKCYGVSPTKLNDLCFTNVYADSFVIRGNEVSQIAPGQTGNIADYNYKLPDDFTGCVIAWNSNKLDSKVGGNYNYRYRLFRKSNLKPFERDISTEIYQAGNKPCNGVAGVNCYFPLQSYGFRPTYGVGHQPYRVVVLSFELLHAPATVCGP
```

- `X` marks designable regions.
- Use `--cal_epitope` to compute the epitope from a known complex structure:

```shell
python design.py --fasta examples/fasta.files.native/8iv5_A_B_G.fasta --antigen examples/pdb.files.native/8iv5_A_B_G.pdb --cal_epitope
```

The output format (1-indexed residue numbers) is: `7 8 9 10 11 12 13 14 108 109 110 111 112 113 114 115 116 118 167`

### Input preparation utilities

**Generate design FASTA files:** Mask specified CDR regions with `X` for design tasks.

```shell
# Mask CDR H3 only
python scripts/gen_design_fasta.py \
    --pid_fpath /data/dataset/prot_ids.txt \
    --fas_dpath /data/dataset/fasta.files \
    --design_dpath /data/dataset/fasta.files.design \
    --mask_region cdrh3

# Mask all heavy chain CDRs
python scripts/gen_design_fasta.py \
    --pid_fpath /data/dataset/prot_ids.txt \
    --fas_dpath /data/dataset/fasta.files \
    --design_dpath /data/dataset/fasta.files.design \
    --mask_region cdrh

# Mask all CDRs (heavy + light)
python scripts/gen_design_fasta.py \
    --pid_fpath /data/dataset/prot_ids.txt \
    --fas_dpath /data/dataset/fasta.files \
    --design_dpath /data/dataset/fasta.files.design \
    --mask_region cdr
```

Supported mask regions: `cdrh1`, `cdrh2`, `cdrh3`, `cdrl1`, `cdrl2`, `cdrl3`, `cdrh`, `cdrl`, `cdr`, `cdr1`, `cdr2`, `cdr3` (nanobody).

**Generate inter-chain feature files:** Pre-compute epitope/PPI contact features for inference.

```shell
# Generate epitope features (antigen side only)
python scripts/gen_icf_feat.py \
    --pid_fpath /data/dataset/prot_ids.txt \
    --fas_dpath /data/dataset/fasta.files \
    --pdb_dpath /data/dataset/pdb.files.native \
    --icf_dpath /data/dataset/icf.files.epitope \
    --icf_type epitope

# Generate PPI features (both antibody and antigen sides)
python scripts/gen_icf_feat.py \
    --pid_fpath /data/dataset/prot_ids.txt \
    --fas_dpath /data/dataset/fasta.files \
    --pdb_dpath /data/dataset/pdb.files.native \
    --icf_dpath /data/dataset/icf.files.ppi \
    --icf_type ppi
```

**Generate batch JSON files:** Build batch prediction JSON from dataset directories.

```shell
# Structure prediction task (seq2str), auto-calculate epitope
python scripts/gen_batch_json.py \
    --dataset_dir /data/dataset \
    --task seq2str \
    --calc_epitope \
    --output batch_seq2str.json

# Sequence design task, mask CDR H3
python scripts/gen_batch_json.py \
    --dataset_dir /data/dataset \
    --task design \
    --cdr_type h_cdr3 \
    --calc_epitope \
    --output batch_design_h_cdr3.json
```

## Examples

A Colab version maintained by Luis is available at [Colab-IgGM](https://github.com/Lefrunila/Colab-IgGM). Thanks to Luis for contributions!

**Common options:**
- `--relax` / `-r`: Run PyRosetta relaxation on output structures (also adds side-chain atoms).
- `--max_antigen_size 384` / `-mas 384`: Truncate antigen to 384 residues to reduce memory usage.
- `--version v1.5`: Use the v1.5 model (ESM-3B, side-chain & confidence enabled by default).
- `--num_samples 10` / `-ns 10`: Generate multiple samples per input.

---

### Example 1: Structure prediction

Predict the structure of an antibody/nanobody complex. When the PDB contains a complex, epitope information is computed automatically.

Add `--version v1.5` to use the v1.5 model (ESM-3B with side-chain & confidence enabled by default).

```shell
# Antibody
python design.py --fasta examples/fasta.files.native/8iv5_A_B_G.fasta \
    --antigen examples/pdb.files.native/8iv5_A_B_G.pdb \
    --epitope 7 8 9 10 11 12 13 14 108 109 110 111 112 113 114 115 116 118 167 157 158 160 161 162 163 164

# Nanobody
python design.py --fasta examples/fasta.files.native/8q94_C_NA_A.fasta \
    --antigen examples/pdb.files.native/8q94_C_NA_A.pdb \
    --epitope 109 110 111 112 113 114 115 116 117 120 121 140 141 148 149 150 151 152 153 154 155 156 157 158 159 160 161 162 163 165 166 167
```

### Example 2: Inverse design

Given a complex structure, design the corresponding sequence.

Add `--version v1.5` to use the v1.5 model (ESM-3B with side-chain & confidence enabled by default).

```shell
# Antibody
python design.py --fasta examples/fasta.files.design/8hpu_M_N_A/8hpu_M_N_A_CDR_H3.fasta \
    --antigen examples/pdb.files.native/8hpu_M_N_A.pdb \
    --epitope 7 8 9 10 11 12 13 14 108 109 110 111 112 113 114 115 116 118 167 157 158 160 161 162 163 164 \
    --run_task inverse_design

# Nanobody
python design.py --fasta examples/fasta.files.design/8q95_B_NA_A/8q95_B_NA_A_CDR_H3.fasta \
    --antigen examples/pdb.files.native/8q95_B_NA_A.pdb \
    --epitope 109 110 111 112 113 114 115 116 117 120 121 140 141 148 149 150 151 152 153 154 155 156 157 158 159 160 161 162 163 165 166 167 \
    --run_task inverse_design
```

### Example 3: Framework region redesign (humanization)

IgGM supports two humanization workflows:

#### v1.5 SDEdit humanization (recommended)

The dedicated `scripts/run_humanization_v15.py` script uses SDEdit sampling with the v1.5 model. It starts from a humanized template (chimera) and performs local optimization of framework regions via controlled back-mutations. Full-atom side-chain PDB and confidence metrics (pLDDT/ipTM/pTM) are output by default.

**Direct chimera mode** — provide a pre-built chimeric FASTA (human FR + mouse CDR):

```shell
python scripts/run_humanization_v15.py \
    --fasta examples/humanization/fasta.files.design.heavy_fr1/1vfb_B_A_C.fasta \
    --antigen examples/humanization/pdb.files.native/1vfb_B_A_C.pdb \
    --ckpt_path checkpoints/IgGM-v1.5.ckpt \
    --plm_path checkpoints/esm2_t36_3B_UR50D.pt \
    --igso3_buffer_path checkpoints/igso3_buffer.pth \
    --output outputs/humanized \
    --num_samples 4 --steps 50 --noise_strength 0.3
```

**BioPhi pipeline mode** — provide origin and BioPhi-humanized FASTAs, auto-build chimera:

```shell
python scripts/run_humanization_v15.py \
    --origin_fasta examples/humanization/fasta.files/1vfb_B_A_C.fasta \
    --biophi_fasta examples/humanization/fasta.files.biophi/1vfb_B_A_C.fasta \
    --save_chimeric_fasta outputs/chimeric.fasta \
    --antigen examples/humanization/pdb.files.native/1vfb_B_A_C.pdb \
    --ckpt_path checkpoints/IgGM-v1.5.ckpt \
    --plm_path checkpoints/esm2_t36_3B_UR50D.pt \
    --igso3_buffer_path checkpoints/igso3_buffer.pth \
    --output outputs/humanized \
    --num_samples 4 --steps 50 --noise_strength 0.3
```

Key parameters:
- `--noise_strength`: SDEdit noise level (0.1–0.3 conservative, 0.3–0.5 moderate, 0.5+ aggressive)
- `--num_samples`: number of candidates to generate (default 4)
- `--steps`: denoising steps (default 50)
- `--backbone_only`: output backbone atoms only (full-atom side-chain PDB by default)

Outputs per sample: `humanized_{i}.fasta`, `humanized_{i}.pdb`, `humanized_{i}_conf.json`

#### v1.0 / v1.5 FR design

The original `fr_design` task works with `design.py` for X-masked framework regions:

```shell
# v1.0
python design.py --fasta examples/humanization/fasta.files.design.heavy_fr1/1vfb_B_A_C.fasta \
    --antigen examples/humanization/pdb.files.native/1vfb_B_A_C.pdb \
    --run_task fr_design

# v1.5
python design.py --version v1.5 \
    --fasta examples/humanization/fasta.files.design.heavy_fr1/1vfb_B_A_C.fasta \
    --antigen examples/humanization/pdb.files.native/1vfb_B_A_C.pdb \
    --run_task fr_design
```

Refer to the `examples/humanization` folder for the full workflow, including the mouse antibody sequence and BioPhi-humanized intermediate.

### Example 4: Affinity maturation

Design sequence variants for improved binding affinity.

Add `--version v1.5` to use the v1.5 model (ESM-3B with side-chain & confidence enabled by default).

```shell
# Antibody
python design.py --fasta examples/fasta.files.design/8hpu_M_N_A/8hpu_M_N_A_CDR_H3.fasta \
    --antigen examples/pdb.files.native/8hpu_M_N_A.pdb \
    --fasta_origin examples/fasta.files.native/8hpu_M_N_A.fasta \
    --run_task affinity_maturation --num_samples 100

# Nanobody
python design.py --fasta examples/fasta.files.design/8q95_B_NA_A/8q95_B_NA_A_CDR_3.fasta \
    --antigen examples/pdb.files.native/8q95_B_NA_A.pdb \
    --fasta_origin examples/fasta.files.native/8q95_B_NA_A.fasta \
    --run_task affinity_maturation --num_samples 100
```

For multi-GPU parallel execution:
```shell
bash scripts/multi_runs.sh
```

Analyze results with the provided notebook:
```shell
scripts/Merge_output.ipynb
```

Output structure:
```
outputs/maturation/results/8hpu_M_N_A/
├── dup/                        # Duplicate sequence amino acid distribution
│   ├── logo.png
│   └── stacked_bar_chart.png
├── original/                   # Original sequence amino acid distribution
│   ├── logo.png
│   └── stacked_bar_chart.png
├── dedup.csv                   # Deduplicated sequence statistics
├── dedup_diff_freq.csv         # Deduplicated statistics with generation frequency
└── dup.csv                     # Duplicate sequence statistics
```

### Example 5: CDR H3 design

Design the CDR H3 region and predict the full complex structure.

Add `--version v1.5` to use the v1.5 model (ESM-3B with side-chain & confidence enabled by default).

```shell
# Antibody
python design.py --fasta examples/fasta.files.design/8hpu_M_N_A/8hpu_M_N_A_CDR_H3.fasta \
    --antigen examples/pdb.files.native/8hpu_M_N_A.pdb

# Nanobody
python design.py --fasta examples/fasta.files.design/8q95_B_NA_A/C8q95_B_NA_A_DR_3.fasta \
    --antigen examples/pdb.files.native/8q95_B_NA_A.pdb
```

### Example 6: Full CDR design

Design all CDR loops and predict the full complex structure.

Add `--version v1.5` to use the v1.5 model (ESM-3B with side-chain & confidence enabled by default).

```shell
# Antibody
python design.py --fasta examples/fasta.files.design/8hpu_M_N_A/8hpu_M_N_A_CDR_All.fasta \
    --antigen examples/pdb.files.native/8hpu_M_N_A.pdb

# Nanobody
python design.py --fasta examples/fasta.files.design/8q95_B_NA_A/8q95_B_NA_A_CDR_All.fasta \
    --antigen examples/pdb.files.native/8q95_B_NA_A.pdb
```

### Example 7: Design against a new epitope (no complex structure required)

Design an antibody targeting a specific epitope without needing the full complex structure.

Add `--version v1.5` to use the v1.5 model (ESM-3B with side-chain & confidence enabled by default).

```shell
# Antibody
python design.py --fasta examples/fasta.files.design/8hpu_M_N_A/8hpu_M_N_A_CDR_All.fasta \
    --antigen examples/pdb.files.native/8hpu_M_N_A.pdb \
    --epitope 7 8 9 10 11 12 13 14 108 109 110 111 112 113 114 115 116 118 167 157 158 160 161 162 163 164

# Nanobody
python design.py --fasta examples/fasta.files.design/8q95_B_NA_A/8q95_B_NA_A_CDR_All.fasta \
    --antigen examples/pdb.files.native/8q95_B_NA_A.pdb \
    --epitope 109 110 111 112 113 114 115 116 117 120 121 140 141 148 149 150 151 152 153 154 155 156 157 158 159 160 161 162 163 165 166 167
```

### Example 8: JSON batch input

Run batch design/inference from a JSON configuration file. Each entry can specify `version` to select v1.0 or v1.5 per entry.

```shell
python design.py --json batch_input.json --output ./outputs
```

The JSON format supports multiple entries with per-entry overrides for task, version, and other parameters. The batch mode supports worker sharding for multi-GPU setups:

```shell
python design.py --json batch_input.json --num_workers 4 --worker_id 0
```

### Example 9: Merge antigen chains

Combine multiple antigen chains into a single chain:

```shell
python scripts/merge_chains.py --antigen examples/pdb.files.native/8ucd.pdb --output ./outputs --merge_ids A_B_C
```

## Task Reference

| Task | `--run_task` / `--task` | Description |
|------|------------------------|-------------|
| Design | `design` | Co-design CDR sequences and complex structure |
| Inverse design | `inverse_design` | Design sequences given a known complex structure |
| FR design | `fr_design` | Redesign framework regions (e.g., humanization) |
| Humanization (v1.5) | `scripts/run_humanization_v15.py` | SDEdit humanization with BioPhi pipeline support |
| Affinity maturation | `affinity_maturation` | Generate sequence variants for improved binding |
| Sequence → Structure | `seq2str` | Predict structure from sequence alone |

## License

Our model and code are released under MIT License, and can be freely used for both academic and commercial purposes.

If you have any questions, please contact the IgGM team at wangrubo@hotmail.com, wufandi@outlook.com.

## Citing IgGM

If you use IgGM in your research, please cite our work.

```BibTeX
@inproceedings{
wang2025iggm,
title={Ig{GM}: A Generative Model for Functional Antibody and Nanobody Design},
author={Wang, Rubo and Wu, Fandi and Gao, Xingyu and Wu, Jiaxiang and Zhao, Peilin and Yao, Jianhua},
booktitle={The Thirteenth International Conference on Learning Representations},
year={2025},
url={https://openreview.net/forum?id=zmmfsJpYcq}
}
```

```BibTeX
@article {Wang2025.09.12.675771,
    author = {Wang, Rubo and Wu, Fandi and Shi, Jiale and Song, Yidong and Kong, Yu and Ma, Jian and He, Bing and Yan, Qihong and Ying, Tianlei and Zhao, Peilin and Gao, Xingyu and Yao, Jianhua},
    title = {A Generative Foundation Model for Antibody Design},
    year = {2025},
    doi = {10.1101/2025.09.12.675771},
    publisher = {Cold Spring Harbor Laboratory},
    URL = {https://www.biorxiv.org/content/early/2025/09/16/2025.09.12.675771},
    journal = {bioRxiv}
}
```
