---
name: de-novo-design
description: Use IgGM to perform de novo antibody/nanobody design against a given antigen and epitope. Trigger this skill whenever the user wants to design new antibodies/nanobodies from scratch, generate binders for a target antigen, design CDR loops (H1/H2/H3, optionally L1/L2/L3) for a specified epitope, scan CDR length combinations (e.g., RBX1-style screening), or build masked FASTA inputs for IgGM's `denovo` / `design` task. The skill covers the full workflow: choosing a VHH framework template, expanding CDR placeholders to user-specified lengths, identifying the epitope, running `iggm denovo` (or `python design.py`), and parallelizing across multiple GPUs. Supports both IgGM v1.0 (ESM-PPI + task-specific trunk) and v1.5 (ESM-3B + unified checkpoint with side-chain & confidence prediction).
---

# De Novo Antibody / Nanobody Design with IgGM

Design new antibody (Heavy + Light) or nanobody (VHH) sequences from scratch that bind a given antigen at a specified epitope, using IgGM's generative model.

The model jointly produces:
- CDR sequences for the masked positions
- The full antibody-antigen 3D structure (skip with `--no_pdb` if only sequences are needed)

## Model Versions

| Version | PLM | Checkpoint | Side-chain | Confidence | Notes |
|---------|-----|-----------|-----------|-----------|-------|
| **v1.0** (default) | ESM-PPI-650M | Task-specific trunks (`antibody_design_trunk.pth`, etc.) | Off (enable with `--enable_sidechain`) | Off (enable with `--enable_conf_head`) | Original IgGM |
| **v1.5** | ESM-3B (`esm2_t36_3B_UR50D.pt`) | Unified `IgGM-v1.5.ckpt` | **On** by default | **On** by default (pLDDT, ipTM, pTM) | Recommended for new projects |

Select version with `--version v1.5` (or `--version v1.0`). All checkpoints are auto-downloaded from HuggingFace on first use.

---

## 1. Inputs

| Input | Description |
|-------|-------------|
| Antigen PDB | Structure of the target antigen, chain ID `A` (or whatever chain ID matches the FASTA) |
| Masked FASTA | Antibody chain(s) with `X` at the positions to design, plus the antigen sequence |
| Epitope (optional) | List of antigen residue indices (1-based) defining the binding site |

### FASTA chain ID convention

| Chain ID | Meaning |
|----------|---------|
| `H` | Heavy chain (antibody or VHH) |
| `L` | Light chain (only for conventional antibody) |
| `A` (or any antigen chain ID present in the PDB) | Antigen |

> The chain ID of the antigen in the FASTA must match the chain ID in the PDB. The RBX1 example uses `R` for the antigen chain.

> **Numbering convention.** All CDR coordinates referenced in this skill follow the [IMGT numbering scheme](https://www.imgt.org/IMGTScientificChart/Numbering/IMGTIGVLsuperfamily.html): CDR1 = positions 27–38, CDR2 = positions 56–65, CDR3 = positions 105–117 (inclusive of IMGT gaps). The bundled templates and the `expand_cdr.py` helper are designed around this convention.

---

## 2. Choosing a framework template

### 2.a — Nanobody (VHH) templates

For nanobody de novo design, this skill ships with **6 real VHH framework templates** extracted from PDB entries, located at:

[skill/de-novo-design/template_vhh.fasta](/root/workspace/IgGM/skill/de-novo-design/template_vhh.fasta)

```
>8xvj
EVQLVESGGGLVQPGGSLRLSCAASXMSWVRQAPGKGLEWVSSXYYAHSLKGRFTISRDNSKNTLYLQMNSLRAEDTAIYYCXWGQGTLVTVSS
>8z8v
EVQLVESGGGLVQPGNSLRLSCAASXMSWVRQAPGKGLEWVSSXLYADSVKGRFTISRDNAKTTLYLQMNSLRPEDTAVYYCXSSQGTLVTVSS
>5jds
QVQLQESGGGLVQPGGSLRLSCAASXMAWFRQAPGKERERVAKXYLADSVKGRFTISQNNAKSTVYLQMNSLKPEDTAMYYCXWGQGTQVTVS
>7eow
EVQLVESGGGLVQPGGSLRLSCAASXMGWFRQAPGKGRELVAAXYYPDSVEGRFTISRDNAKRMVYLQMNSLRAEDTAVYYCAXWGQGTQVTVSS
>7xl0
EVQLVESGGGLVQPGGSLRLSCAASXMAWYRQAPGKGRELVAGXSYADSVKGRFTISRDNAKNTLYLQMNSLRPEDTAVYYCXWGQGTLVTVSS
>8coh
EVQLVESGGGLVQPGGSLRLSCAASXMAWFRQAPGQEREFVAGXLYADSVRGRFTNSRDNSKNTLYLQMNSLRAEDTAVYYCXWGQGTLVTVSS
```

Notes about this template file:
- Each entry is a **real VHH framework** (FR1 → FR2 → FR3 → FR4) with its three CDRs collapsed into a **single `X`** placeholder per CDR (3 X's per template, in the order CDR-H1, CDR-H2, CDR-H3 by IMGT).
- These three X's are *placeholders for length*: before running IgGM you must expand each `X` into `N` X's where `N` is the desired CDR length.
- Each template comes from a different VHH crystal structure (PDB ID is used as the FASTA header), so they cover diverse FR sequence backgrounds.

**Selection guidance**:
- If unsure, start with all 6 templates and let IgGM screen them.
- Templates `8xvj` / `8z8v` use the canonical `WVRQAPGKGLEWV` FR2 (most common in human-like VHHs).
- Templates `5jds` / `7eow` / `7xl0` / `8coh` use FR2/FR3 variants (`FRQ`, `YRQ`) common in camelid VHHs.

### 2.b — Conventional antibody (Fab) templates

For a Heavy + Light antibody this skill ships a single human germline Fab framework at
[skill/de-novo-design/template_fab.fasta](/root/workspace/IgGM/skill/de-novo-design/template_fab.fasta):

```
>IGHV3-23_IGHJ4
EVQLLESGGGLVQPGGSLRLSCAASXMSWVRQAPGKGLEWVSAXYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCXWGQGTLVTVSS
>IGKV1-5_IGKJ1
DIQMTQSPSTLSASVGDRVTITCRASXLNWYQQKPGKAPKLLIYXNLETGVPSRFSGSGSGTEFTLTISSLQPDDFATYYCXFGQGTKVEIK
```

Notes:
- The two records form **one Fab template**: heavy chain first (IGHV3-23 + IGHJ4), kappa light second (IGKV1-5 + IGKJ1). The shared template id is the heavy header.
- Each chain holds **three single-X markers** at the IMGT CDR1 / CDR2 / CDR3 positions, matching the VHH template style — six X's per Fab template in total.
- Add more Fab frameworks by appending additional (heavy, light) record pairs that follow the same single-X convention.

---
## 3. Workflow

### Step 1 — Prepare the antigen PDB

The antigen PDB must contain the antigen chain (and ideally only the antigen for de novo). Helpful utilities:

```bash
# Merge multiple antigen chains into a single chain
python scripts/merge_chains.py --antigen <input.pdb> --output ./outputs --merge_ids A_B_C
```

### Step 2 — Determine the epitope

Either:

**(a)** Compute it automatically from a reference complex (any structure where antibody and antigen are bound):
```bash
iggm design -f <ref_complex.fasta> -ag <ref_complex.pdb> --cal_epitope
```
This prints a 1-based residue list, e.g. `25 26 27 28 29 36 37 40 61 65 68 69 72 73 77 78`.

**(b)** Specify it manually:
```bash
--epitope 25 26 27 28 29 36 37 40 61 65 68 69 72 73 77 78
```

> Make sure the epitope indices follow the same residue ordering as the antigen sequence in the PDB you will pass to `design.py`.

### Step 3 — Build the masked FASTA

The FASTA fed to `design.py` must have one `X` per residue to design.

The same helper script handles both flavors (VHH and Fab); detection is automatic based on the number of records / X markers in the template FASTA.

#### 3.a — Nanobody (VHH) from a template in `template_vhh.fasta`

```bash
python scripts/expand_cdr.py \
    --template skill/de-novo-design/template_vhh.fasta \
    --template_id 8xvj \
    --cdrh1 7 --cdrh2 8 --cdrh3 12 \
    --antigen_pdb examples/pdb.files.native/8hpu_M_N_A.pdb \
    --antigen_chain A \
    --output outputs/expanded/VHH_8xvj_H1_7_H2_8_H3_12.fasta
```

The script:
1. Loads the chosen template from `template_vhh.fasta`.
2. Replaces the 3 single `X` placeholders with `cdrh1` / `cdrh2` / `cdrh3` X's respectively (IMGT CDR-H1 / H2 / H3).
3. Reads the antigen sequence from a PDB (or a FASTA / raw text file) and appends it under chain ID `--antigen_chain` (default `A`).
4. Writes a 2-record FASTA (`>H` + `><antigen_chain>`).

Use `--all_templates` to expand the same CDR-length combo across **all 6 templates** at once:

```bash
python scripts/expand_cdr.py \
    --template skill/de-novo-design/template_vhh.fasta \
    --all_templates \
    --cdrh1 7 --cdrh2 8 --cdrh3 12 \
    --antigen_pdb examples/pdb.files.native/8hpu_M_N_A.pdb \
    --antigen_chain A \
    --output_dir outputs/expanded/
```

Output filenames default to `VHH_<pdbid>_H1_<h1>_H2_<h2>_H3_<h3>.fasta`.

#### 3.b — Conventional antibody (Heavy + Light) from `template_fab.fasta`

The same script also expands Fab templates. Now there are **six** CDR length flags, three per chain:

```bash
python scripts/expand_cdr.py \
    --template skill/de-novo-design/template_fab.fasta \
    --template_id IGHV3-23_IGHJ4 \
    --cdrh1 8 --cdrh2 8 --cdrh3 12 \
    --cdrl1 6 --cdrl2 3 --cdrl3 9 \
    --antigen_pdb path/to/antigen.pdb \
    --antigen_chain A \
    --output examples/<your_target>/Fab_H1_8_H2_8_H3_12_L1_6_L2_3_L3_9.fasta
```

The output is a 3-record FASTA:

```
>H
EVQLLESGGGLVQPGGSLRLSCAASXXXXXXXXMSWVRQAPGKGLEWVSAXXXXXXXXYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCXXXXXXXXXXXXWGQGTLVTVSS
>L
DIQMTQSPSTLSASVGDRVTITCRASXXXXXXLNWYQQKPGKAPKLLIYXXXNLETGVPSRFSGSGSGTEFTLTISSLQPDDFATYYCXXXXXXXXXFGQGTKVEIK
>A
<ANTIGEN_SEQUENCE>
```

Grid scans work the same way as for VHH — combine `--cdrh*_range` with `--cdrl*_range` and pass `--output_dir` to write the full Cartesian product. Fab output filenames default to
`Fab_<template_id>_H1_<h1>_H2_<h2>_H3_<h3>_L1_<l1>_L2_<l2>_L3_<l3>.fasta`.

#### IMGT CDR position ranges (1-based, inclusive)

| CDR | Heavy / VHH | Light |
|-----|------------:|------:|
| CDR1 | 27 – 38 | 27 – 38 |
| CDR2 | 56 – 65 | 56 – 65 |
| CDR3 | 105 – 117 | 105 – 117 |

In `template_fab.fasta` the actual CDR residues per chain are: H1 `GFTFSNSA` (8aa), H2 `IWYDGSKT` (8aa), H3 `AKNDNYFFDY` (10aa), L1 `QSISYN` (6aa), L2 `YAS` (3aa), L3 `QQSYNVPYT` (9aa) — all collapsed into single `X` placeholders so you can re-expand them to any IMGT-allowed length.

### Step 4 — Run IgGM

After `pip install -e .`, use the `iggm` CLI command directly. The `denovo` subcommand is the recommended entry point for de novo design:

#### Basic usage (v1.0, original)

```bash
iggm denovo \
    -f outputs/expanded/VHH_8xvj_H1_7_H2_8_H3_12.fasta \
    -ag examples/pdb.files.native/8hpu_M_N_A.pdb \
    --output outputs/denovo/VHH_8xvj \
    --epitope 7 8 9 10 11 12 13 14 108 109 110 111 112 113 114 115 116 118 \
    -ns 100 -s 10
```

#### Using v1.5 (recommended for new projects)

```bash
iggm denovo \
    -f outputs/expanded/VHH_8xvj_H1_7_H2_8_H3_12.fasta \
    -ag examples/pdb.files.native/8hpu_M_N_A.pdb \
    --output outputs/denovo/VHH_8xvj \
    --epitope 7 8 9 10 11 12 13 14 108 109 110 111 112 113 114 115 116 118 \
    --version v1.5 \
    -ns 100 -s 10
```

> **Legacy mode**: You can also use `python design.py denovo ...` or `python design.py --run_task design ...` for backward compatibility.

v1.5 automatically enables:
- **Side-chain prediction**: full-atom output (disable with `--disable_sidechain`)
- **ConfidenceHead**: outputs pLDDT, ipTM, pTM metrics per sample (disable with `--disable_conf_head`)
- **ESM-3B PLM**: larger protein language model for better feature extraction

#### JSON batch input mode

For large-scale screening, use JSON batch input with multi-seed sampling and automatic resume:

```bash
iggm denovo --json batch_input.json --output ./outputs --version v1.5
```

JSON format example:
```json
[
  {
    "name": "target_1",
    "modelSeeds": [42, 123, 456],
    "sequences": [
      {"protein": {"id": "H", "sequence": "EVQLVESGGGLVQ...XXXXXX...WGQGTLVTVSS"}},
      {"protein": {"id": "A", "sequence": "KVFGR...", "antigen_path": "path/to/antigen.pdb", "antigen_id": "A", "antigen_epitope": [7,8,9,10,11]}}
    ]
  }
]
```

Multi-GPU sharding for JSON batch:
```bash
# 4 GPUs, each worker handles 1/4 of entries
CUDA_VISIBLE_DEVICES=0 iggm denovo --json batch.json --num_workers 4 --worker_id 0 &
CUDA_VISIBLE_DEVICES=1 iggm denovo --json batch.json --num_workers 4 --worker_id 1 &
CUDA_VISIBLE_DEVICES=2 iggm denovo --json batch.json --num_workers 4 --worker_id 2 &
CUDA_VISIBLE_DEVICES=3 iggm denovo --json batch.json --num_workers 4 --worker_id 3 &
wait
```

### Step 5 — Inspect the results

The output directory contains, per sample `i`:
- `<basename>_<i>.fasta` — designed sequence (chains `H`, optional `L`, antigen)
- `<basename>_<i>.pdb` — designed antibody-antigen complex (omit by passing `--no_pdb`)
- `<basename>_<i>_conf.json` — confidence metrics (v1.5 with ConfidenceHead enabled)

**Confidence metrics** (v1.5):
- `ranking_confidence`: composite score (0.8×ipTM + 0.1×pTM_binder + 0.1×pLDDT_binder)
- `iptm`: interface predicted TM-score (antibody-antigen interface quality)
- `plddt_binder`: mean pLDDT over antibody residues
- `plddt_design`: mean pLDDT over designed (CDR) residues
- `ptm`: predicted TM-score for the full complex

**JSON batch mode** additionally produces:
- `<name>/<name>_ranking_scores.csv` — per-seed/sample confidence scores
- `batch_summary.csv` — global summary with best scores per entry

To sift through hundreds of candidates, group by sequence and rank by occurrence frequency or `ranking_confidence`, mirroring the analysis used for affinity maturation (see [scripts/collect_maturation_results.py](/root/workspace/IgGM/scripts/collect_maturation_results.py) for an aggregator that handles both CDR and FR runs).

---

## 4. Key parameters

### CLI invocation

```bash
# Subcommand mode (recommended)
iggm denovo [options]
iggm design [options]

# Legacy mode (backward compatible)
python design.py --run_task design [options]
```

### Core parameters

| Flag | Short | Purpose |
|------|-------|---------|
| `--fasta` | `-f` | Masked input FASTA |
| `--antigen` | `-ag` | Antigen PDB (required for all tasks) |
| `--json` | `-j` | JSON batch input file (alternative to --fasta + --antigen) |
| `--output` | `-o` | Output directory |
| `--epitope` | | Antigen residue indices (space-separated, 1-based, required) |
| `--cal_epitope` | `-ce` | Compute the epitope from a reference complex and exit |
| `--num_samples` | `-ns` | Number of independent samples to generate |
| `--temperature` | `-t` | Sampling temperature (default 1.0) |
| `--steps` | `-s` | Diffusion sampling steps (default 10) |
| `--chunk_size` | `-cs` | Chunk size for long antigens (default 64) |
| `--max_antigen_size` | `-mas` | Truncate antigen to N residues centred on the epitope |
| `--relax` | `-r` | Relax with PyRosetta and add side chains |
| `--device` | `-d` | Inference device |
| `--no_pdb` | | Skip PDB output |

### Version & model selection (v1.5)

| Flag | Purpose |
|------|---------|
| `--version` | `v1.0` (default) or `v1.5` |
| `--ckpt_path` | Override design checkpoint path |
| `--plm_path` | Override PLM (ESM/PPI) path |
| `--igso3_buffer_path` | Override IGSO3 buffer path (use `"none"` to skip) |
| `--use_ppi_pt` | Use PPI PLM instead of ESM-3B (v1.5 only) |

### Side-chain & confidence

| Flag | Purpose |
|------|---------|
| `--enable_sidechain` | Enable side-chain prediction (v1.0 only; v1.5 enables by default) |
| `--disable_sidechain` | Disable side-chain prediction (v1.5 only) |
| `--enable_conf_head` | Enable ConfidenceHead (v1.0 only; v1.5 enables by default) |
| `--disable_conf_head` | Disable ConfidenceHead (v1.5 only) |
| `--backbone_only` | Output only backbone atoms (N, CA, C, O), no side-chain |

### Advanced / batch parameters

| Flag | Purpose |
|------|---------|
| `--precision` | Model precision: `fp32` (default), `fp16`, `bf16` |
| `--pmsk_type` | Mask type override: `none`, `all`, `cdr`, `cdr3` |
| `--init_from_input_cord` | Use input structure coordinates as sampling initialization |
| `--worker_id` | Current worker ID (for multi-GPU sharding, 0-based) |
| `--num_workers` | Total number of workers (default 1) |
| `--resume` / `--no_resume` | Resume skips completed tasks (default: enabled) |
| `--debug_infer` | Enable verbose diagnostic logs |

---

## 5. Example: nanobody screen (CDR length scan × all templates)

This is the canonical workflow when you have a target whose epitope is known and you want to screen many (template, CDR-length) combinations.

**Target**: any antigen PDB (we use `8hpu_M_N_A.pdb` from the bundled examples)
**Epitope (1-based)**: replace with the residue indices that define your binding site
**CDR length grid**: e.g. `H1 ∈ [6,8]`, `H2 ∈ [7,9]`, `H3 ∈ [7,19]` (117 cells)
**Templates**: all 6 from `template_vhh.fasta`
**Samples per cell**: 1000

Step 1 — Generate one masked FASTA per (template, H1, H2, H3) combination:

```bash
FASTA_DIR=outputs/expanded
mkdir -p "$FASTA_DIR"

for H1 in 6 7 8; do
    for H2 in 7 8 9; do
        for H3 in {7..19}; do
            python scripts/expand_cdr.py \
                --template skill/de-novo-design/template_vhh.fasta \
                --all_templates \
                --cdrh1 "$H1" --cdrh2 "$H2" --cdrh3 "$H3" \
                --antigen_pdb examples/pdb.files.native/8hpu_M_N_A.pdb \
                --antigen_chain A \
                --output_dir "$FASTA_DIR"
        done
    done
done
```

Step 2 — Submit the design jobs across multiple GPUs (see Section 6 below for a parallelization template).

---

## 6. Multi-GPU parallelization

`design.py` is single-process. To parallelize, launch one process per GPU (each working on a different FASTA, or each generating a slice of the samples):

### FASTA mode (one job per GPU)

```bash
# One job per GPU, each FASTA is a different template / CDR-length combo
i=0
for FASTA in outputs/expanded/*.fasta; do
    GPU=$((i % 8)); i=$((i+1))
    CUDA_VISIBLE_DEVICES=$GPU iggm denovo \
        -f "$FASTA" \
        -ag examples/pdb.files.native/8hpu_M_N_A.pdb \
        --output "outputs/denovo/$(basename "$FASTA" .fasta)" \
        --version v1.5 \
        -ns 1000 \
        --epitope 7 8 9 10 11 12 13 14 108 109 110 111 112 113 114 115 116 118 167 157 158 160 161 162 163 164 \
        -mas 600 &
done
wait
```

### JSON mode (worker sharding)

```bash
# 8 GPUs, each worker handles 1/8 of JSON entries
for i in $(seq 0 7); do
    CUDA_VISIBLE_DEVICES=$i iggm denovo \
        --json batch_input.json \
        --output outputs/denovo \
        --version v1.5 \
        --num_workers 8 --worker_id $i &
done
wait
```

For a more robust submission with concurrency control (FIFO-based GPU token bucket so each card processes one job at a time), spawn workers that read from a FIFO and return their GPU id when finished — see any standard "GPU pool" Bash pattern.

---

## 7. Troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| OOM on large antigen | Antigen too long | `-mas 384` (or smaller); also `-cs 32` |
| OOM with v1.5 | ESM-3B is large (~6GB) | Use `--precision bf16` or `--precision fp16` |
| Antigen chain not found in PDB | Chain ID mismatch | Make the FASTA antigen header match the PDB chain ID |
| Designed sequence still has `X` | CDR positions were not all expanded | Re-check `expand_cdr.py` arguments and the resulting FASTA |
| Epitope auto-detection fails | The input PDB has no antibody bound | Provide `--epitope` manually |
| No `_conf.json` output | ConfidenceHead disabled or v1.0 | Use `--version v1.5` or `--enable_conf_head` |
| Side-chain atoms missing in PDB | Side-chain disabled | Use `--version v1.5` or `--enable_sidechain` |

---

## 8. Related skills

- For optimizing an existing antibody (CDR/FR mutation scan), see the [affinity-maturation](/root/workspace/IgGM/skill/affinity-maturation/SKILL.md) skill.
- For humanization (framework region redesign with SDEdit), see the [humanization](/root/workspace/IgGM/skill/humanization/SKILL.md) skill.
