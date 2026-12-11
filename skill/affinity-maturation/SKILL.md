---
name: affinity-maturation
description: Use IgGM to perform affinity maturation (亲和力成熟化) on an existing antibody or nanobody. Use this skill when the user wants to optimize antibody/nanobody sequences for higher binding affinity, mutate CDR or FR positions, perform site-by-site mutation scanning, or improve binding to a known antigen. This skill covers the complete workflow: parsing the PDB/CIF complex, identifying interface residues, splitting optimization sites into CDR / FR groups, generating masked FASTA + origin FASTA, running IgGM with `iggm affinity_maturation` / `iggm fr_design`, and aggregating the resulting sequences. Trigger this skill whenever the user mentions "affinity maturation", "亲和力成熟化", "antibody optimization", "CDR mutation scanning", "FR redesign", or names a project like Fab-18 / Nb61, even if they do not explicitly say "skill".
---

# Affinity Maturation with IgGM

Optimize an existing antibody or nanobody against a known antigen using IgGM's two specialized model heads. The key idea is to **split the optimization sites into CDR and FR groups and run them with different tasks**.

> The CDR length is **fixed** during affinity maturation – it inherits the wildtype length. To customize CDR lengths use the [de-novo-design](/root/workspace/IgGM/skill/de-novo-design/SKILL.md) skill instead.

## 0. Model Version Selection

IgGM supports two model versions for affinity maturation:

| Version | PLM | Checkpoint | Side-chain | Confidence | Notes |
|---------|-----|-----------|-----------|------------|-------|
| **v1.0** (default) | ESM-PPI-650M | Task-specific (`antibody_design_trunk.pth` / `antibody_fr_design_trunk.pth`) | ❌ (opt-in `--enable_sidechain`) | ❌ (opt-in `--enable_conf_head`) | Original IgGM |
| **v1.5** | ESM-3B (2560-dim) | Unified (`IgGM-v1.5.ckpt`) | ✅ default | ✅ default (pLDDT/ipTM/pTM) | Recommended for new projects |

To use v1.5, add `--version v1.5` to any `design.py` command. The unified checkpoint handles all tasks (`design`, `fr_design`, `affinity_maturation`, `seq2str`) without switching weight files.

```bash
# v1.5 example (CDR track)
iggm affinity_maturation \
  -f examples/fasta.files.design/8hpu_M_N_A/8hpu_M_N_A_CDR_H3.fasta \
  -ag examples/pdb.files.native/8hpu_M_N_A.pdb \
  -fo examples/fasta.files.native/8hpu_M_N_A.fasta \
  --version v1.5 \
  --num_samples 500
```

**v1.5 confidence output**: When ConfidenceHead is enabled (default for v1.5), each sample produces a `*_conf.json` file with `ranking_confidence`, `ipTM`, `plddt_binder`, and `plddt_design` metrics. Use these to rank candidates alongside frequency-based selection.

## 1. Two-Track Strategy (Most Important Concept)

IgGM ships two model heads that are loaded automatically based on `--run_task`. You should always run them as two separate jobs:

### v1.0 (task-specific checkpoints)

| Track | `--run_task` | Model weight | Mask file | Need `--fasta_origin` | Output |
|-------|--------------|--------------|-----------|----------------------|--------|
| **CDR track** | `affinity_maturation` | `antibody_design_trunk.pth` | `*_CDR_masked.fasta` | ✅ Required | FASTA only (per-position scan) |
| **FR track** | `fr_design` | `antibody_fr_design_trunk.pth` | `*_FR_masked.fasta` | ❌ Not used | FASTA + PDB (joint design) |

### v1.5 (unified checkpoint)

| Track | `--run_task` | Model weight | Mask file | Need `--fasta_origin` | Output |
|-------|--------------|--------------|-----------|----------------------|--------|
| **CDR track** | `affinity_maturation` | `IgGM-v1.5.ckpt` | `*_CDR_masked.fasta` | ✅ Required | FASTA + confidence JSON |
| **FR track** | `fr_design` | `IgGM-v1.5.ckpt` | `*_FR_masked.fasta` | ❌ Not used | FASTA + PDB (with side-chain) + confidence JSON |

> With v1.5, both tracks use the same unified checkpoint. The `--run_task` flag still controls the sampling behavior (per-position scan vs joint design).

**Why split?**

- `affinity_maturation` runs **single-position mutational scanning**: for every masked position it un-masks the others using `--fasta_origin`, asks the model to propose 1 amino acid, and writes one FASTA per (position × sample). This is the right behavior for CDR optimization where positions are highly coupled to the wildtype context.
- `fr_design` does **joint design** of all masked positions in one shot, and additionally outputs a relaxed PDB. This is the right behavior for FR positions which act more like backbone-supporting residues.

If you put FR positions into the CDR mask (or vice versa) the wrong model head is used and results degrade.

## 2. End-to-End Workflow

```
┌────────────────────────┐
│ Complex PDB / CIF      │
└──────────┬─────────────┘
           ▼
┌────────────────────────┐    Step 1: prepare_*_maturation.py
│ Parse chains + atoms   │    - parse sequences (>H, optional >L, >A)
│ Compute interface (5Å) │    - calc_contacts_fast (KD-tree, cutoff 5.0 Å)
│ Expand ±2 neighbors    │    - candidate sites = contacts ⊕ ±2 neighbors
│ Apply fixed mutations  │    - bake known-good mutations into the H/L sequence
└──────────┬─────────────┘
           ▼
┌────────────────────────┐    Step 2: split CDR / FR positions by IMGT
│ Split CDR vs FR sites  │    - IMGT ranges (CDR1 27-38, CDR2 56-65, CDR3
│ Write CDR_masked.fasta │      105-117 — same on H, L and VHH)
│ Write FR_masked.fasta  │    - exclude fixed positions from masking
│ Write origin.fasta     │    - origin = sequence with fixed mutations baked in
│ Write wildtype.fasta   │
│ Convert CIF → PDB      │
└──────────┬─────────────┘
           ▼
┌────────────────────────┐    Step 3: run_*_maturation.sh
│ CDR track on GPU 0–6   │    - 7 shards via --worker_id / --num_workers
│ FR  track on GPU 7     │    - --no_pdb on FR (FASTA is enough)
└──────────────────────────┘
           ▼
┌──────────────────────────┐    Step 4: scripts/collect_maturation_results.py
│ Aggregate FASTAs       │    - dedup, frequency, logo, stacked-bar
│ Sort by Frequency desc │    - high-frequency mutation = high-confidence pick
└──────────────────────────┘
```
## 3. Step 1 – Identify Optimization Sites

The `prepare_<name>_maturation.py` scripts share the same logic. The defaults are deliberately conservative; tune them only if you have a reason to.

| Knob | Default | Meaning |
|------|---------|---------|
| `distance_cutoff` | `5.0 Å` | Atom-pair distance defining a contact |
| `neighbor_range` | `±2`   | Sequence neighbors of a contact also become candidates |
| Fixed mutations  | project-specific | Already-validated mutations baked into `*_origin.fasta` and excluded from masking |

**Reference implementations** (kept inside our internal `experiments/` tree, not
shipped with the repo – treat them as worked examples to copy from):
- `prepare_fab18_maturation.py` – antibody (H + L + A), fixed S100H + A108T
- `prepare_nb61_maturation.py` – nanobody (H + A only), fixed G44R, also remaps CIF chain IDs `A→H, B→A`

**Chain ID convention required by IgGM** (any other IDs must be remapped at this step):

| Role | Chain ID |
|------|----------|
| Heavy / VHH | `H` |
| Light (antibody only) | `L` |
| Antigen | `A` |

## 4. Step 2 – Split CDR vs FR & Generate FASTA

The list of candidate sites from Step 1 is partitioned by **IMGT** CDR ranges. The reference splitter (a worked example lives in our internal `experiments/` tree as `split_cdr_fr_positions.py`) calls ANARCI on each chain to map every residue to its IMGT position before partitioning, so the CDR/FR split is always aligned with the numbering scheme on which IgGM's two trunks were trained.

### IMGT CDR ranges (1-based, inclusive)

| Region | Antibody H | Antibody L | VHH (H only) |
|--------|-----------:|-----------:|-------------:|
| CDR1 | 27 – 38 | 27 – 38 | 27 – 38 |
| CDR2 | 56 – 65 | 56 – 65 | 56 – 65 |
| CDR3 | 105 – 117 | 105 – 117 | 105 – 117 |

> Position numbers are IMGT positions, not raw FASTA indices. They include gap positions, so the actual CDR amino-acid run is usually shorter than the range width — use ANARCI (or equivalent) to map sequence indices to IMGT positions.

### Generated files (in `examples/<name>_maturation/`)

| File | Used by | Notes |
|------|---------|-------|
| `<name>_CDR_masked.fasta` | CDR track `--fasta` | `X` only on CDR candidate positions, fixed mutations baked in |
| `<name>_FR_masked.fasta`  | FR track `--fasta` | `X` only on FR candidate positions |
| `<name>_origin.fasta`     | CDR track `--fasta_origin` | Wildtype with fixed mutations baked in (no `X`) |
| `<name>_wildtype.fasta`   | reference only | Pure wildtype, never given to the model |
| `<name>.pdb`              | both tracks `--antigen` | Chains H (/L) /A only |

### FASTA layout recap

```
>H
EVQLLESGGGLVQPGGSLRLSCAASGFTFXXXXXSWVRQAPGKGLEWVSAIXXXXXXXXXXDXXXXXFTISRDNSKNTLYLQMNSLRAEDTAVYYCAXXHXXXXXXXTXXDYWGQGTLVTVSS
>L                                  ← absent for nanobodies
DIQMTQSPSTLSASVGDRVTITCRAXXXXXXXLAWYQQKPGKAPKLLIYDASSLQSGVPSRFSGSGSGTEFTLTISSLQPDDFATYYCQXXXXXXXXTSGQGTKVEIK
>A
KITSAFKY...   ← antigen (chain A), never masked
```

`X` marks positions to optimize. Anything else is held fixed.

## 5. Step 3 – Run IgGM

### CLI Examples

After `pip install -e .`, use the `iggm` CLI command directly:

```bash
# CDR track (v1.0) ─ uses antibody_design_trunk.pth
iggm affinity_maturation \
  -f  examples/fasta.files.design/8hpu_M_N_A/8hpu_M_N_A_CDR_H3.fasta \
  -ag examples/pdb.files.native/8hpu_M_N_A.pdb \
  -fo examples/fasta.files.native/8hpu_M_N_A.fasta \
  --num_samples  500 \
  --output       outputs/maturation/8hpu_CDR_H3 \
  --epitope      7 8 9 10 11 12 13 14 108 109 110 111 112 113 114 115 116 118 167 157 158 160 161 162 163 164

# CDR track (v1.5) ─ uses IgGM-v1.5.ckpt, outputs confidence metrics
iggm affinity_maturation \
  -f  examples/fasta.files.design/8hpu_M_N_A/8hpu_M_N_A_CDR_H3.fasta \
  -ag examples/pdb.files.native/8hpu_M_N_A.pdb \
  -fo examples/fasta.files.native/8hpu_M_N_A.fasta \
  --version      v1.5 \
  --num_samples  500 \
  --output       outputs/maturation/8hpu_CDR_H3 \
  --epitope      7 8 9 10 11 12 13 14 108 109 110 111 112 113 114 115 116 118 167 157 158 160 161 162 163 164

# FR track (v1.0) ─ uses antibody_fr_design_trunk.pth
iggm fr_design \
  -f  <YOUR_FR_MASK>.fasta \
  -ag examples/pdb.files.native/8hpu_M_N_A.pdb \
  --num_samples  500 \
  --no_pdb \
  --output       outputs/maturation/8hpu_FR \
  --epitope      7 8 9 10 11 12 13 14 108 109 110 111 112 113 114 115 116 118 167 157 158 160 161 162 163 164

# FR track (v1.5) ─ uses IgGM-v1.5.ckpt, side-chain + confidence enabled
iggm fr_design \
  -f  <YOUR_FR_MASK>.fasta \
  -ag examples/pdb.files.native/8hpu_M_N_A.pdb \
  --version      v1.5 \
  --num_samples  500 \
  --no_pdb \
  --output       outputs/maturation/8hpu_FR \
  --epitope      7 8 9 10 11 12 13 14 108 109 110 111 112 113 114 115 116 118 167 157 158 160 161 162 163 164
```

> **Legacy mode**: You can also use `python design.py --run_task affinity_maturation ...` or `python design.py --run_task fr_design ...` for backward compatibility.

> Replace `<YOUR_FR_MASK>.fasta` with a FASTA whose framework residues to be redesigned are marked with `X`. `examples/fasta.files.design/8hpu_M_N_A/` ships CDR-only masks; FR masks are project-specific.

### Multi-GPU CLI

The shipped scripts launch **CDR on GPU 0–6 (7 shards)** and **FR on GPU 7 (1 shard)** in parallel. Sharding is done with `--worker_id $gpu_id --num_workers 7`, so each GPU only handles its own 1/7 of the (position × sample) task list. Combined with the `os.path.exists` guard inside the runner, the scripts also support **safe resume** – just rerun the script and finished tasks will be skipped.

Reference shell scripts (one for an antibody, one for a nanobody) ship as runnable
examples; copy and adapt them to your own target by editing the `pdb_file`,
`epitope` and `fasta_*` paths at the top:

```bash
# Pseudocode
for gpu_id in 0 1 2 3 4 5 6; do
  (CUDA_VISIBLE_DEVICES=$gpu_id iggm affinity_maturation \
      -f  <CDR_masked.fasta> \
      -ag <complex.pdb> \
      -fo <origin.fasta> \
      --num_samples  500 \
      --output       outputs/maturation/<name>_CDR \
      --worker_id    $gpu_id --num_workers 7 \
      --epitope      <residue list>) &
done
(CUDA_VISIBLE_DEVICES=7 iggm fr_design \
    -f  <FR_masked.fasta> \
    -ag <complex.pdb> \
    --num_samples 500 \
    --no_pdb \
    --output   outputs/maturation/<name>_FR \
    --epitope  <residue list>) &
wait
```

### Epitope handling

```bash
# auto-calc from the complex (prints the residue list, then exits)
iggm design -f <CDR_masked.fasta> -ag <complex.pdb> --cal_epitope

# manual specification (1-based, in antigen-chain order)
--epitope 76 77 78 79 82 152 153 154 155 156 157 162 164 167 168 169 170 171 176 179 262
```

If the antigen is huge, also pass `--max_antigen_size 384` to crop it around the epitope.

## 6. Step 4 – Aggregate Generated Sequences

Two equivalent paths are available:

* **Command line** (recommended for headless / batch use): [scripts/collect_maturation_results.py](/root/workspace/IgGM/scripts/collect_maturation_results.py).
* **Notebook**: a Jupyter-based interactive variant is available at [scripts/plot_maturation_logos.ipynb](/root/workspace/IgGM/scripts/plot_maturation_logos.ipynb), which renders sequence-logo plots over the masked positions. The bundled demo cell is wired against PDB `8hpu` (a public antibody/antigen complex); change the `prot_ids` and FASTA paths to point at your own task.

The CLI handles both VHH (chain `H` only) and Fab (chains `H`+`L`) tasks automatically and can aggregate several runs in one go:

```bash
# Single task
python scripts/collect_maturation_results.py \
    --task-name 8hpu_CDR_H3 \
    --mask      examples/fasta.files.design/8hpu_M_N_A/8hpu_M_N_A_CDR_H3.fasta \
    --reference examples/fasta.files.native/8hpu_M_N_A.fasta \
    --fasta-dir outputs/maturation/8hpu_CDR_H3

# Several tasks at once (CDR-H3 + CDR-All for the same target)
python scripts/collect_maturation_results.py \
    --task 8hpu_CDR_H3:examples/fasta.files.design/8hpu_M_N_A/8hpu_M_N_A_CDR_H3.fasta:examples/fasta.files.native/8hpu_M_N_A.fasta:outputs/maturation/8hpu_CDR_H3 \
    --task 8hpu_CDR_All:examples/fasta.files.design/8hpu_M_N_A/8hpu_M_N_A_CDR_All.fasta:examples/fasta.files.native/8hpu_M_N_A.fasta:outputs/maturation/8hpu_CDR_All
```

Set `--reference` to the **post-fixation** FASTA when your project has fixed pre-mutations from a previous round (e.g. a humanizing back-mutation set you want to keep); the diff column will then list only the additional mutations IgGM proposed *on top of* those fixes.

Output layout (per task):

```
outputs/maturation/<name>/                     ← raw FASTAs (one per sample)
outputs/maturation/results/<name>/
├── dup/                  stacked_bar_chart_<chain>.png + logo_<chain>.png  (with duplicates)
├── original/             stacked_bar_chart_<chain>.png + logo_<chain>.png  (reference)
├── <name>_dup.csv                 raw sequence counts (with duplicates)
├── <name>_dedup.csv               unique sequences
├── <name>_dedup_diff_freq.csv     unique sequences + per-position mutations + Frequency
├── <name>_position_stats.csv      per-position amino acid frequencies
└── <name>_suggested_mutations.csv mutations whose frequency ≥ --freq-threshold (default 5%)
```

**Picking mutations**: sort `<name>_dedup_diff_freq.csv` by `Frequency` descending — high-frequency proposals are the model's high-confidence calls. `<name>_suggested_mutations.csv` provides a pre-filtered shortlist.

## 7. Worked Example A – Fab-18 Antibody (H + L + A)

Project background: ETAR-bound Fab-18 from an AlphaFold3 complex (`Fab-18.cif`). Round-1 wet-lab confirmed S100H and A108T as beneficial; we **fix** these and optimize the rest.

```bash
# 1. Prepare (parses CIF, computes contacts, writes masked FASTAs + PDB)
python experiments/fab18-maturation/prepare_fab18_maturation.py

# 2. Split candidate sites into CDR / FR FASTAs by IMGT
python experiments/fab18-maturation/split_cdr_fr_positions.py

# 3. Run on 8 GPUs (CDR on 0–6, FR on 7)
bash experiments/fab18-maturation/run_fab18_maturation.sh

# 4. Aggregate → scripts/collect_maturation_results.py
```

Numbers for this project:

| Quantity | Value |
|----------|-------|
| Fixed mutations | S100H, A108T |
| CDR optimization sites | 22 (H) + 14 (L) = **36** |
| FR optimization sites  | 9 (H) + 1 (L) = **10** |
| Antigen epitope (21 residues) | `76 77 78 79 82 152 153 154 155 156 157 162 164 167 168 169 170 171 176 179 262` |

## 8. Worked Example B – Nb61 Nanobody (H + A only)

```bash
python prepare_<your_project>_maturation.py    # remap chain IDs as needed (CIF A→H, B→A in our Nb61 case)
# then launch the same multi-GPU pattern as in Section 7
```

| Quantity | Value |
|----------|-------|
| Fixed mutations | G44R |
| CDR optimization sites | ~35 (re-split on IMGT) |
| FR optimization sites  | ~25 (re-split on IMGT) |

> Nanobodies have **no light chain** – the FASTA only contains `>H` and `>A`. Make sure your prepare script does not emit a `>L` block.

## 9. Reusing the Pipeline on a New Target

The two `prepare_*_maturation.py` scripts are templates – copy and adjust the four project-specific blocks:

1. `cif_path` (or PDB path) at the top of `main()`
2. The chain-id mapping inside `parse_cif_*` if your CIF uses non-`H/L/A` IDs
3. The `fixed_positions` set + the lines that bake mutations into `nb_seq_mutated`
4. The output directory name (`examples/<your_name>_maturation/`)

Then mirror an IMGT-based CDR/FR splitter and write a `run_<your_name>_maturation.sh` shell script following the multi-GPU pattern shown in Section 5. Everything downstream (sharding, resume, aggregation via [scripts/collect_maturation_results.py](/root/workspace/IgGM/scripts/collect_maturation_results.py)) is project-agnostic.

## 10. Parameter Cheat-Sheet

| Parameter | CDR track | FR track | Notes |
|-----------|-----------|----------|-------|
| `--run_task` | `affinity_maturation` | `fr_design` | |
| `--version` | `v1.0` or `v1.5` | `v1.0` or `v1.5` | v1.5 uses ESM-3B + unified ckpt |
| `--fasta` | `*_CDR_masked.fasta` | `*_FR_masked.fasta` | |
| `--fasta_origin` | required | not used | |
| `--antigen` | complex PDB | complex PDB | |
| `--epitope` | manual or `--cal_epitope` | manual or `--cal_epitope` | |
| `--num_samples` | 500 (typical) | 500 (typical) | |
| `--no_pdb` | usually off | usually on (FASTA is enough) | |
| `--backbone_only` | optional | optional | Output backbone atoms only (N/CA/C/O) |
| `--worker_id` / `--num_workers` | shard across GPUs | usually single GPU | |
| `--max_antigen_size` | 384 if antigen is large | 384 if antigen is large | |
| `--relax` / `-r` | optional (PyRosetta) | optional | |
| `--precision` | `fp32` / `fp16` / `bf16` | `fp32` / `fp16` / `bf16` | v1.5 benefits from bf16 |
| `--enable_sidechain` | v1.0 opt-in | v1.0 opt-in | v1.5 enables by default |
| `--disable_sidechain` | — | — | v1.5 only: disable side-chain |
| `--enable_conf_head` | v1.0 opt-in | v1.0 opt-in | v1.5 enables by default |
| `--disable_conf_head` | — | — | v1.5 only: disable confidence |

## 11. Troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| `KeyError` / wrong chain on load | PDB chain IDs are not `H` / `L` / `A` | Remap in the prepare script (see Nb61 example) |
| All FR positions get masked too | put FR sites into `*_CDR_masked.fasta` | Re-split using the IMGT-based splitter; FR must go to the FR FASTA |
| Position 100 / 108 also gets X | Fixed mutations were not excluded from the mask | Add them to the `fixed_positions` set before masking |
| OOM on large antigen | full antigen is too long | Add `--max_antigen_size 384`; also try `--precision bf16` |
| OOM with v1.5 ESM-3B | ESM-3B is large (3B params) | Use `--precision bf16` or `--chunk_size 32` |
| Process restarts redo finished tasks | `--output` was changed mid-run | Keep `--output` stable; `os.path.exists` skipping relies on it |
| FR track outputs only FASTA | Expected behavior unless `--no_pdb` is removed | Drop `--no_pdb` if you also want PDB |
| No `*_conf.json` output | ConfidenceHead not enabled | Use `--version v1.5` (default on) or `--enable_conf_head` (v1.0) |

## 12. Output Format Reference

### CDR-track FASTA (one file per (position × sample))

```
>H
EVQLLESGGGLVQPGGSLRLSCAASGFTFHXXXXXXSWVRQAPGKGLEWVSAIXXXXXXXXXXDXXXXXFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKRHXXXXXXXTXXDYWGQGTLVTVSS
>L
DIQMTQSPSTLSASVGDRVTITCRA...
>A
KITSAFKY...
```

Filename pattern: `<chain>_<pos>_<i*num_samples + j>.pdb` (and matching `.fasta`). Each file scans **one** masked position; the others are filled from `--fasta_origin`.

### `dedup_diff_freq.csv` columns

- `sequence` – unique designed sequence
- `count`    – occurrence after dedup
- `Frequency`– `count / total_samples`
- one column per masked position with the proposed amino acid

Sort by `Frequency` descending → top rows are the model's recommendations.
