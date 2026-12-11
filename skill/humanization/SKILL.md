---
name: humanization
description: Use IgGM v1.5 to perform antibody humanization (人源化). Trigger this skill when the user wants to humanize a mouse/camelid antibody, reduce immunogenicity by grafting CDRs onto human frameworks, perform back-mutation optimization on humanized sequences, or run BioPhi + IgGM combined humanization pipelines. This skill covers the full workflow: preparing chimeric sequences (human FR + mouse CDR), running SDEdit-based optimization with `scripts/run_humanization_v15.py` or `design.py --run_task fr_design`, and analyzing the resulting humanized candidates. Trigger whenever the user mentions "humanization", "人源化", "CDR grafting", "framework humanization", "back-mutation", "BioPhi", or wants to reduce immunogenicity of an antibody.
---

# Antibody Humanization with IgGM v1.5

Humanize mouse/camelid antibodies by grafting CDRs onto human framework templates and optimizing the framework regions using IgGM v1.5's SDEdit-based generative model.

> **Requires IgGM v1.5.** Humanization uses the ESM-3B PLM, unified checkpoint (`IgGM-v1.5.ckpt`), and the `HumanizationDesigner` class with SDEdit sampling. The v1.0 model does not support this workflow.

---

## 0. Two Approaches to Humanization

IgGM provides two complementary approaches:

| Approach | Script | Model | Use case |
|----------|--------|-------|----------|
| **FR Design** (simple) | `design.py --run_task fr_design --version v1.5` | Standard AbDesigner | Redesign FR regions marked with `X` in FASTA |
| **SDEdit Humanization** (advanced) | `scripts/run_humanization_v15.py` | HumanizationDesigner | Template-guided optimization with controllable noise strength |

**When to use which:**
- Use **FR Design** for straightforward FR redesign where you already have a masked FASTA with `X` at positions to optimize.
- Use **SDEdit Humanization** when you want fine-grained control over back-mutation magnitude (noise strength), or when starting from a BioPhi humanization result that needs further optimization.

---

## 1. Inputs

| Input | Description |
|-------|-------------|
| Origin antibody FASTA | Mouse/camelid antibody sequences (H + optional L + antigen A) |
| Antigen PDB | Structure of the target antigen |
| BioPhi FASTA (optional) | BioPhi-humanized sequences (human FR + mouse CDR) |
| Chimeric FASTA (alternative) | Pre-built chimera with human FR + mouse CDR, FR positions marked with `X` |

### Chain ID convention

| Chain ID | Meaning |
|----------|---------|
| `H` | Heavy chain |
| `L` | Light chain (antibody only, absent for nanobodies) |
| `A` (or antigen chain ID matching PDB) | Antigen |

---

## 2. Workflow Overview

```
┌─────────────────────────────┐
│ Mouse antibody (origin)     │
│ + Antigen PDB               │
└──────────┬──────────────────┘
           │
           ▼
┌─────────────────────────────┐    Option A: BioPhi pipeline
│ BioPhi humanization         │    (external tool, web or CLI)
│ → human FR + mouse CDR      │
└──────────┬──────────────────┘
           │
           ▼
┌─────────────────────────────┐    Auto-build chimera:
│ Build chimeric sequence     │    FR from BioPhi, CDR from origin
│ Build pmsk (FR diff mask)   │    pmsk = FR positions differing from origin
└──────────┬──────────────────┘
           │
           ▼
┌─────────────────────────────┐    SDEdit sampling:
│ IgGM v1.5 HumanizationDesigner │  noise_strength controls back-mutation magnitude
│ SDEdit: noise → denoise     │    Low noise (0.1-0.3) = conservative
│ on FR positions only        │    High noise (0.5-0.8) = aggressive
└──────────┬──────────────────┘
           │
           ▼
┌─────────────────────────────┐
│ Humanized candidates        │    Multiple candidates with confidence scores
│ (FASTA + PDB + conf JSON)   │    Ranked by ranking_confidence
└─────────────────────────────┘
```

---

## 3. Approach A: SDEdit Humanization (Recommended)

### 3.1 Direct Chimera Mode

If you already have a chimeric FASTA (human FR + mouse CDR, with `X` at FR positions to optimize):

```bash
PYTHONPATH=. python scripts/run_humanization_v15.py \
    --fasta examples/humanization/fasta.files.design.heavy_fr1/1vfb_B_A_C.fasta \
    --antigen examples/humanization/pdb.files.native/1vfb_B_A_C.pdb \
    --ckpt_path checkpoints/IgGM-v1.5.ckpt \
    --plm_path checkpoints/esm2_t36_3B_UR50D.pt \
    --igso3_buffer_path checkpoints/igso3_buffer.pth \
    --output outputs/humanized \
    --num_samples 4 \
    --steps 50 \
    --noise_strength 0.3
```

### 3.2 BioPhi Pipeline Mode

If you have the original mouse antibody and a BioPhi-humanized result:

```bash
PYTHONPATH=. python scripts/run_humanization_v15.py \
    --origin_fasta examples/humanization/fasta.files/1vfb_B_A_C.fasta \
    --biophi_fasta examples/humanization/fasta.files.biophi/1vfb_B_A_C.fasta \
    --save_chimeric_fasta outputs/chimeric.fasta \
    --antigen examples/humanization/pdb.files.native/1vfb_B_A_C.pdb \
    --ckpt_path checkpoints/IgGM-v1.5.ckpt \
    --plm_path checkpoints/esm2_t36_3B_UR50D.pt \
    --igso3_buffer_path checkpoints/igso3_buffer.pth \
    --output outputs/humanized \
    --num_samples 4 \
    --steps 50 \
    --noise_strength 0.3
```

In BioPhi mode, the script automatically:
1. Parses origin and BioPhi FASTA files
2. Builds chimera: FR residues from BioPhi, CDR residues from origin (using IMGT boundaries)
3. Computes `pmsk_vec`: marks FR positions that differ between origin and chimera
4. Computes `fr_diff_mask`: marks positions where chimera differs from BioPhi
5. Runs SDEdit humanization on the chimeric sequence

### 3.3 Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--noise_strength` | 0.3 | SDEdit noise level [0.0, 1.0]. Lower = more conservative (fewer back-mutations), higher = more aggressive |
| `--num_samples` | 4 | Number of humanized candidates to generate |
| `--steps` | 50 | Number of denoising steps |
| `--max_antigen_len` | 384 | Max antigen length (crops center if exceeded) |
| `--precision` | fp32 | Model precision (`fp32`, `fp16`, `bf16`) |
| `--backbone_only` | false | Output backbone atoms only |
| `--no_pdb` | false | Skip PDB output |
| `--disable_conf_head` | false | Disable ConfidenceHead metrics |
| `--chunk_size` | None | Evoformer chunk size for memory-limited inference |

### 3.4 Noise Strength Guidelines

| Noise strength | Behavior | Use case |
|----------------|----------|----------|
| 0.1 – 0.2 | Very conservative, minimal changes | When BioPhi result is already good, just need minor refinement |
| 0.3 (default) | Moderate, balanced back-mutations | Standard humanization optimization |
| 0.5 – 0.7 | Aggressive, more back-mutations | When significant structural rescue is needed |
| 0.8 – 1.0 | Very aggressive, near full redesign | Rarely used; approaches de novo FR design |

---

## 4. Approach B: FR Design via `design.py`

For simpler cases where you just want to redesign specific FR positions:

```bash
iggm fr_design \
    -f examples/humanization/fasta.files.design.heavy_fr1/1vfb_B_A_C.fasta \
    -ag examples/humanization/pdb.files.native/1vfb_B_A_C.pdb \
    --version v1.5 \
    --num_samples 4 \
    --output outputs/humanized_fr
```

This uses the standard `AbDesigner` with `fr_design` task. The FASTA should have `X` at the FR positions to redesign. v1.5 adds:
- Side-chain prediction (enabled by default)
- ConfidenceHead metrics (pLDDT, ipTM, ranking_confidence)
- ESM-3B PLM for better sequence representations

To disable v1.5 defaults:
```bash
--disable_sidechain    # skip side-chain torsion prediction
--disable_conf_head    # skip confidence metrics
```

---

## 5. Preparing Input Files

### 5.1 Obtaining BioPhi Humanization

Use [BioPhi](https://biophi.dichlab.org/humanization/humanize/) (web interface or CLI) to get an initial humanization:

1. Submit your mouse antibody heavy and light chain sequences
2. Select humanization method (e.g., Sapiens)
3. Download the humanized sequences as FASTA

The BioPhi output serves as the human FR template. IgGM then optimizes it further by proposing back-mutations that restore structural integrity.

### 5.2 Building Masked FASTA for FR Design

The `examples/humanization/` directory contains pre-built examples with FR regions split by position:

```
examples/humanization/
├── fasta.files/                    # Original mouse antibody sequences
├── fasta.files.biophi/             # BioPhi humanization results
├── fasta.files.design.heavy_fr1/   # FR1 positions marked with X
├── fasta.files.design.heavy_fr2/   # FR2 positions marked with X
├── fasta.files.design.heavy_fr3/   # FR3 positions marked with X
├── fasta.files.design.heavy_fr4/   # FR4 positions marked with X
├── fasta.files.human/              # Human germline reference sequences
└── pdb.files.native/               # Antigen PDB structures
```

Example masked FASTA (`fasta.files.design.heavy_fr1/1vfb_B_A_C.fasta`):
```
>H
QVQLQESGPGLVXPSXXLSXTCTVSGFSLTGYGWGWIRQPPGKGLEWIGSIWGDGNTYYNPSLKSRVTISVDTSKNQFSLKLSSVTAADTAVYYCARERDYRLDYWGQGTLVTVSS
>L
DIQLTQSPSFLSASVGDRVTITCRASGNIHNYLAWYQQKPGKAPKLLIYYTTTLQSGVPSRFSGSGSGTEFTLTISSLQPEDFATYYCQHFWSTPRTFGGGTKVEIK
>A
KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL
```

Here `X` marks the FR1 positions to be redesigned. The light chain and antigen are kept intact.

### 5.3 IMGT FR/CDR Boundaries

The humanization pipeline uses IMGT numbering to partition FR and CDR regions:

| Region | Positions (IMGT) |
|--------|-------------------|
| FR1 | 1 – 26 |
| CDR1 | 27 – 38 |
| FR2 | 39 – 55 |
| CDR2 | 56 – 65 |
| FR3 | 66 – 104 |
| CDR3 | 105 – 117 |
| FR4 | 118 – end |

The `scripts/run_humanization_v15.py` BioPhi mode uses the `abnumber` package (IMGT scheme) to automatically determine these boundaries.

---

## 6. Output Format

### SDEdit Humanization Output

```
outputs/humanized/
├── humanized_0.pdb          # Candidate 0: predicted structure
├── humanized_0.fasta        # Candidate 0: humanized sequences
├── humanized_0_conf.json    # Candidate 0: confidence metrics
├── humanized_1.pdb          # Candidate 1
├── humanized_1.fasta
├── humanized_1_conf.json
├── ...
```

### Confidence Metrics (`*_conf.json`)

```json
{
  "plddt": 0.85,
  "ptm": 0.78,
  "iptm": 0.72,
  "plddt_binder": 0.88,
  "ranking_confidence": 0.76,
  "plddt_design": 0.82
}
```

| Metric | Description |
|--------|-------------|
| `ranking_confidence` | Overall quality score (0.8×ipTM + 0.1×pTM_binder + 0.1×pLDDT_binder) |
| `iptm` | Interface predicted TM-score (antibody-antigen interface quality) |
| `plddt_binder` | Mean pLDDT of antibody residues |
| `plddt_design` | Mean pLDDT of designed (FR) residues |

**Ranking candidates**: Sort by `ranking_confidence` descending. Higher values indicate better predicted binding and structural quality.

### FR Design Output (`design.py --run_task fr_design`)

```
outputs/humanized_fr/<name>/
├── <name>_seed-42_model_0.pdb
├── <name>_seed-42_model_0.fasta
├── <name>_seed-42_model_0_conf.json
├── <name>_ranking_scores.csv
```

---

## 7. Multi-Region Humanization Strategy

For comprehensive humanization, run FR design on each framework region separately:

```bash
# FR1
iggm fr_design -f examples/humanization/fasta.files.design.heavy_fr1/1vfb_B_A_C.fasta \
    -ag examples/humanization/pdb.files.native/1vfb_B_A_C.pdb \
    --version v1.5 --num_samples 4 --output outputs/humanized/fr1

# FR2
iggm fr_design -f examples/humanization/fasta.files.design.heavy_fr2/1vfb_B_A_C.fasta \
    -ag examples/humanization/pdb.files.native/1vfb_B_A_C.pdb \
    --version v1.5 --num_samples 4 --output outputs/humanized/fr2

# FR3
iggm fr_design -f examples/humanization/fasta.files.design.heavy_fr3/1vfb_B_A_C.fasta \
    -ag examples/humanization/pdb.files.native/1vfb_B_A_C.pdb \
    --version v1.5 --num_samples 4 --output outputs/humanized/fr3

# FR4
iggm fr_design -f examples/humanization/fasta.files.design.heavy_fr4/1vfb_B_A_C.fasta \
    -ag examples/humanization/pdb.files.native/1vfb_B_A_C.pdb \
    --version v1.5 --num_samples 4 --output outputs/humanized/fr4
```

Then combine the best mutations from each region into a final humanized sequence.

---

## 8. Available Example Targets

The `examples/humanization/` directory ships with 5 antibody-antigen complexes:

| PDB ID | Chains | Description |
|--------|--------|-------------|
| `1vfb_B_A_C` | H + L + A | Anti-lysozyme antibody |
| `4edx_H_L_V` | H + L + A | — |
| `4m7l_H_L_T` | H + L + A | — |
| `5f3b_A_B_C` | H + L + A | — |
| `8euq_I_H_G` | H + L + A | — |

Each target has:
- Original mouse sequences (`fasta.files/`)
- BioPhi humanization results (`fasta.files.biophi/`)
- FR-masked design inputs per region (`fasta.files.design.heavy_fr{1,2,3,4}/`)
- Human germline references (`fasta.files.human/`)
- Antigen PDB structures (`pdb.files.native/`)

---

## 9. Dependencies

The SDEdit humanization mode (`scripts/run_humanization_v15.py`) with BioPhi pipeline requires:

| Package | Purpose | Required for |
|---------|---------|--------------|
| `abnumber` | IMGT numbering & FR/CDR partitioning | BioPhi pipeline mode only |
| `torch` | Model inference | Always |
| `huggingface_hub` | Auto-download checkpoints | If checkpoints not pre-cached |

Install `abnumber`:
```bash
pip install abnumber
```

> **Note**: Direct chimera mode (`--fasta`) does NOT require `abnumber`. It uses `X` positions in the FASTA to determine the design mask.

---

## 10. Parameter Cheat-Sheet

### `scripts/run_humanization_v15.py`

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--fasta` | — | Chimeric FASTA (direct mode) |
| `--origin_fasta` | — | Origin mouse antibody FASTA (BioPhi mode) |
| `--biophi_fasta` | — | BioPhi humanization result (BioPhi mode) |
| `--save_chimeric_fasta` | — | Save auto-built chimeric FASTA |
| `--antigen` | required | Antigen PDB path |
| `--ckpt_path` | required | IgGM v1.5 checkpoint path |
| `--plm_path` | — | ESM-3B PLM path (auto-download if omitted) |
| `--igso3_buffer_path` | — | IGSO3 buffer path |
| `--output` | `outputs/humanized` | Output directory |
| `--num_samples` | 4 | Number of candidates |
| `--steps` | 50 | Denoising steps |
| `--noise_strength` | 0.3 | SDEdit noise [0.0, 1.0] |
| `--max_antigen_len` | 384 | Max antigen length |
| `--precision` | fp32 | `fp32` / `fp16` / `bf16` |
| `--backbone_only` | false | Backbone atoms only |
| `--no_pdb` | false | Skip PDB output |
| `--disable_conf_head` | false | Disable confidence metrics |
| `--chunk_size` | None | Memory chunk size |

### `iggm fr_design --version v1.5`

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--fasta` / `-f` | required | FR-masked FASTA (`X` at positions to redesign) |
| `--antigen` / `-ag` | required | Antigen PDB |
| `--version` | `v1.5` | Model version |
| `--num_samples` / `-ns` | 1 | Number of samples |
| `--steps` / `-s` | 10 | Sampling steps |
| `--output` / `-o` | `outputs` | Output directory |
| `--epitope` | required | Antigen residue indices (1-based) |
| `--backbone_only` | false | Backbone atoms only |
| `--no_pdb` | false | Skip PDB output |
| `--disable_sidechain` | false | Disable side-chain prediction |
| `--disable_conf_head` | false | Disable confidence metrics |

---

## 11. Troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| `RuntimeError: abnumber not found` | Missing dependency | `pip install abnumber`; or use direct mode (`--fasta`) |
| `Chain ID mismatch: origin != biophi` | FASTA headers differ | Ensure origin and BioPhi FASTA have same chain IDs (H, L, A) |
| `FR/CDR partition length mismatch` | Sequence length differs between origin and chimera | Check that BioPhi didn't insert/delete residues; use same-length sequences |
| OOM on large antigen | Antigen too long | Use `--max_antigen_len 256` or `--chunk_size 32` |
| All candidates identical | Noise too low | Increase `--noise_strength` (try 0.5) |
| Too many mutations | Noise too high | Decrease `--noise_strength` (try 0.1–0.2) |
| `v1.5 ConfidenceHead: no weights found` | Checkpoint missing conf_head | Use `--disable_conf_head` or ensure correct v1.5 checkpoint |

---

## 12. Related Skills

- For de novo antibody design (CDR from scratch), see [de-novo-design](/root/workspace/IgGM/skill/de-novo-design/SKILL.md).
- For optimizing binding affinity of an existing antibody, see [affinity-maturation](/root/workspace/IgGM/skill/affinity-maturation/SKILL.md).
