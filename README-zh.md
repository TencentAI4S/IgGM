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

[English](./README.md) | 简体中文

## 更新消息

* **2026-12-11**: IgGM v1.5 已发布到 [PyPI](https://pypi.org/project/IgGM/)，可直接 `pip install IgGM`。
* **2025-08-22**: IgGM 在 [AIntibody: an experimentally validated in silico antibody discovery design challenge](https://www.nature.com/articles/s41587-024-02469-9) 比赛中获得前三名。
* **2025-08-21**: IgGM 扩展为抗体设计生成式基础模型，支持全新抗体设计、亲和力熟化、逆向设计、结构预测及人源化。
* **2025-01-15**: IgGM 被 ICLR 2025 收录，论文标题为 "IgGM: A Generative Model for Functional Antibody and Nanobody Design"。

## 简介

本仓库提供以下两篇论文的实现：

ICLR 2025 论文 **"IgGM: A Generative Model for Functional Antibody and Nanobody Design"** 提出了 IgGM，该模型能够根据框架区序列设计 CDR 序列和整体抗体结构，并支持针对特定表位的抗体设计。

**"A Generative Foundation Model for Antibody Design"** 进一步将 IgGM 扩展为通用基础模型，支持全新抗体设计、亲和力熟化、逆向设计、结构预测及人源化等多种任务。

## 模型版本

IgGM 支持两个模型版本：

| 特性 | v1.0 | v1.5 |
|------|------|------|
| PLM 骨架 | ESM-PPI | ESM-3B (或 PPI) |
| 侧链预测 | 可选 (`--enable_sidechain`) | 默认启用 |
| 置信度指标 (pLDDT/ipTM/pTM) | 可选 (`--enable_conf_head`) | 默认启用 |
| 权重格式 | 普通 state dict (`.pth`) | 封装式权重 (`.ckpt`) |
| 任务特定权重 | 是 | 统一权重 |

## 开始使用

### 1. 克隆仓库

```shell
git clone https://github.com/TencentAI4S/IgGM.git
cd IgGM
```

### 2. 安装

#### 方式 A：从 PyPI 安装（推荐）

使用此方式无需克隆仓库。

```shell
pip install IgGM
```

安装后可使用 `IgGM` Python 包及 `iggm`、`iggm-expand-cdr`、`iggm-epitope-convert` 命令，模型权重首次运行时自动下载。如需 CUDA 版 PyTorch，请先从对应 PyTorch 源安装匹配的 `torch`，再执行 `pip install IgGM`。

#### 方式 B：从源码安装（conda）

```shell
conda env create -n IgGM -f environment.yaml
conda activate IgGM
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.0.1+cu117.html
```

**可选依赖：**

用于亲和力熟化结果可视化：
```shell
pip install logomaker
conda install -y -c bioconda abnumber
```

用于结构弛豫 (PyRosetta)：
```shell
pip install https://west.rosettacommons.org/pyrosetta/release/release/PyRosetta4.Release.python311.ubuntu.wheel/pyrosetta-0-cp311-cp311-linux_x86_64.whl
```

### 3. 下载模型（可选）

首次运行时预训练权重将从 HuggingFace 自动下载。也可以手动下载到 `./checkpoints` 文件夹：

- [HuggingFace](https://huggingface.co/Wolkenwandler/IgGM)

## 输入格式

准备一个 FASTA 文件和一个 PDB 文件。FASTA 文件结构如下（参考 `examples` 文件夹）：

```
>H  # 重链
VQLVESGGGLVQPGGSLRLSCAASXXXXXXXYMNWVRQAPGKGLEWVSVVXXXXXTFYTDSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCARXXXXXXXXXXXXXXWGQGTMVTVSS
>L  # 轻链
DIQMTQSPSSLSASVGDRVSITCXXXXXXXXXXXWYQQKPGKAPKLLISXXXXXXXGVPSRFSGSGSGTDFTLTITSLQPEDFATYYCXXXXXXXXXXXFGGGTKVEIK
>A  # 抗原（需与 PDB 文件中链 ID 一致）
NLCPFDEVFNATRFASVYAWNRKRISNCVADYSVLYNFAPFFAFKCYGVSPTKLNDLCFTNVYADSFVIRGNEVSQIAPGQTGNIADYNYKLPDDFTGCVIAWNSNKLDSKVGGNYNYRYRLFRKSNLKPFERDISTEIYQAGNKPCNGVAGVNCYFPLQSYGFRPTYGVGHQPYRVVVLSFELLHAPATVCGP
```

- `X` 表示需要设计的区域。
- 使用 `--cal_epitope` 从已知复合物结构计算表位：

```shell
python design.py --fasta examples/fasta.files.native/8iv5_A_B_G.fasta --antigen examples/pdb.files.native/8iv5_A_B_G.pdb --cal_epitope
```

输出的表位格式为（序号从 1 开始）：`7 8 9 10 11 12 13 14 108 109 110 111 112 113 114 115 116 118 167`

### 输入准备工具

**生成设计用 FASTA 文件：** 将指定 CDR 区域替换为 `X`，用于设计任务。

```shell
# 仅遮蔽 CDR H3
python scripts/gen_design_fasta.py \
    --pid_fpath /data/dataset/prot_ids.txt \
    --fas_dpath /data/dataset/fasta.files \
    --design_dpath /data/dataset/fasta.files.design \
    --mask_region cdrh3

# 遮蔽所有重链 CDR
python scripts/gen_design_fasta.py \
    --pid_fpath /data/dataset/prot_ids.txt \
    --fas_dpath /data/dataset/fasta.files \
    --design_dpath /data/dataset/fasta.files.design \
    --mask_region cdrh

# 遮蔽全部 CDR（重链 + 轻链）
python scripts/gen_design_fasta.py \
    --pid_fpath /data/dataset/prot_ids.txt \
    --fas_dpath /data/dataset/fasta.files \
    --design_dpath /data/dataset/fasta.files.design \
    --mask_region cdr
```

支持的遮蔽区域：`cdrh1`、`cdrh2`、`cdrh3`、`cdrl1`、`cdrl2`、`cdrl3`、`cdrh`、`cdrl`、`cdr`、`cdr1`、`cdr2`、`cdr3`（纳米抗体）。

**生成链间特征文件：** 预先计算表位/PPI 接触特征，供推理使用。

```shell
# 生成表位特征（仅抗原侧）
python scripts/gen_icf_feat.py \
    --pid_fpath /data/dataset/prot_ids.txt \
    --fas_dpath /data/dataset/fasta.files \
    --pdb_dpath /data/dataset/pdb.files.native \
    --icf_dpath /data/dataset/icf.files.epitope \
    --icf_type epitope

# 生成 PPI 特征（抗体和抗原双面）
python scripts/gen_icf_feat.py \
    --pid_fpath /data/dataset/prot_ids.txt \
    --fas_dpath /data/dataset/fasta.files \
    --pdb_dpath /data/dataset/pdb.files.native \
    --icf_dpath /data/dataset/icf.files.ppi \
    --icf_type ppi
```

**生成批量 JSON 文件：** 从数据集目录构建批量预测 JSON。

```shell
# 结构预测任务（seq2str），自动计算表位
python scripts/gen_batch_json.py \
    --dataset_dir /data/dataset \
    --task seq2str \
    --calc_epitope \
    --output batch_seq2str.json

# 序列设计任务，遮蔽 CDR H3
python scripts/gen_batch_json.py \
    --dataset_dir /data/dataset \
    --task design \
    --cdr_type h_cdr3 \
    --calc_epitope \
    --output batch_design_h_cdr3.json
```

## 示例

一个由 Luis 维护的 Colab 版本可在 [Colab-IgGM](https://github.com/Lefrunila/Colab-IgGM) 找到，感谢 Luis 的贡献！

**常用选项：**
- `--relax` / `-r`：使用 PyRosetta 对输出结构进行弛豫（同时添加侧链原子）。
- `--max_antigen_size 384` / `-mas 384`：将抗原截断至 384 个残基以减少内存占用。
- `--version v1.5`：使用 v1.5 模型（ESM-3B，默认启用侧链预测和置信度评估）。
- `--num_samples 10` / `-ns 10`：每个输入生成多个样本。

---

### 示例一：结构预测

预测抗体/纳米抗体复合物结构。当 PDB 包含复合物结构时，表位信息会自动计算。

添加 `--version v1.5` 以使用 v1.5 模型（ESM-3B，默认启用侧链预测和置信度评估）。

```shell
# 抗体
python design.py --fasta examples/fasta.files.native/8iv5_A_B_G.fasta \
    --antigen examples/pdb.files.native/8iv5_A_B_G.pdb \
    --epitope 7 8 9 10 11 12 13 14 108 109 110 111 112 113 114 115 116 118 167 157 158 160 161 162 163 164

# 纳米抗体
python design.py --fasta examples/fasta.files.native/8q94_C_NA_A.fasta \
    --antigen examples/pdb.files.native/8q94_C_NA_A.pdb \
    --epitope 109 110 111 112 113 114 115 116 117 120 121 140 141 148 149 150 151 152 153 154 155 156 157 158 159 160 161 162 163 165 166 167
```

### 示例二：逆向设计

给定复合物结构，设计对应序列。

添加 `--version v1.5` 以使用 v1.5 模型（ESM-3B，默认启用侧链预测和置信度评估）。

```shell
# 抗体
python design.py --fasta examples/fasta.files.design/8hpu_M_N_A/8hpu_M_N_A_CDR_H3.fasta \
    --antigen examples/pdb.files.native/8hpu_M_N_A.pdb \
    --epitope 7 8 9 10 11 12 13 14 108 109 110 111 112 113 114 115 116 118 167 157 158 160 161 162 163 164 \
    --run_task inverse_design

# 纳米抗体
python design.py --fasta examples/fasta.files.design/8q95_B_NA_A/8q95_B_NA_A_CDR_H3.fasta \
    --antigen examples/pdb.files.native/8q95_B_NA_A.pdb \
    --epitope 109 110 111 112 113 114 115 116 117 120 121 140 141 148 149 150 151 152 153 154 155 156 157 158 159 160 161 162 163 165 166 167 \
    --run_task inverse_design
```

### 示例三：框架区序列重新设计（人源化）

IgGM 支持两种人源化工作流：

#### v1.5 SDEdit 人源化（推荐）

专用脚本 `scripts/run_humanization_v15.py` 使用 SDEdit 采样配合 v1.5 模型。它从人源化模板（嵌合序列）出发，通过可控的回溯突变对框架区进行局部优化。默认输出全原子侧链 PDB 和置信度指标（pLDDT/ipTM/pTM）。

**直接嵌合模式** — 提供预构建的嵌合 FASTA（人源 FR + 鼠源 CDR）：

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

**BioPhi 管线模式** — 提供原始序列和 BioPhi 人源化 FASTA，自动构建嵌合序列：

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

关键参数：
- `--noise_strength`：SDEdit 噪声强度（0.1–0.3 保守，0.3–0.5 中等，0.5+ 激进）
- `--num_samples`：生成候选数量（默认 4）
- `--steps`：去噪步数（默认 50）
- `--backbone_only`：仅输出主链原子（默认输出全原子侧链 PDB）

每个样本输出文件：`humanized_{i}.fasta`、`humanized_{i}.pdb`、`humanized_{i}_conf.json`

#### v1.0 / v1.5 FR 设计

原有的 `fr_design` 任务通过 `design.py` 对 X 标记的框架区进行设计：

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

完整流程请参考 `examples/humanization` 文件夹，包含小鼠抗体序列和 BioPhi 人源化中间产物。

### 示例四：亲和力熟化

生成序列变体以改善结合亲和力。

添加 `--version v1.5` 以使用 v1.5 模型（ESM-3B，默认启用侧链预测和置信度评估）。

```shell
# 抗体
python design.py --fasta examples/fasta.files.design/8hpu_M_N_A/8hpu_M_N_A_CDR_H3.fasta \
    --antigen examples/pdb.files.native/8hpu_M_N_A.pdb \
    --fasta_origin examples/fasta.files.native/8hpu_M_N_A.fasta \
    --run_task affinity_maturation --num_samples 100

# 纳米抗体
python design.py --fasta examples/fasta.files.design/8q95_B_NA_A/8q95_B_NA_A_CDR_3.fasta \
    --antigen examples/pdb.files.native/8q95_B_NA_A.pdb \
    --fasta_origin examples/fasta.files.native/8q95_B_NA_A.fasta \
    --run_task affinity_maturation --num_samples 100
```

多 GPU 并行执行：
```shell
bash scripts/multi_runs.sh
```

使用提供的 notebook 分析结果：
```shell
scripts/Merge_output.ipynb
```

输出结构：
```
outputs/maturation/results/8hpu_M_N_A/
├── dup/                        # 重复序列氨基酸分布
│   ├── logo.png
│   └── stacked_bar_chart.png
├── original/                   # 原始序列氨基酸分布
│   ├── logo.png
│   └── stacked_bar_chart.png
├── dedup.csv                   # 去重序列统计
├── dedup_diff_freq.csv         # 去重序列统计（含生成频率）
└── dup.csv                     # 重复序列统计
```

### 示例五：CDR H3 设计

设计 CDR H3 区域并预测完整复合物结构。

添加 `--version v1.5` 以使用 v1.5 模型（ESM-3B，默认启用侧链预测和置信度评估）。

```shell
# 抗体
python design.py --fasta examples/fasta.files.design/8hpu_M_N_A/8hpu_M_N_A_CDR_H3.fasta \
    --antigen examples/pdb.files.native/8hpu_M_N_A.pdb

# 纳米抗体
python design.py --fasta examples/fasta.files.design/8q95_B_NA_A/C8q95_B_NA_A_DR_3.fasta \
    --antigen examples/pdb.files.native/8q95_B_NA_A.pdb
```

### 示例六：全 CDR 设计

设计所有 CDR 环并预测完整复合物结构。

添加 `--version v1.5` 以使用 v1.5 模型（ESM-3B，默认启用侧链预测和置信度评估）。

```shell
# 抗体
python design.py --fasta examples/fasta.files.design/8hpu_M_N_A/8hpu_M_N_A_CDR_All.fasta \
    --antigen examples/pdb.files.native/8hpu_M_N_A.pdb

# 纳米抗体
python design.py --fasta examples/fasta.files.design/8q95_B_NA_A/8q95_B_NA_A_CDR_All.fasta \
    --antigen examples/pdb.files.native/8q95_B_NA_A.pdb
```

### 示例七：针对新表位设计（无需复合物结构）

无需完整复合物结构，针对特定表位设计抗体。

添加 `--version v1.5` 以使用 v1.5 模型（ESM-3B，默认启用侧链预测和置信度评估）。

```shell
# 抗体
python design.py --fasta examples/fasta.files.design/8hpu_M_N_A/8hpu_M_N_A_CDR_All.fasta \
    --antigen examples/pdb.files.native/8hpu_M_N_A.pdb \
    --epitope 7 8 9 10 11 12 13 14 108 109 110 111 112 113 114 115 116 118 167 157 158 160 161 162 163 164

# 纳米抗体
python design.py --fasta examples/fasta.files.design/8q95_B_NA_A/8q95_B_NA_A_CDR_All.fasta \
    --antigen examples/pdb.files.native/8q95_B_NA_A.pdb \
    --epitope 109 110 111 112 113 114 115 116 117 120 121 140 141 148 149 150 151 152 153 154 155 156 157 158 159 160 161 162 163 165 166 167
```

### 示例八：JSON 批量输入

通过 JSON 配置文件运行批量设计/推理。每个条目可指定 `version` 字段选择 v1.0 或 v1.5。

```shell
python design.py --json batch_input.json --output ./outputs
```

JSON 格式支持多个条目，每个条目可单独指定任务、版本及其他参数。批量模式支持多 GPU 工作分片：

```shell
python design.py --json batch_input.json --num_workers 4 --worker_id 0
```

### 示例九：合并抗原链

将多条抗原链合并为一条链：

```shell
python scripts/merge_chains.py --antigen examples/pdb.files.native/8ucd.pdb --output ./outputs --merge_ids A_B_C
```

## 任务类型参考

| 任务 | `--run_task` / `--task` | 说明 |
|------|------------------------|------|
| 设计 | `design` | 协同设计 CDR 序列与复合物结构 |
| 逆向设计 | `inverse_design` | 给定已知复合物结构，设计对应序列 |
| FR 设计 | `fr_design` | 重新设计框架区域（如人源化） |
| 人源化 (v1.5) | `scripts/run_humanization_v15.py` | SDEdit 人源化，支持 BioPhi 管线 |
| 亲和力熟化 | `affinity_maturation` | 生成序列变体以改善结合力 |
| 序列→结构 | `seq2str` | 仅根据序列预测结构 |

## 许可证

我们的模型和代码在 MIT 许可下发布，可自由用于学术和商业目的。

如有任何问题，请联系 IgGM 团队：wangrubo@hotmail.com, wufandi@outlook.com。

## 引用 IgGM

如果您在研究中使用了 IgGM，请引用我们的工作。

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
