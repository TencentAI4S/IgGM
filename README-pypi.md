# IgGM

IgGM is a generative foundation model for antibody sequence and structure co-design. Given a framework sequence and an antigen structure, it supports:

- **De novo design** — generate antibody or nanobody CDRs against a target epitope
- **Affinity maturation** — redesign CDRs while preserving binding
- **Inverse design** — design sequences for a given backbone structure
- **Structure prediction** — predict antibody–antigen complex structures from sequences
- **Humanization** — redesign framework regions

## Installation

```shell
pip install IgGM
```

This installs the `IgGM` Python package and the `iggm`, `iggm-expand-cdr`, and `iggm-epitope-convert` commands.

- Python >= 3.9
- Pretrained weights are downloaded automatically from HuggingFace on first use

For a CUDA build of PyTorch, install the matching `torch` wheel first:

```shell
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install IgGM
```

PyRosetta (for `--relax`), `logomaker`, and `abnumber` are optional. Installation notes are available at
https://github.com/TencentAI4S/IgGM#getting-started.

## Quick start

Command-line interface:

```shell
iggm --help
iggm design --help
```

Available subcommands: `design`, `denovo`, `seq2str`, `inverse_design`, `fr_design`, `affinity_maturation`.

Python API:

```python
from IgGM import AbDesigner
```

Full input formats, design examples, and model-version details are documented in the repository:
https://github.com/TencentAI4S/IgGM.

## Links

- Homepage: https://iggm.rubo.wang
- Source code: https://github.com/TencentAI4S/IgGM
- Issues: https://github.com/TencentAI4S/IgGM/issues
- ICLR 2025 paper: https://openreview.net/forum?id=zmmfsJpYcq
- bioRxiv paper: https://www.biorxiv.org/content/10.1101/2025.09.12.675771

## Citation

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

## License

MIT License. See https://github.com/TencentAI4S/IgGM/blob/master/LICENSE.

Contact: wangrubo@hotmail.com, wufandi@outlook.com