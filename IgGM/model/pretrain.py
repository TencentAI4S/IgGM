# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""Pretrained model weight loading utilities.

Weights are resolved from the local `checkpoints/` directory under the repo
root. If a checkpoint is missing locally, it is downloaded from the HuggingFace
Hub. When huggingface.co is unreachable, the download automatically falls back
to the mirror site https://hf-mirror.com. Set the ``HF_ENDPOINT`` environment
variable to force a specific endpoint.
"""
import logging
import os
from pathlib import Path

# HuggingFace repository hosting the IgGM checkpoints
REPO_ID = "Wolkenwandler/IgGM"

# Official endpoint and the mirror used when the official one is unreachable
_HF_DEFAULT_ENDPOINT = "https://huggingface.co"
_HF_MIRROR_ENDPOINT = "https://hf-mirror.com"

# Map model_name -> local filename
_MODEL_FILE_MAP = {
    "esm_ppi_650m_ab":               "esm_ppi_650m_ab.pth",
    "antibody_design_trunk":         "antibody_design_trunk.pth",
    "antibody_inverse_design_trunk": "antibody_inverse_design_trunk.pth",
    "antibody_fr_design_trunk":      "antibody_fr_design_trunk.pth",
    "igso3_buffer":                  "igso3_buffer.pth",
    "esm2_t36_3B_UR50D":             "esm2_t36_3B_UR50D.pt",
    "IgGM-v1.5":                     "IgGM-v1.5.ckpt",
}

# Repo root for checkpoint resolution (cached on first access)
_repo_root = None


def _get_repo_root():
    """Get the IgGM repository root directory."""
    global _repo_root
    if _repo_root is None:
        _repo_root = Path(__file__).resolve().parents[2]
    return _repo_root


def load_weights(version="v1.0", task="design",
                 ckpt_path=None, plm_path=None, igso3_buffer_path=None,
                 use_ppi_pt=False):
    """Load all pretrained weights for the specified version and task.

    Args:
        version: model version, "v1.5" or "v1.0" (default).
        task: task type for v1.0.
        ckpt_path: override design checkpoint path.
        plm_path: override PLM path.
        igso3_buffer_path: override IGSO3 buffer path ("none" to disable).
        use_ppi_pt: use PPI PLM instead of ESM for v1.5.

    Returns:
        dict with keys: plm_type, plm_path, design_path, buffer_path
    """
    # IGSO3 buffer
    if igso3_buffer_path is not None:
        if igso3_buffer_path.lower() == 'none':
            buffer_path = None
        else:
            buffer_path = igso3_buffer_path
    else:
        buffer_path = load_model_local("igso3_buffer")

    if version == "v1.5":
        logging.info("Loading IgGM v1.5 (ESM-3B + unified checkpoint)")
        design_path = ckpt_path if ckpt_path else load_model_local("IgGM-v1.5")

        if use_ppi_pt:
            plm_type = "ppi"
            resolved_plm_path = plm_path if plm_path else load_model_local("esm_ppi_650m_ab")
        else:
            plm_type = "esm"
            resolved_plm_path = plm_path if plm_path else load_model_local("esm2_t36_3B_UR50D")

        return {
            "plm_type": plm_type,
            "plm_path": resolved_plm_path,
            "design_path": design_path,
            "buffer_path": buffer_path,
        }
    else:
        logging.info("Loading IgGM v1.0 (ESM-PPI + task-specific checkpoint)")
        design_path = ckpt_path if ckpt_path else antibody_design_trunk(task)
        resolved_plm_path = plm_path if plm_path else load_model_local("esm_ppi_650m_ab")
        return {
            "plm_type": "ppi",
            "plm_path": resolved_plm_path,
            "design_path": design_path,
            "buffer_path": buffer_path,
        }


def esm_ppi_650m_ab():
    """Load ESM-PPI-650M-AB pretrained weights from local checkpoints."""
    logging.info("Loading ESM PPI 650m AB model")
    return load_model_local("esm_ppi_650m_ab")


def esm_3b():
    """Load ESM-3B (esm2_t36_3B_UR50D) pretrained weights from local checkpoints."""
    logging.info("Loading ESM-3B model")
    return load_model_local("esm2_t36_3B_UR50D")


def antibody_design_trunk(task="design"):
    """Load task-specific trunk checkpoint (v1.0 only)."""
    logging.info("Loading Antibody Design Model (task=%s)", task)
    if task == "design" or task == "affinity_maturation":
        return load_model_local("antibody_design_trunk")
    elif task == "inverse_design":
        return load_model_local("antibody_inverse_design_trunk")
    elif task == "fr_design":
        return load_model_local("antibody_fr_design_trunk")
    else:
        raise ValueError(
            f"Unknown task: {task}. "
            "Supported: 'design', 'inverse_design', 'fr_design', 'affinity_maturation'."
        )


def IGSO3Buffer_trunk():
    """Load IGSO3Buffer for accelerating SO3 operations."""
    logging.info("Loading IGSO3Buffer")
    return load_model_local("igso3_buffer")


def _download_from_hub(filename, local_dir):
    """Download a checkpoint from the HuggingFace Hub with mirror fallback.

    Tries the official endpoint first (or ``HF_ENDPOINT`` if set). If that
    endpoint cannot be reached, it retries against the mirror site
    https://hf-mirror.com.

    Args:
        filename: file name within the HuggingFace repo.
        local_dir: directory to download into.

    Returns:
        Path to the downloaded file.
    """
    from huggingface_hub import hf_hub_download

    # An explicit HF_ENDPOINT override takes priority; otherwise try the
    # official endpoint first and the mirror as a fallback.
    env_endpoint = os.environ.get("HF_ENDPOINT")
    if env_endpoint:
        endpoints = [env_endpoint]
        if env_endpoint.rstrip("/") != _HF_MIRROR_ENDPOINT:
            endpoints.append(_HF_MIRROR_ENDPOINT)
    else:
        endpoints = [_HF_DEFAULT_ENDPOINT, _HF_MIRROR_ENDPOINT]

    last_err = None
    for endpoint in endpoints:
        try:
            logging.info("Downloading %s from %s", filename, endpoint)
            return hf_hub_download(
                repo_id=REPO_ID,
                filename=filename,
                local_dir=local_dir,
                endpoint=endpoint,
            )
        except Exception as err:  # network unreachable -> try the next endpoint
            last_err = err
            logging.warning("Download of %s from %s failed: %s",
                            filename, endpoint, err)

    raise RuntimeError(
        f"Failed to download '{filename}' from any endpoint "
        f"({', '.join(endpoints)}). Last error: {last_err}"
    )


def load_model_local(model_name):
    """Resolve a model checkpoint, downloading it if necessary.

    Looks for the file in `<repo_root>/checkpoints/`. If it is not present
    locally, it is downloaded from the HuggingFace Hub (falling back to the
    https://hf-mirror.com mirror when huggingface.co is unreachable).

    Args:
        model_name: key in _MODEL_FILE_MAP

    Returns:
        local_path: absolute path to the checkpoint file
    """
    if model_name not in _MODEL_FILE_MAP:
        raise ValueError(
            f"Unknown model: {model_name}. Available: {list(_MODEL_FILE_MAP.keys())}"
        )

    filename = _MODEL_FILE_MAP[model_name]
    repo_root = _get_repo_root()
    checkpoints_dir = repo_root / 'checkpoints'
    local_path = str(checkpoints_dir / filename)

    if os.path.exists(local_path):
        logging.info("Using local checkpoint: %s", local_path)
        return local_path

    # Not cached locally: download from the HuggingFace Hub.
    logging.info("Local checkpoint not found, downloading from HuggingFace: %s",
                 filename)
    os.makedirs(str(checkpoints_dir), exist_ok=True)
    downloaded_path = _download_from_hub(filename, str(checkpoints_dir))

    # hf_hub_download may place the file under a different path; normalize it
    # to our expected local naming convention.
    if (os.path.abspath(downloaded_path) != os.path.abspath(local_path)
            and not os.path.exists(local_path)):
        os.rename(downloaded_path, local_path)

    return local_path


# Keep backward-compatible alias
load_model_hub = load_model_local