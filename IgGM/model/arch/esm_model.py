"""General ESM pre-trained language model (PLM) feature extractor.

Supports loading ESM-1b / ESM-1v / ESM-2 pre-trained weights and
extracting single features (sequence embeddings) and pair features (attention weights).

Difference from PPIModel:
  - PPIModel encodes antibody/antigen chains separately and builds cross-chain pair features
  - ESMModel concatenates all chains into a joint sequence, leveraging ESM-2 internal attention
    to naturally compute cross-chain pair features
  - ESMModel is simpler, suitable for non-antibody-antigen scenarios or larger ESM models (e.g. ESM-3B)
"""

import os
import re
import logging

import torch
import torch.nn as nn

from IgGM.model.arch.esm2 import ESM2, Alphabet


def _upgrade_state_dict(state_dict):
    """Remove encoder prefix from pre-trained weights."""
    prefixes = ['encoder.sentence_encoder.', 'encoder.']
    pattern = re.compile('^' + '|'.join(prefixes))
    return {pattern.sub('', name): param for name, param in state_dict.items()}


def restore_model(path):
    """Restore the pre-trained ESM language model.

    Loads the model via the built-in ESM2 class without depending on the external esm package.
    """
    name = os.path.basename(path).split('.')[0]
    if not name.startswith('esm'):
        raise ValueError(f'unrecognized pre-trained language model name: {name}')

    # Load pre-trained snapshot
    snapshot = torch.load(path, map_location='cpu', weights_only=False)

    # Extract model config and weights from snapshot
    model_cfg = snapshot['cfg']['model']
    state_dict = _upgrade_state_dict(snapshot['model'])

    # Build Alphabet and BatchConverter
    alphabet = Alphabet.from_architecture('ESM-1b')
    tokenizer = alphabet.get_batch_converter()

    # Build ESM2 model and load weights
    model = ESM2(
        num_layers=model_cfg.encoder_layers,
        embed_dim=model_cfg.encoder_embed_dim,
        attention_heads=model_cfg.encoder_attention_heads,
        alphabet=alphabet,
        token_dropout=model_cfg.token_dropout,
    )
    keys_miss, keys_uexp = model.load_state_dict(state_dict, strict=False)
    # Filter out contact_head missing keys (not included in pre-trained weights, unused at inference)
    keys_miss = [k for k in keys_miss if not k.startswith('contact_head.')]
    if len(keys_miss) != 0:
        logging.warning('# of missing keys: %d', len(keys_miss))
        logging.warning('missing keys: %s', ','.join(keys_miss))
    if len(keys_uexp) != 0:
        logging.warning('# of unexpected keys: %d', len(keys_uexp))
        logging.warning('unexpected keys: %s', ','.join(keys_uexp))

    return model, tokenizer


def get_config(name, tokenizer):
    """Get model-specific configurations."""

    if not name.startswith('esm'):
        raise ValueError(f'unrecognized pre-trained language model name: {name}')

    pad_mode = 'tail'  # add padding tokens after the main sequence
    idx_beg, idx_end = 1, -1  # 1 prepended token & 1 appended token
    mask_idx = tokenizer.alphabet.mask_idx

    return pad_mode, idx_beg, idx_end, mask_idx


class ESMModel(nn.Module):
    """General ESM pre-trained language model.

    Loads original ESM-1b / ESM-1v / ESM-2 pre-trained weights (frozen parameters),
    extracts single features (sequence embeddings) and pair features (attention weights).

    Difference from PPIModel:
    - PPIModel separates antibody/antigen chains, encodes them independently, then concatenates pair features
    - ESMModel concatenates all chains into a joint sequence, using ESM internal attention for cross-chain pair features
    """

    def __init__(self, path, plm_n_attn_lyrs=-1, debug=False):
        super().__init__()

        # setup configurations
        self.path = path
        self.plm_n_attn_lyrs = plm_n_attn_lyrs
        self.debug = debug

        # restore the pre-trained language model
        self.name = os.path.basename(self.path).split('.')[0]
        self.model, self.tokenizer = restore_model(self.path)
        self.model.eval()  # put into the evaluation mode
        for param in self.model.parameters():
            param.requires_grad = False  # do not update model parameters

        # additional configurations
        self.pad_mode, self.idx_beg, self.idx_end, self.mask_idx = \
            get_config(self.name, self.tokenizer)
        assert self.pad_mode in ['head', 'tail'], f'unrecognized padding mode: {self.pad_mode}'

    @property
    def n_dims_sfea(self):
        """Get the number of dimensions in single features."""
        if self.name.startswith('esm'):
            n_dims = self.model.embed_dim
        else:
            raise ValueError(f'unrecognized pre-trained language model name: {self.name}')
        return n_dims

    @property
    def n_lyrs_attn(self):
        """Get the number of layers for attention extraction."""
        if self.plm_n_attn_lyrs != -1:
            n_lyrs_attn = self.plm_n_attn_lyrs
        else:
            if self.name.startswith('esm'):
                n_lyrs_attn = self.model.num_layers
            else:
                raise ValueError(f'unrecognized pre-trained language model name: {self.name}')
        return n_lyrs_attn

    @property
    def n_dims_pfea(self):
        """Get the number of dimensions in pair features."""
        if self.name.startswith('esm'):
            n_dims_per_lyr = self.model.attention_heads
        else:
            raise ValueError(f'unrecognized pre-trained language model name: {self.name}')
        n_dims = n_dims_per_lyr * self.n_lyrs_attn
        return n_dims

    @property
    def c_s(self):
        """Alias for n_dims_sfea (compatible with PPIModel interface)."""
        return self.n_dims_sfea

    @property
    def c_z(self):
        """Alias for n_dims_pfea (compatible with PPIModel interface)."""
        return self.n_dims_pfea

    def run_single(self, aa_seq, mask_prob=0.0):
        """Extract PLM embeddings for single sequence input.

        Args:
        * aa_seq: amino-acid sequence of length L
        * mask_prob: (optional) how likely amino-acid tokens are randomly masked out

        Returns:
        * sfea_mat: single features of size L x D_s
        * pfea_tns: pair features of size L x L x D_p
        * mask_vec: (optional) masked-or-not indicators of size L
        """
        apply_mask = (mask_prob > 0.0)

        if not apply_mask:
            sfea_mat_list, pfea_tns_list = self.run([aa_seq])
            mask_vec_list = [None]
        else:
            outputs = self.run([aa_seq], mask_prob)
            sfea_mat_list = outputs['sfea']
            pfea_tns_list = outputs['pfea']
            mask_vec_list = [None]

        sfea_mat = sfea_mat_list[0]
        pfea_tns = pfea_tns_list[0]

        return (sfea_mat, pfea_tns, None) if apply_mask else (sfea_mat, pfea_tns)

    def run(self, aa_seqs, mask_prob=0.0):
        """Extract PLM embeddings as single & pair features.

        Args:
        * aa_seqs: list of amino-acid sequences
            - Single sequence: ['ACDEF...'] encoded directly
            - Multi-chain sequences: ['ACDEF', 'GHIKL', ...] automatically concatenated
              into a joint encoding, leveraging ESM-2 internal attention for cross-chain pair features

        Returns:
        * outputs: dict with 'sfea' (N x L x D_s) and 'pfea' (N x L x L x D_p)
        """
        # put the model into the evaluation mode
        self.model.eval()
        device = next(self.parameters()).device

        # Multi-chain sequences: merge into a single joint sequence
        if len(aa_seqs) > 1:
            aa_seqs = [''.join(aa_seqs)]

        # replace non-standard amino-acids w/ the unknown token
        n_resds_list = [len(x) for x in aa_seqs]
        aa_seqs = [re.sub(r'[BJOUX]', '<unk>', x) for x in aa_seqs]
        aa_seqs = [re.sub(r'[Z]', '<mask>', x) for x in aa_seqs]

        # prepare inputs
        _, _, tokn_mat = self.tokenizer([('', x) for x in aa_seqs])
        tokn_mat = tokn_mat.to(device)
        n_tokns = tokn_mat.shape[1]

        # add random masks to amino-acid tokens
        tokn_mat, mask_mat = self.__add_masks(tokn_mat, n_resds_list, mask_prob)

        # perform the forward pass
        n_layer = self.model.num_layers
        with torch.no_grad():
            outputs = self.model(tokn_mat, repr_layers=[n_layer], need_head_weights=True)

        # get initial single & pair features
        sfea_tns = outputs['representations'][n_layer]  # N x L' x D_s
        pfea_tns = outputs['attentions'][:, -self.n_lyrs_attn:].permute(0, 3, 4, 1, 2)
        pfea_tns = pfea_tns.view(*pfea_tns.shape[:3], -1)  # N x L' x L' x D_p

        # remove prepended & appended special tokens
        sfea_mat_list = []
        pfea_tns_list = []
        for idx, n_resds in enumerate(n_resds_list):
            if self.pad_mode == 'head':
                idx_end = n_tokns + self.idx_end
                idx_beg = idx_end - n_resds
            else:
                idx_beg = self.idx_beg
                idx_end = idx_beg + n_resds

            sfea_mat_list.append(sfea_tns[idx, idx_beg:idx_end].unsqueeze(0))
            pfea_tns_list.append(pfea_tns[idx, idx_beg:idx_end, idx_beg:idx_end].unsqueeze(0))

        sfea_mat_list = torch.cat(sfea_mat_list, dim=0)
        pfea_tns_list = torch.cat(pfea_tns_list, dim=0)

        return {
            'sfea': sfea_mat_list,
            'pfea': pfea_tns_list,
        }

    def __add_masks(self, tokn_mat, n_resds_list, mask_prob):
        """Add random masks to amino-acid tokens."""
        if mask_prob == 0.0:
            return tokn_mat, None

        mask_mat = (torch.rand_like(tokn_mat, dtype=torch.float32) < mask_prob)
        for idx, n_resds in enumerate(n_resds_list):
            mask_mat[idx, :self.idx_beg] = 0
            mask_mat[idx, self.idx_beg + n_resds:] = 0

        tokn_mat = torch.where(mask_mat, self.mask_idx, tokn_mat)

        return tokn_mat, mask_mat

    @classmethod
    def restore(cls, path):
        """Restore ESMModel from pre-trained weights file.

        Compatible with PPIModel.restore() interface.

        Args:
            path: path to .pt weights file

        Returns:
            ESMModel instance
        """
        model = cls(path)
        logging.info('ESMModel restored from %s', path)
        return model
