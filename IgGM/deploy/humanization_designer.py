# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""Humanization designer for IgGM v1.5.

Uses the SDEdit paradigm: starts from a chimera (human FR + mouse CDR),
applies partial noising and then denoises to propose back-mutations in FR
regions while preserving the CDR loops.
"""

import logging
import os
from collections import OrderedDict

import torch

from IgGM.deploy.ab_design import AbDesigner
from IgGM.model.arch.core.sdedit_sampler import SDEditSampler
from IgGM.protein import ProtStruct


class HumanizationDesigner(AbDesigner):
    """Humanization designer using SDEdit sampling.

    Inherits AbDesigner and replaces the sampling strategy with SDEdit
    for template-guided local optimization.
    """

    DEFAULT_HUMANIZATION_SAMPLER_CONFIG = {
        'method': 'ddpm',
        'alt_sample_mode': 'joint',
        'temper_min': 0.5,
        'temper_max': 1.5,
        'scale_init': False,
        'track_prob': False,
        'has_rota_noise': False,
    }

    @torch.no_grad()
    def infer_humanization(
        self,
        chains,
        pmsk_vec=None,
        fr_diff_mask=None,
        noise_strength=0.3,
        n_samples=4,
        n_steps=50,
        chunk_size=None,
    ):
        """Humanization inference using SDEdit sampling.

        Args:
            chains: chain info list with chimera sequences (human FR + mouse CDR)
            pmsk_vec: ligand-only design mask (1=designable FR positions)
            fr_diff_mask: ligand-only FR diff mask (1=allow drift from template)
            noise_strength: noise level [0.0, 1.0] for SDEdit
            n_samples: number of candidates to generate
            n_steps: number of denoising steps
            chunk_size: chunk size for memory-limited inference

        Returns:
            prot_data_list: list of predicted protein data dicts
            inputs: inference input dict
        """
        assert len(chains) in (2, 3), f'FASTA should contain 2 or 3 chains, got {len(chains)}'

        # Handle X-containing sequences: extract pmsk from X, replace X with 'A'
        auto_pmsk = None
        cleaned_chains = []
        for chain in chains:
            c = dict(chain)
            seq = c['sequence']
            if 'X' in seq:
                if pmsk_vec is None:
                    auto_pmsk_list = [1 if aa == 'X' else 0 for aa in seq]
                    if auto_pmsk is None:
                        auto_pmsk = auto_pmsk_list
                    else:
                        auto_pmsk.extend(auto_pmsk_list)
                c['sequence'] = seq.replace('X', 'A')
            cleaned_chains.append(c)

        if auto_pmsk is not None:
            auto_pmsk = torch.tensor(auto_pmsk, dtype=torch.int8)
            if pmsk_vec is None:
                pmsk_vec = auto_pmsk
            logging.info('Auto-extracted pmsk_vec from %d X positions', auto_pmsk.sum().item())

        # Build base inputs using parent's _build_inputs (with cleaned sequences)
        inputs = self._build_inputs(cleaned_chains, task='design', pmsk_type=None)
        complex_id = inputs['base']['complex_id']

        # Initialize protein data (from template sequence, not random)
        prot_data = self.init_prot_data(inputs, complex_id)

        # Override mask_design with user-provided or auto-extracted pmsk_vec
        if pmsk_vec is not None:
            n_resds = prot_data[complex_id]['base']['cord'].shape[0]
            if pmsk_vec.shape[0] < n_resds:
                padding = torch.zeros(
                    n_resds - pmsk_vec.shape[0],
                    dtype=pmsk_vec.dtype, device=pmsk_vec.device,
                )
                pmsk_vec_full = torch.cat([pmsk_vec, padding], dim=0)
            else:
                pmsk_vec_full = pmsk_vec[:n_resds]
            prot_data[complex_id]['mask_design'] = pmsk_vec_full.to(torch.int8)

        # Build pmsk_vec_ligand from mask_ab
        mask_ab = prot_data[complex_id]['mask_ab']
        pmsk_vec_ligand = mask_ab.clone()

        # Get actual pmsk_vec and fr_diff_mask at full length
        mask_design = prot_data[complex_id]['mask_design']
        n_resds = len(mask_design)

        if fr_diff_mask is not None:
            if fr_diff_mask.shape[0] < n_resds:
                padding = torch.zeros(
                    n_resds - fr_diff_mask.shape[0],
                    dtype=fr_diff_mask.dtype, device=fr_diff_mask.device,
                )
                fr_diff_mask_full = torch.cat([fr_diff_mask, padding], dim=0)
            else:
                fr_diff_mask_full = fr_diff_mask[:n_resds]
        else:
            fr_diff_mask_full = None

        # Build prot_data_orig for SDEdit sampler
        seq = prot_data[complex_id]['base']['seq']
        cord = prot_data[complex_id]['base']['cord']
        cmsk = prot_data[complex_id]['base']['cmsk']
        asym_id = prot_data[complex_id]['asym_id']
        a_cord = prot_data[complex_id]['a-cord']
        a_cmsk = prot_data[complex_id]['a-cmsk']
        epitope = prot_data[complex_id].get('epitope')
        contact = prot_data[complex_id].get('contact')

        prot_data_orig = {
            'seq': seq,
            'cord': cord.to(self.device),
            'cmsk': cmsk.to(self.device),
            'asym_id': asym_id.to(self.device),
            'a-cord': a_cord.to(self.device),
            'a-cmsk': a_cmsk.to(self.device),
            'mask_ab': mask_ab.to(self.device),
            'mask_design': mask_design.to(self.device),
            'epitope': epitope.to(self.device) if epitope is not None else None,
            'contact': contact.to(self.device) if contact is not None else None,
        }

        # Build IC feature
        ic_feat = torch.zeros_like(asym_id[0])
        if epitope is not None:
            ag_len = len(epitope)
            ic_feat[-ag_len:] = epitope
        prot_data_orig['ic_feat'] = ic_feat.to(self.device)

        # Create SDEdit sampler and run
        sampler = SDEditSampler(
            model=self.model,
            plm_featurizer=self.plm_featurizer,
            diffuser=self.diffuser,
            noise_strength=noise_strength,
            temper_min=self.DEFAULT_HUMANIZATION_SAMPLER_CONFIG['temper_min'],
            temper_max=self.DEFAULT_HUMANIZATION_SAMPLER_CONFIG['temper_max'],
        )

        # Run one sample at a time to keep memory low
        all_results = []
        for i in range(n_samples):
            logging.info('Humanization sample %d/%d', i + 1, n_samples)
            results = sampler.sample(
                prot_data_orig,
                pmsk_vec=mask_design.to(self.device),
                pmsk_vec_ligand=pmsk_vec_ligand.to(self.device),
                fr_diff_mask=fr_diff_mask_full.to(self.device) if fr_diff_mask_full is not None else None,
                n_steps=n_steps,
                chunk_size=chunk_size,
            )
            # Attach confidence
            for r in results:
                if '_sfea' in r and '_pfea' in r and self.conf_head is not None:
                    conf_metric = self._compute_confidence_for_result(
                        r, prot_data[complex_id],
                    )
                    if conf_metric is not None:
                        r['conf_metric'] = conf_metric
            all_results.extend(results)

        return all_results, inputs

    def infer_humanization_pdb(
        self,
        chains,
        filename,
        pmsk_vec=None,
        fr_diff_mask=None,
        noise_strength=0.3,
        n_samples=4,
        n_steps=50,
        no_pdb=False,
        backbone_only=False,
        chunk_size=None,
    ):
        """Humanization inference with PDB/FASTA output.

        Args:
            chains: chain info list with chimera sequences
            filename: output base path (e.g. 'outputs/humanized.pdb')
            pmsk_vec: ligand-only design mask
            fr_diff_mask: ligand-only FR diff mask
            noise_strength: SDEdit noise level
            n_samples: number of candidates
            n_steps: denoising steps
            no_pdb: skip PDB output
            backbone_only: output backbone atoms only
            chunk_size: chunk size for memory-limited inference
        """
        prot_data_list, inputs = self.infer_humanization(
            chains,
            pmsk_vec=pmsk_vec,
            fr_diff_mask=fr_diff_mask,
            noise_strength=noise_strength,
            n_samples=n_samples,
            n_steps=n_steps,
            chunk_size=chunk_size,
        )

        complex_id = inputs['base']['complex_id']
        chain_ids = complex_id.split(':')
        ligand_ids = chain_ids[:-1]
        receptor_id = chain_ids[-1]

        for idx, prot_data_pred in enumerate(prot_data_list):
            # Resolve output paths.
            base, ext = os.path.splitext(filename)
            multi = (n_samples > 1 or len(prot_data_list) > 1)
            if multi:
                if ext == '.pdb':
                    out_pdb = f'{base}_{idx}.pdb'
                    out_fasta = f'{base}_{idx}.fasta'
                    conf_path = f'{base}_{idx}_conf.json'
                else:
                    out_pdb = f'{filename}_{idx}.pdb'
                    out_fasta = f'{filename}_{idx}.fasta'
                    conf_path = f'{filename}_{idx}_conf.json'
            else:
                out_pdb = filename
                base_name = base if ext == '.pdb' else filename
                out_fasta = f'{base_name}.fasta'
                conf_path = f'{base_name}_conf.json'

            pred_seq = prot_data_pred['seq']
            pred_cord = prot_data_pred['cord']

            # Split into chains
            seqs_dict = OrderedDict()
            cords_dict = OrderedDict()
            start = 0
            for cid in ligand_ids:
                orig_len = len(inputs[cid]['base']['seq'])
                chain_seq = pred_seq[start:start + orig_len]
                chain_cord = pred_cord[start:start + orig_len]
                atom_set = 'fa' if (self.model.pred_schn and not backbone_only) else 'bb'
                chain_cmsk = ProtStruct.get_cmsk_vld(
                    chain_seq, pred_cord.device, full_atom=(atom_set == 'fa'),
                )
                seqs_dict[cid] = chain_seq
                cords_dict[cid] = (chain_cord, chain_cmsk)
                start += orig_len

            # Receptor uses original structure
            seqs_dict[receptor_id] = inputs[receptor_id]['base']['seq']
            cords_dict[receptor_id] = (
                inputs[receptor_id]['base']['cord'],
                inputs[receptor_id]['base']['cmsk'],
            )

            # Ensure output directory exists.
            out_dir = os.path.dirname(os.path.abspath(out_pdb)) or '.'
            os.makedirs(out_dir, exist_ok=True)

            # Write FASTA / PDB / confidence outputs.
            self._write_fasta(chain_ids, seqs_dict, out_fasta)
            if not no_pdb:
                self._write_pdb(chain_ids, seqs_dict, cords_dict, out_pdb,
                                conf_metric=prot_data_pred.get('conf_metric'))
            if 'conf_metric' in prot_data_pred:
                self._output_conf_metrics(
                    prot_data_pred['conf_metric'],
                    conf_path.replace('_conf.json', ''),
                )
            # Log proposed mutations against the cleaned template.
            template_seq = ''.join(
                inputs[cid]['base']['seq'] for cid in ligand_ids)
            pred_ligand = pred_seq[:len(template_seq)]
            mutations = [
                f'{a}{j + 1}{b}'
                for j, (a, b) in enumerate(zip(template_seq, pred_ligand)) if a != b
            ]
            logging.info(
                'Candidate #%d: %d mutations (%s)',
                idx, len(mutations),
                ', '.join(mutations[:20]) + ('...' if len(mutations) > 20 else ''),
            )

        return prot_data_list, inputs

    def _compute_confidence_for_result(self, result, prot_data_complex):
        """Compute confidence metrics for a single SDEdit result."""
        if self.conf_head is None:
            return None

        sfea = result.get('_sfea')
        pfea = result.get('_pfea')
        if sfea is None or pfea is None:
            return None

        device = sfea.device
        dtype = sfea.dtype

        cord = result['cord'].to(device=device, dtype=dtype)
        cord_ca = cord[:, 1, :].unsqueeze(0)  # 1 x L x 3

        asym_id = prot_data_complex['asym_id'][0].view(-1).to(device)
        if asym_id.max() > 0:
            binder_mask = (asym_id != asym_id.max()).to(torch.int8)
        else:
            binder_mask = prot_data_complex.get('mask_ab')
            if binder_mask is not None:
                binder_mask = binder_mask.to(device)

        _, _, conf_metric = self.conf_head(
            sfea_tns=sfea, pfea_tns=pfea, cord_tns=cord_ca,
            asym_id=asym_id, binder_mask=binder_mask,
        )

        # Compute plddt_design
        mask_design = prot_data_complex.get('mask_design')
        if mask_design is not None and 'plddt_r' in conf_metric:
            pmsk_f = mask_design.float().to(device)
            if pmsk_f.sum() > 0:
                plddt_r = conf_metric['plddt_r']
                plddt_design = (plddt_r * pmsk_f.unsqueeze(0)).sum(dim=1) / pmsk_f.sum()
                conf_metric['plddt_design'] = plddt_design.detach()

        # Compute ranking_confidence
        if 'iptm' in conf_metric:
            ptm_binder = conf_metric.get('ptm_binder', conf_metric.get('ptm', 0))
            if 'plddt_binder' in conf_metric:
                ranking_confidence = (
                    0.8 * conf_metric['iptm']
                    + 0.1 * ptm_binder
                    + 0.1 * conf_metric['plddt_binder']
                )
            else:
                ranking_confidence = 0.8 * conf_metric['iptm'] + 0.2 * ptm_binder
            conf_metric['ranking_confidence'] = ranking_confidence.detach()

        # Clean up
        result.pop('_sfea', None)
        result.pop('_pfea', None)

        return conf_metric

    @staticmethod
    def _write_fasta(chain_ids, seqs_dict, fasta_path):
        """Write a multi-chain FASTA file."""
        from IgGM.protein.parser import export_fasta
        sequences = [seqs_dict[cid] for cid in chain_ids]
        export_fasta(sequences, ids=chain_ids, output=fasta_path)
        logging.info('FASTA saved: %s', fasta_path)

    @staticmethod
    def _write_pdb(chain_ids, seqs_dict, cords_dict, pdb_path, conf_metric=None):
        """Write a multi-chain PDB file."""
        from IgGM.protein.parser import PdbParser

        pred_info = 'REMARK 250 Structure predicted by IgGM v1.5 Humanization\n'
        if conf_metric is not None:
            for key, value in conf_metric.items():
                if isinstance(value, torch.Tensor):
                    val_str = f'{value.item():.4f}' if value.numel() == 1 else str(value.tolist())
                else:
                    val_str = str(value)
                pred_info += f'REMARK 250 {key}: {val_str}\n'

        prot_data = OrderedDict()
        for cid in chain_ids:
            seq = seqs_dict[cid]
            cord, cmsk = cords_dict[cid]
            prot_data[cid] = {
                'seq': seq,
                'cord': cord,
                'cmsk': cmsk,
            }

        PdbParser.save_multimer(prot_data, pdb_path, pred_info=pred_info)
        logging.info('PDB saved: %s', pdb_path)
