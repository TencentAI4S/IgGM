# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
from .build import build_model
# auto register model here
from .arch import PPIModel, DesignModel, BaseModel, ESMModel
from .pretrain import esm_ppi_650m_ab, esm_3b, antibody_design_trunk, IGSO3Buffer_trunk
