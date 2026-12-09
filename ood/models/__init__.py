"""Architectural extensions of Bearing-UAV for invalid-reference-block detection.

  CoverageBearingUAV  PARCASGM_v5a subclass; modes baseline, fifth_logit, coverage, combined,
                      adaptive_fifth_logit
  FifthLogit          trainable scalar none-of-the-above logit (5-way softmax)
  AdaptiveFifthLogit  observation-dependent none-of-the-above logit s_5(x) (5-way softmax)
  CoverageHead        MLP on [UAV GLUF descriptor, context descriptor, raw similarities]

Import from better-uav-cvgl/ as `from ood.models import CoverageBearingUAV`, or from a script
in ood/ run as `python ood/<script>.py` as `from models import CoverageBearingUAV`.
Bearing-UAV (external/bearinguav) is imported unmodified, see bearing.py.
Tests: python -m pytest ood/models/tests -q
"""
from .coverage_bearing_uav import DETECTOR_MODULES, MODES, CoverageBearingUAV
from .heads import AdaptiveFifthLogit, CoverageHead, FifthLogit

__all__ = ['DETECTOR_MODULES', 'MODES', 'AdaptiveFifthLogit', 'CoverageBearingUAV', 'CoverageHead', 'FifthLogit']
