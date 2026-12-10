"""Boston-CVGL: an architecture-independent geographic localization dataset built from MassGIS
orthophotography. See datasets/boston_cvgl/README.md."""
from .reader import BostonCVGL, footprint_polygon, overlap_ratio

__all__ = ['BostonCVGL', 'footprint_polygon', 'overlap_ratio']
