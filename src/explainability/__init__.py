"""Project TITAN Explainable AI (XAI) subsystem."""
from src.explainability.comparison import compare_explanations
from src.explainability.engine import ExplainabilityEngine
from src.explainability.gradcam import compute_gradcam, safe_normalize_map
from src.explainability.gradcam_plus_plus import compute_gradcam_plus_plus
from src.explainability.integrated_gradients import compute_integrated_gradients
from src.explainability.occlusion import compute_occlusion
from src.explainability.saliency import compute_saliency

__all__ = [
    "ExplainabilityEngine",
    "compare_explanations",
    "compute_gradcam",
    "compute_gradcam_plus_plus",
    "compute_saliency",
    "compute_integrated_gradients",
    "compute_occlusion",
    "safe_normalize_map",
]
