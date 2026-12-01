"""sal-torch — Structurally Adaptive Learning for PyTorch.

(c) 2026 Cognitive Engineering — cognitive-engineering.dev
Licensed under BSL 1.1.
"""
__version__ = "0.8.0"

from sal.config import SALConfig
from sal.masker import HeadMasker
from sal.callback import SALCallback
from sal.trainer import SALTrainer
from sal.fi import (compute_fi, extract_activation_graph, classify_layers,
                    classify_layers_by_rank, layer_fi_deltas, LayerClass)
from sal.scanner import FIScanner, FIMonitor, ScanResult
from sal.plasticity import PlasticityScanner, PlasticityMap, Recommendation
from sal.compare import compare
from sal.guard import StructuralGuard, StructuralGuardCallback
from sal.drift import DriftMonitor, DriftReport, StructuralSnapshot
from sal.robustness import RobustnessTest, RobustnessReport, robustness_compare
from sal.slicing import slice_heads, SlicingError
from sal.quantize import quantize, quantize_info, QuantizationError
from sal.sparsity import (prune_unstructured, prune_2of4,
                          SparsityError, sparsity_report)
from sal.ffn import (prune_ffn_neurons, select_ffn_neurons,
                     mask_ffn_neurons, ffn_blocks, ffn_report, FFNError,
                     FFN_CRITERIA)
from sal.pipeline import (CompressionPipeline, CompressionReport,
                          PipelineError, ProbeSummary)
from sal.recovery import RecoveryControl, RecoveryError, recover_model
from sal.precision import (PrecisionError, check_load_precision,
                           model_precision)
from sal.evaluation import (linear_probe, knn_accuracy, cka_similarity,
                            representation_similarity, measure_latency,
                            count_params, extract_features, compression_report)

import sal.license as _lic

_LICENSE_INFO = None

def set_license(path: str):
    global _LICENSE_INFO
    _LICENSE_INFO = _lic.verify_license(path)

def license_info() -> dict:
    if _LICENSE_INFO:
        return _LICENSE_INFO.to_dict()
    return {"tier": "community", "organization": None, "expires": None,
            "features": ["sal", "fi", "scanner", "plasticity", "report"],
            "note": "Community — full features, non-commercial use only."}

def _check_env():
    import os
    p = os.environ.get("SAL_LICENSE_FILE")
    if p:
        try: set_license(p)
        except Exception: pass

_check_env()

__all__ = ["SALConfig", "SALCallback", "SALTrainer", "HeadMasker",
           "FIScanner", "FIMonitor", "ScanResult",
           "compute_fi", "extract_activation_graph", "classify_layers",
           "classify_layers_by_rank", "layer_fi_deltas", "LayerClass",
           "PlasticityScanner", "PlasticityMap", "Recommendation", "compare",
           "StructuralGuard", "StructuralGuardCallback",
           "DriftMonitor", "DriftReport", "StructuralSnapshot",
           "RobustnessTest", "RobustnessReport", "robustness_compare",
           "slice_heads", "SlicingError",
           "quantize", "quantize_info", "QuantizationError",
           "prune_unstructured", "prune_2of4", "SparsityError",
           "sparsity_report",
           "prune_ffn_neurons", "select_ffn_neurons", "mask_ffn_neurons",
           "ffn_blocks", "ffn_report", "FFNError", "FFN_CRITERIA",
           "CompressionPipeline", "CompressionReport", "PipelineError",
           "ProbeSummary",
           "RecoveryControl", "RecoveryError", "recover_model",
           "PrecisionError", "check_load_precision", "model_precision",
           "linear_probe", "knn_accuracy", "cka_similarity",
           "representation_similarity", "measure_latency", "count_params",
           "extract_features", "compression_report",
           "set_license", "license_info"]
