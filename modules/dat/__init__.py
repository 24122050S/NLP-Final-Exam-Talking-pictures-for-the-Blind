"""Track A (Đạt — modules/dat/): Data Engineering, EDA, Quality Audit, Manifest, and QualityGatePlugin."""

from modules.dat.quality_gate_plugin import (
    QualityDiagnostics,
    QualityGatePlugin,
    check_quality,
)

__all__ = ["QualityGatePlugin", "QualityDiagnostics", "check_quality"]
