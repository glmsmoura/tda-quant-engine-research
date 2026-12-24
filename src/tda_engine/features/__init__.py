"""Feature engineering modules."""

from tda_engine.features.baseline import (
    BASELINE_FEATURE_COLUMNS,
    BaselineFeatureBuilder,
    BaselineFeatureConfig,
    BaselineFeatureResult,
    build_baseline_features,
)
from tda_engine.features.normalization import DEFAULT_LOOKBACK, trailing_robust_z
from tda_engine.features.topological import (
    DIAGNOSTIC_COLUMNS,
    FEATURE_SCHEMA_VERSION,
    PRIMARY_FEATURE_COLUMNS,
    TopologicalFeatureConfig,
    TopologicalFeatureExtractor,
    TopologicalFeatureResult,
    export_feature_schema,
    extract_topological_features,
    feature_schema,
)

__all__ = [
    "BASELINE_FEATURE_COLUMNS",
    "BaselineFeatureBuilder",
    "BaselineFeatureConfig",
    "BaselineFeatureResult",
    "DEFAULT_LOOKBACK",
    "DIAGNOSTIC_COLUMNS",
    "FEATURE_SCHEMA_VERSION",
    "PRIMARY_FEATURE_COLUMNS",
    "TopologicalFeatureConfig",
    "TopologicalFeatureExtractor",
    "TopologicalFeatureResult",
    "build_baseline_features",
    "export_feature_schema",
    "extract_topological_features",
    "feature_schema",
    "trailing_robust_z",
]
