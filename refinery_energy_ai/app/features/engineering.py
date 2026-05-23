"""
Stage 04 - Feature Engineering Layer

Generates reusable refinery features:
- Rolling averages
- Oxygen deviation
- Fuel efficiency ratio
- Stack loss indicator
- Fouling severity
- Operational stability score

All features are modular, support batch execution and future streaming.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class FeatureConfig:
    """Configuration for feature engineering."""
    rolling_windows: dict = field(default_factory=lambda: {
        'short': '1H',
        'medium': '6H',
        'long': '24H'
    })
    oxygen_optimal: float = 3.5
    stack_temp_baseline: float = 300.0
    stability_threshold_std: float = 2.0


class RefineryFeatureGenerator:
    """Generate operational features from refinery furnace data."""

    def __init__(self, config: Optional[FeatureConfig] = None):
        self.config = config or FeatureConfig()

    def compute_rolling_averages(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute rolling averages for key variables."""
        logger.info("Computing rolling averages")
        features = df.copy()

        for col in ['oxygen', 'stack_temp', 'furnace_load', 'fuel_gas_flow']:
            for window_name, window in self.config.rolling_windows.items():
                features[f'{col}_roll_{window_name}'] = df[col].rolling(window).mean()

        return features

    def compute_oxygen_deviation(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute deviation from optimal oxygen level."""
        logger.info("Computing oxygen deviation")
        features = df.copy()

        # Deviation from optimal (positive = excess oxygen)
        features['oxygen_deviation'] = df['oxygen'] - self.config.oxygen_optimal

        # Rolling deviation
        for window_name, window in self.config.rolling_windows.items():
            features[f'oxygen_deviation_roll_{window_name}'] = (
                features['oxygen_deviation'].rolling(window).mean()
            )

        return features

    def compute_fuel_efficiency_ratio(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute fuel efficiency ratio (energy output per unit fuel)."""
        logger.info("Computing fuel efficiency ratio")
        features = df.copy()

        # Fuel efficiency ratio: throughput per unit fuel input
        features['fuel_efficiency_ratio'] = df['throughput'] / df['fuel_gas_flow']

        # Rolling fuel efficiency
        for window_name, window in self.config.rolling_windows.items():
            features[f'fuel_efficiency_ratio_roll_{window_name}'] = (
                features['fuel_efficiency_ratio'].rolling(window).mean()
            )

        # Efficiency per unit air (combustion air ratio)
        features['air_fuel_ratio'] = df['air_flow'] / df['fuel_gas_flow']

        return features

    def compute_stack_loss_indicator(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute stack heat loss indicator."""
        logger.info("Computing stack loss indicator")
        features = df.copy()

        # Stack loss deviation from baseline
        features['stack_loss_deviation'] = (
            df['stack_temp'] - self.config.stack_temp_baseline
        )

        # Stack loss severity (excess above threshold)
        stack_threshold = self.config.stack_temp_baseline * 1.2
        features['stack_loss_severity'] = df['stack_temp'].apply(
            lambda x: max(0, x - stack_threshold)
        )

        return features

    def compute_fouling_severity(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute fouling severity and rate of change."""
        logger.info("Computing fouling severity")
        features = df.copy()

        # Current fouling level
        features['fouling_severity'] = df['fouling_index']

        # Fouling rate of change (acceleration)
        features['fouling_rate'] = df['fouling_index'].diff()

        # Rolling fouling rate
        for window_name, window in self.config.rolling_windows.items():
            features[f'fouling_rate_roll_{window_name}'] = (
                features['fouling_rate'].rolling(window).mean()
            )

        # Fouling acceleration
        features['fouling_acceleration'] = features['fouling_rate'].diff()

        return features

    def compute_operational_stability_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute operational stability score based on variable variance."""
        logger.info("Computing operational stability score")
        features = df.copy()

        # Stability based on rolling std of key variables
        for col in ['oxygen', 'stack_temp', 'furnace_load']:
            rolling_std = df[col].rolling('6H').std()
            features[f'{col}_stability'] = (
                rolling_std < self.config.stability_threshold_std
            ).astype(float)

        # Combined stability score (0-100)
        stability_cols = [c for c in features.columns if c.endswith('_stability')]
        features['operational_stability_score'] = (
            features[stability_cols].mean(axis=1) * 100
        )

        return features

    def compute_combustion_quality_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute combustion quality indicators."""
        logger.info("Computing combustion quality features")
        features = df.copy()

        # Combustion quality index (derived from O2 and stack temp)
        features['combustion_quality_index'] = (
            100 - (df['oxygen'] * 10) - ((df['stack_temp'] - 250) * 0.1)
        ).clip(0, 100)

        # Excess air penalty
        excess_air_penalty = df['oxygen'].apply(
            lambda x: max(0, x - self.config.oxygen_optimal) * 5
        )
        features['excess_air_penalty'] = excess_air_penalty

        # Incomplete combustion risk (high fuel flow + low O2)
        features['incomplete_combustion_risk'] = (
            (df['fuel_gas_flow'] > df['fuel_gas_flow'].quantile(0.75)) &
            (df['oxygen'] < self.config.oxygen_optimal)
        ).astype(float)

        return features

    def generate_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate all features from input dataframe."""
        logger.info("Starting feature generation")

        features = df.copy()
        feature_count_start = len(features.columns)

        # Apply all feature generators
        generators = [
            self.compute_rolling_averages,
            self.compute_oxygen_deviation,
            self.compute_fuel_efficiency_ratio,
            self.compute_stack_loss_indicator,
            self.compute_fouling_severity,
            self.compute_operational_stability_score,
            self.compute_combustion_quality_features
        ]

        for gen in generators:
            features = gen(features)

        feature_count_end = len(features.columns)
        new_features = feature_count_end - feature_count_start

        logger.info(f"Generated {new_features} new features (total: {feature_count_end})")
        logger.info(f"Feature list: {list(features.columns)}")

        return features

    def get_feature_list(self) -> List[str]:
        """Return list of all generated feature names."""
        return [
            # Rolling averages
            'oxygen_roll_short', 'oxygen_roll_medium', 'oxygen_roll_long',
            'stack_temp_roll_short', 'stack_temp_roll_medium', 'stack_temp_roll_long',
            'furnace_load_roll_short', 'furnace_load_roll_medium', 'furnace_load_roll_long',
            'fuel_gas_flow_roll_short', 'fuel_gas_flow_roll_medium', 'fuel_gas_flow_roll_long',
            # Oxygen deviation
            'oxygen_deviation', 'oxygen_deviation_roll_short', 'oxygen_deviation_roll_medium', 'oxygen_deviation_roll_long',
            # Fuel efficiency
            'fuel_efficiency_ratio', 'fuel_efficiency_ratio_roll_short', 'fuel_efficiency_ratio_roll_medium', 'fuel_efficiency_ratio_roll_long',
            'air_fuel_ratio',
            # Stack loss
            'stack_loss_deviation', 'stack_loss_severity',
            # Fouling
            'fouling_severity', 'fouling_rate', 'fouling_rate_roll_short', 'fouling_rate_roll_medium', 'fouling_rate_roll_long', 'fouling_acceleration',
            # Stability
            'oxygen_stability', 'stack_temp_stability', 'furnace_load_stability', 'operational_stability_score',
            # Combustion quality
            'combustion_quality_index', 'excess_air_penalty', 'incomplete_combustion_risk'
        ]


def export_features(features: pd.DataFrame, output_dir: Path, config: FeatureConfig) -> dict:
    """Export features to parquet with metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Export feature data
    feature_path = output_dir / "engineered_features.parquet"
    features.to_parquet(feature_path)

    # Export feature metadata
    feature_metadata = {
        'feature_count': len(features.columns),
        'original_columns': 11,
        'new_features': len(features.columns) - 11,
        'feature_names': list(features.columns),
        'config': {
            'rolling_windows': config.rolling_windows,
            'oxygen_optimal': config.oxygen_optimal,
            'stack_temp_baseline': config.stack_temp_baseline,
            'stability_threshold_std': config.stability_threshold_std
        }
    }

    import yaml
    metadata_path = output_dir / "feature_metadata.yaml"
    with open(metadata_path, 'w') as f:
        yaml.dump(feature_metadata, f, default_flow_style=False)

    logger.info(f"Exported {feature_metadata['new_features']} features to {feature_path}")
    return feature_metadata


if __name__ == "__main__":
    from pathlib import Path
    from app.data.generator import RefineryDataConfig, SyntheticRefineryDataGenerator, export_data

    # Load existing data
    data_dir = Path("outputs/data")
    df = pd.read_parquet(data_dir / "refinery_furnace_data.parquet")

    # Generate features
    config = FeatureConfig()
    generator = RefineryFeatureGenerator(config)
    features = generator.generate_all(df)

    # Export
    output_dir = Path("outputs/features")
    metadata = export_features(features, output_dir, config)

    print(f"\nFeature Engineering Summary:")
    print(f"  Total columns: {metadata['feature_count']}")
    print(f"  New features: {metadata['new_features']}")
    print(f"\n  Feature categories:")
    print(f"    - Rolling averages (12 features)")
    print(f"    - Oxygen deviation (4 features)")
    print(f"    - Fuel efficiency (5 features)")
    print(f"    - Stack loss (2 features)")
    print(f"    - Fouling severity (6 features)")
    print(f"    - Operational stability (4 features)")
    print(f"    - Combustion quality (3 features)")

    print(f"\n  Sample of new features:")
    new_cols = [c for c in features.columns if c not in df.columns][:10]
    print(f"    {new_cols}")