"""
Stage 03 - Exploratory Data Analysis

Generates:
- Correlation matrix
- Trend analysis
- Efficiency curves
- Anomaly regions
- Operating envelopes
- Baseline KPI calculations
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class EDAGenerator:
    """Generate exploratory data analysis outputs."""

    def __init__(self, df: pd.DataFrame, output_dir: Path):
        self.df = df
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def compute_correlation_matrix(self) -> pd.DataFrame:
        """Compute correlation matrix for numeric variables."""
        numeric_cols = [
            'furnace_load', 'oxygen', 'fuel_gas_flow', 'air_flow',
            'stack_temp', 'throughput', 'ambient_temp', 'fouling_index',
            'excess_air_ratio', 'combustion_efficiency_estimate'
        ]
        return self.df[numeric_cols].corr()

    def compute_trend_statistics(self) -> dict:
        """Compute rolling trend statistics."""
        trends = {}
        for col in ['oxygen', 'stack_temp', 'furnace_load', 'fouling_index']:
            rolling = self.df[col].rolling('6H').mean()
            trends[col] = {
                'mean': rolling.mean(),
                'std': rolling.std(),
                'min': rolling.min(),
                'max': rolling.max()
            }
        return trends

    def compute_efficiency_curves(self) -> pd.DataFrame:
        """Analyze efficiency as function of key variables."""
        efficiency_bins = pd.DataFrame()

        # Oxygen vs efficiency
        oxygen_bins = pd.cut(self.df['oxygen'], bins=10)
        efficiency_bins['oxygen_bin'] = oxygen_bins
        efficiency_bins['efficiency'] = self.df['combustion_efficiency_estimate']
        oxygen_grouped = efficiency_bins.groupby('oxygen_bin', observed=True)['efficiency'].mean()

        # Stack temp vs efficiency
        stack_bins = pd.cut(self.df['stack_temp'], bins=10)
        efficiency_bins['stack_bin'] = stack_bins
        stack_grouped = efficiency_bins.groupby('stack_bin', observed=True)['efficiency'].mean()

        return pd.DataFrame({
            'oxygen_efficiency': oxygen_grouped,
            'stack_temp_efficiency': stack_grouped
        })

    def detect_anomaly_regions(self) -> pd.DataFrame:
        """Identify anomalous operating regions."""
        # Threshold-based anomaly regions
        anomalies = self.df.copy()
        anomalies['oxygen_anomaly'] = self.df['oxygen'] > 4.5
        anomalies['stack_anomaly'] = self.df['stack_temp'] > 380
        anomalies['combined_anomaly'] = anomalies['oxygen_anomaly'] | anomalies['stack_anomaly']

        return anomalies[['oxygen_anomaly', 'stack_anomaly', 'combined_anomaly']]

    def compute_operating_envelope(self) -> dict:
        """Compute operating envelopes by regime."""
        envelope = {}
        for regime in self.df['regime'].unique():
            subset = self.df[self.df['regime'] == regime]
            envelope[regime] = {
                col: {'min': subset[col].min(), 'max': subset[col].max(),
                     'mean': subset[col].mean(), 'std': subset[col].std()}
                for col in ['furnace_load', 'oxygen', 'stack_temp', 'combustion_efficiency_estimate']
            }
        return envelope

    def compute_baseline_kpis(self) -> dict:
        """Compute baseline KPI metrics."""
        kpis = {
            'combustion_efficiency_mean': self.df['combustion_efficiency_estimate'].mean(),
            'combustion_efficiency_std': self.df['combustion_efficiency_estimate'].std(),
            'oxygen_mean': self.df['oxygen'].mean(),
            'oxygen_std': self.df['oxygen'].std(),
            'stack_temp_mean': self.df['stack_temp'].mean(),
            'stack_temp_std': self.df['stack_temp'].std(),
            'fouling_index_max': self.df['fouling_index'].max(),
            'fouling_index_mean': self.df['fouling_index'].mean(),
            'anomalous_pct': (self.df['regime'] == 'anomalous').mean() * 100,
            'high_load_pct': (self.df['regime'] == 'high_load').mean() * 100,
            'fuel_gas_flow_mean': self.df['fuel_gas_flow'].mean(),
            'excess_air_ratio_mean': self.df['excess_air_ratio'].mean()
        }
        return kpis

    def generate_all(self) -> dict:
        """Generate all EDA outputs."""
        logger.info("Starting EDA generation")

        outputs = {
            'correlation_matrix': self.compute_correlation_matrix(),
            'efficiency_curves': self.compute_efficiency_curves(),
            'anomaly_regions': self.detect_anomaly_regions(),
            'operating_envelope': self.compute_operating_envelope(),
            'baseline_kpis': self.compute_baseline_kpis()
        }

        # Export correlation matrix
        outputs['correlation_matrix'].to_csv(
            self.output_dir / 'correlation_matrix.csv'
        )

        # Export KPIs
        import yaml
        with open(self.output_dir / 'baseline_kpis.yaml', 'w') as f:
            yaml.dump(outputs['baseline_kpis'], f, default_flow_style=False)

        # Export operating envelope
        with open(self.output_dir / 'operating_envelope.yaml', 'w') as f:
            yaml.dump(outputs['operating_envelope'], f, default_flow_style=False)

        logger.info(f"EDA outputs saved to {self.output_dir}")
        return outputs


if __name__ == "__main__":
    from app.data.generator import RefineryDataConfig, SyntheticRefineryDataGenerator, export_data

    config = RefineryDataConfig()
    generator = SyntheticRefineryDataGenerator(config)
    df = generator.generate()

    output_dir = Path("outputs/data")
    metadata = export_data(df, output_dir)

    eda = EDAGenerator(df, Path("outputs/eda"))
    outputs = eda.generate_all()

    print("\n=== Baseline KPIs ===")
    for kpi, val in outputs['baseline_kpis'].items():
        print(f"  {kpi}: {val:.2f}")

    print("\n=== Correlation Matrix (efficiency-related) ===")
    corr = outputs['correlation_matrix']
    print(corr[['combustion_efficiency_estimate', 'oxygen', 'stack_temp']].to_string())