"""
Stage 02 - Synthetic Refinery Dataset Generator

Generates realistic time-series furnace operational data including:
- Furnace load, oxygen, fuel gas flow, air flow, stack temperature
- Throughput, ambient conditions, fouling index
- Operating regimes, noise, anomalies, and optimization opportunities
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class RefineryDataConfig:
    """Configuration for synthetic refinery data generation."""
    n_timesteps: int = 7200
    sample_interval_minutes: int = 10
    start_date: str = "2024-01-01"
    random_seed: int = 42
    # Operational regime probabilities
    normal_pct: float = 0.60
    high_load_pct: float = 0.15
    low_load_pct: float = 0.10
    startup_shutdown_pct: float = 0.05
    anomalous_pct: float = 0.10
    # Anomaly magnitudes (relative to normal)
    fouling_severity: float = 0.15
    excess_oxygen_anomaly: float = 0.30
    # Typical operating ranges
    furnace_load_range: tuple = (40.0, 100.0)
    oxygen_range: tuple = (1.5, 6.0)
    fuel_gas_flow_range: tuple = (800.0, 2500.0)
    air_flow_range: tuple = (5000.0, 15000.0)
    stack_temp_range: tuple = (250.0, 450.0)
    throughput_range: tuple = (200.0, 600.0)
    ambient_temp_range: tuple = (-10.0, 40.0)
    fouling_index_range: tuple = (0.0, 1.0)


class SyntheticRefineryDataGenerator:
    """Generate synthetic but operationally realistic refinery furnace data."""

    def __init__(self, config: RefineryDataConfig):
        self.config = config
        np.random.seed(config.random_seed)

    def generate_timestamps(self) -> pd.DatetimeIndex:
        """Generate time-series index."""
        start = datetime.strptime(self.config.start_date, "%Y-%m-%d")
        return pd.date_range(start=start, periods=self.config.n_timesteps,
                             freq=f"{self.config.sample_interval_minutes}T")

    def assign_operating_regimes(self, n: int) -> np.ndarray:
        """Assign operating regime for each timestep."""
        probs = [self.config.normal_pct, self.config.high_load_pct,
                 self.config.low_load_pct, self.config.startup_shutdown_pct,
                 self.config.anomalous_pct]
        regimes = ["normal", "high_load", "low_load", "startup_shutdown", "anomalous"]
        return np.random.choice(regimes, size=n, p=probs)

    def generate_base_variables(self, n: int, regime: np.ndarray,
                                fouling: np.ndarray) -> pd.DataFrame:
        """Generate base furnace variables with realistic correlations."""
        df = pd.DataFrame(index=range(n))

        # Throughput - drives furnace load
        base_throughput = np.random.uniform(*self.config.throughput_range, size=n)
        df["throughput"] = base_throughput

        # Furnace load - correlated with throughput
        load_factor = np.where(regime == "high_load", 1.2,
                               np.where(regime == "low_load", 0.7, 1.0))
        df["furnace_load"] = np.clip(
            base_throughput * 0.15 + np.random.normal(0, 3, n) + 20 * load_factor,
            *self.config.furnace_load_range
        )

        # Ambient temperature - slow drift
        ambient_base = np.linspace(15, 20, n) + np.random.normal(0, 2, n)
        df["ambient_temp"] = np.clip(ambient_base, *self.config.ambient_temp_range)

        # Fuel gas flow - correlated with load
        fuel_base = df["furnace_load"] * 20 + np.random.normal(0, 50, n)
        df["fuel_gas_flow"] = np.clip(fuel_base, *self.config.fuel_gas_flow_range)

        # Air flow - correlated with fuel (combustion ratio)
        air_base = df["fuel_gas_flow"] * 5.5 + np.random.normal(0, 200, n)
        df["air_flow"] = np.clip(air_base, *self.config.air_flow_range)

        # Oxygen (excess air) - key inefficiency indicator
        oxy_normal = 3.0
        oxy_base = np.where(regime == "high_load", oxy_normal + 0.5,
                           np.where(regime == "low_load", oxy_normal - 0.3,
                                   np.where(regime == "startup_shutdown", oxy_normal + 1.5,
                                           oxy_normal)))
        # Add fouling effect (fouling causes poor combustion → higher O2)
        oxy_fouling_effect = fouling * 2.0
        df["oxygen"] = np.clip(
            oxy_base + np.random.normal(0, 0.3, n) + oxy_fouling_effect,
            *self.config.oxygen_range
        )

        # Stack temperature - correlated with load and fouling
        stack_base = df["furnace_load"] * 2.5 + 100
        stack_fouling_effect = fouling * 80  # Fouling increases stack temp
        df["stack_temp"] = np.clip(
            stack_base + stack_fouling_effect + np.random.normal(0, 10, n),
            *self.config.stack_temp_range
        )

        return df

    def add_noise_and_drift(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add realistic measurement noise and process drift."""
        # Slow drift in baseline efficiency (fouling accumulation)
        time_drift = np.linspace(0, 0.3, len(df))
        df["fouling_index"] = np.clip(
            time_drift + np.random.uniform(0, 0.2, len(df)) +
            df["oxygen"].values / 10,
            *self.config.fouling_index_range
        )
        return df

    def inject_anomalies(self, df: pd.DataFrame, regime: np.ndarray) -> pd.DataFrame:
        """Inject specific anomaly patterns for detection testing."""
        n = len(df)
        anomaly_mask = regime == "anomalous"
        n_anomaly = anomaly_mask.sum()

        if n_anomaly > 0:
            # Spike in excess oxygen (combustion inefficiency)
            oxy_spike_idx = np.random.choice(np.where(anomaly_mask)[0], n_anomaly // 2, replace=False)
            df.loc[oxy_spike_idx, "oxygen"] += np.random.uniform(1.5, 3.0, len(oxy_spike_idx))

            # Elevated stack temperature
            stack_spike_idx = np.random.choice(np.where(anomaly_mask)[0], n_anomaly // 2, replace=False)
            df.loc[stack_spike_idx, "stack_temp"] += np.random.uniform(50, 120, len(stack_spike_idx))

        return df

    def generate(self) -> pd.DataFrame:
        """Generate complete synthetic dataset."""
        logger.info("Starting synthetic refinery data generation")
        n = self.config.n_timesteps

        regime = self.assign_operating_regimes(n)
        fouling = np.random.uniform(0, 0.3, n)

        df = self.generate_base_variables(n, regime, fouling)
        df = self.add_noise_and_drift(df)
        df = self.inject_anomalies(df, regime)
        df["regime"] = regime
        df["timestamp"] = self.generate_timestamps()
        df.set_index("timestamp", inplace=True)

        # Derived efficiency indicators
        df["excess_air_ratio"] = df["air_flow"] / df["fuel_gas_flow"]
        df["combustion_efficiency_estimate"] = 100 - (
            df["oxygen"] * 5 + df["stack_temp"] * 0.05
        )

        logger.info(f"Generated {n} timesteps of synthetic data")
        logger.info(f"Regime distribution: {pd.Series(regime).value_counts().to_dict()}")
        return df


def export_data(df: pd.DataFrame, output_dir: Path) -> dict:
    """Export data to parquet and CSV with metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = output_dir / "refinery_furnace_data.parquet"
    csv_path = output_dir / "refinery_furnace_data.csv"

    df.to_parquet(parquet_path)
    df.to_csv(csv_path)

    metadata = {
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "shape": df.shape,
        "date_range": {"start": str(df.index[0]), "end": str(df.index[-1])},
        "statistics": df.describe().to_dict(),
        "regime_counts": df["regime"].value_counts().to_dict()
    }

    metadata_path = output_dir / "data_metadata.yaml"
    import yaml
    with open(metadata_path, "w") as f:
        yaml.dump(metadata, f, default_flow_style=False)

    logger.info(f"Exported data to {parquet_path} and {csv_path}")
    logger.info(f"Metadata saved to {metadata_path}")
    return metadata


if __name__ == "__main__":
    from pathlib import Path
    import yaml

    config = RefineryDataConfig()
    generator = SyntheticRefineryDataGenerator(config)
    df = generator.generate()

    output_dir = Path("outputs/data")
    metadata = export_data(df, output_dir)

    print(f"\nDataset shape: {df.shape}")
    print(f"\nColumn overview:")
    print(df.dtypes)
    print(f"\nRegime distribution:\n{df['regime'].value_counts()}")
    print(f"\nSample data:\n{df.head(10)}")