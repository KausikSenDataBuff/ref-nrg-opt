"""
Stage 05 - Opportunity Detection Engine

Detects energy optimization opportunities using:
- Rule-based logic
- Threshold scoring
- Multivariate heuristics

Architecture allows future extension to anomaly detection, ML scoring, probabilistic scoring.

Outputs:
- opportunity_score: continuous score 0-100
- trigger_events: discrete events indicating opportunity
- optimization_candidates: list of potential optimizations
"""

import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import List, Optional, Dict

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class OpportunityType(Enum):
    """Categories of optimization opportunities."""
    EXCESS_OXYGEN = "excess_oxygen"
    HIGH_STACK_TEMP = "high_stack_temp"
    FOULING = "fouling"
    INSTABILITY = "instability"
    INEFFICIENT_LOAD = "inefficient_load"
    AIR_FUEL_IMBALANCE = "air_fuel_imbalance"


@dataclass
class DetectionThresholds:
    """Configurable thresholds for opportunity detection."""
    oxygen_high: float = 4.0
    oxygen_warning: float = 3.5
    oxygen_optimal: float = 3.0
    stack_temp_high: float = 360.0
    stack_temp_warning: float = 320.0
    fouling_threshold: float = 0.7
    fouling_critical: float = 0.85
    instability_threshold: float = 30.0
    fuel_efficiency_low: float = 0.15
    air_fuel_ratio_low: float = 4.5
    air_fuel_ratio_high: float = 6.5


@dataclass
class Opportunity:
    """Represents a detected optimization opportunity."""
    timestamp: pd.Timestamp
    opportunity_type: OpportunityType
    score: float  # 0-100
    severity: str  # "low", "medium", "high", "critical"
    trigger_values: Dict[str, float]
    recommendation_category: str
    description: str

    def to_dict(self) -> dict:
        return {
            "timestamp": str(self.timestamp),
            "type": self.opportunity_type.value,
            "score": self.score,
            "severity": self.severity,
            "trigger_values": self.trigger_values,
            "recommendation_category": self.recommendation_category,
            "description": self.description
        }


class OpportunityDetector:
    """Detects energy optimization opportunities from refinery data."""

    def __init__(self, thresholds: Optional[DetectionThresholds] = None):
        self.thresholds = thresholds or DetectionThresholds()
        self._score_weights = {
            'oxygen': 0.30,
            'stack_temp': 0.25,
            'fouling': 0.20,
            'instability': 0.15,
            'fuel_efficiency': 0.10
        }

    def compute_excess_oxygen_opportunity(self, df: pd.DataFrame) -> pd.Series:
        """Detect excess oxygen opportunities."""
        oxygen = df['oxygen']
        deviation = oxygen - self.thresholds.oxygen_optimal

        # Score: 0 at optimal, increases as O2 rises
        score = np.clip(deviation * 25, 0, 100)

        return score

    def compute_stack_temp_opportunity(self, df: pd.DataFrame) -> pd.Series:
        """Detect high stack temperature opportunities."""
        stack_temp = df['stack_temp']
        deviation = stack_temp - self.thresholds.stack_temp_warning

        # Score: 0 below warning, increases above
        score = np.clip(deviation * 0.5, 0, 100)

        return score

    def compute_fouling_opportunity(self, df: pd.DataFrame) -> pd.Series:
        """Detect fouling-related opportunities."""
        fouling = df['fouling_index']

        # Score based on fouling level
        score = np.clip((fouling - self.thresholds.fouling_threshold) * 200, 0, 100)

        # Accelerate score if fouling rate is increasing
        if 'fouling_rate' in df.columns:
            fouling_rate = df['fouling_rate'].fillna(0)
            rate_boost = np.clip(fouling_rate * 500, 0, 50)
            score = np.clip(score + rate_boost, 0, 100)

        return score

    def compute_instability_opportunity(self, df: pd.DataFrame) -> pd.Series:
        """Detect operational instability opportunities."""
        # Use operational stability score if available
        if 'operational_stability_score' in df.columns:
            stability = df['operational_stability_score']
            score = np.clip(100 - stability, 0, 100)
        else:
            # Compute from rolling std of key variables
            oxygen_std = df['oxygen'].rolling('6h').std()
            stack_std = df['stack_temp'].rolling('6h').std()
            combined_std = (oxygen_std + stack_std) / 2
            score = np.clip(combined_std * 10, 0, 100)

        return score

    def compute_fuel_efficiency_opportunity(self, df: pd.DataFrame) -> pd.Series:
        """Detect low fuel efficiency opportunities."""
        if 'fuel_efficiency_ratio' in df.columns:
            efficiency = df['fuel_efficiency_ratio']
            # Score increases as efficiency drops below threshold
            deviation = self.thresholds.fuel_efficiency_low - efficiency
            score = np.clip(np.abs(deviation) * 300, 0, 100)
        else:
            score = pd.Series(0, index=df.index)

        return score

    def compute_air_fuel_imbalance_opportunity(self, df: pd.DataFrame) -> pd.Series:
        """Detect air-fuel ratio imbalance opportunities."""
        if 'air_fuel_ratio' in df.columns:
            ratio = df['air_fuel_ratio']

            # Too low (incomplete combustion) or too high (excess air)
            low_deviation = np.clip(self.thresholds.air_fuel_ratio_low - ratio, 0, np.inf)
            high_deviation = np.clip(ratio - self.thresholds.air_fuel_ratio_high, 0, np.inf)

            score = np.clip((low_deviation + high_deviation) * 30, 0, 100)
        else:
            score = pd.Series(0, index=df.index)

        return score

    def compute_overall_opportunity_score(self, df: pd.DataFrame) -> pd.Series:
        """Compute weighted overall opportunity score."""
        scores = {
            'oxygen': self.compute_excess_oxygen_opportunity(df),
            'stack_temp': self.compute_stack_temp_opportunity(df),
            'fouling': self.compute_fouling_opportunity(df),
            'instability': self.compute_instability_opportunity(df),
            'fuel_efficiency': self.compute_fuel_efficiency_opportunity(df),
            'air_fuel_imbalance': self.compute_air_fuel_imbalance_opportunity(df)
        }

        # Weighted combination
        total_score = pd.Series(0.0, index=df.index)
        for key, weight in self._score_weights.items():
            if key in scores:
                total_score += scores[key] * weight

        return total_score.clip(0, 100)

    def detect_trigger_events(self, df: pd.DataFrame) -> pd.DataFrame:
        """Identify discrete trigger events."""
        triggers = pd.DataFrame(index=df.index)
        triggers['oxygen_high'] = df['oxygen'] > self.thresholds.oxygen_high
        triggers['oxygen_warning'] = (df['oxygen'] > self.thresholds.oxygen_warning) & (df['oxygen'] <= self.thresholds.oxygen_high)
        triggers['stack_temp_high'] = df['stack_temp'] > self.thresholds.stack_temp_high
        triggers['stack_temp_warning'] = (df['stack_temp'] > self.thresholds.stack_temp_warning) & (df['stack_temp'] <= self.thresholds.stack_temp_high)
        triggers['fouling_critical'] = df['fouling_index'] > self.thresholds.fouling_critical
        triggers['fouling_warning'] = (df['fouling_index'] > self.thresholds.fouling_threshold) & (df['fouling_index'] <= self.thresholds.fouling_critical)

        if 'operational_stability_score' in df.columns:
            triggers['instability'] = df['operational_stability_score'] < self.thresholds.instability_threshold
        else:
            triggers['instability'] = False

        triggers['any_trigger'] = triggers.any(axis=1)

        return triggers

    def identify_optimization_candidates(self, df: pd.DataFrame, triggers: pd.DataFrame) -> List[Opportunity]:
        """Generate list of specific optimization opportunities."""
        opportunities = []

        for idx in df.index:
            if not triggers.loc[idx, 'any_trigger']:
                continue

            ts = idx
            trigger_values = {}

            # Check each trigger type
            if triggers.loc[idx, 'oxygen_high'] or triggers.loc[idx, 'oxygen_warning']:
                trigger_values['oxygen'] = df.loc[idx, 'oxygen']
                severity = "critical" if triggers.loc[idx, 'oxygen_high'] else "medium"
                score = self.compute_excess_oxygen_opportunity(df.loc[[idx]]).values[0]
                opp = Opportunity(
                    timestamp=ts,
                    opportunity_type=OpportunityType.EXCESS_OXYGEN,
                    score=score,
                    severity=severity,
                    trigger_values=trigger_values,
                    recommendation_category="reduce_excess_oxygen",
                    description=f"Excess oxygen at {df.loc[idx, 'oxygen']:.1f}% - reduce to {self.thresholds.oxygen_optimal}%"
                )
                opportunities.append(opp)

            if triggers.loc[idx, 'stack_temp_high'] or triggers.loc[idx, 'stack_temp_warning']:
                trigger_values['stack_temp'] = df.loc[idx, 'stack_temp']
                severity = "critical" if triggers.loc[idx, 'stack_temp_high'] else "medium"
                score = self.compute_stack_temp_opportunity(df.loc[[idx]]).values[0]
                opp = Opportunity(
                    timestamp=ts,
                    opportunity_type=OpportunityType.HIGH_STACK_TEMP,
                    score=score,
                    severity=severity,
                    trigger_values=trigger_values,
                    recommendation_category="reduce_stack_loss",
                    description=f"Stack temperature elevated at {df.loc[idx, 'stack_temp']:.0f}°C - investigate heat recovery"
                )
                opportunities.append(opp)

            if triggers.loc[idx, 'fouling_critical'] or triggers.loc[idx, 'fouling_warning']:
                trigger_values['fouling_index'] = df.loc[idx, 'fouling_index']
                severity = "critical" if triggers.loc[idx, 'fouling_critical'] else "medium"
                score = self.compute_fouling_opportunity(df.loc[[idx]]).values[0]
                opp = Opportunity(
                    timestamp=ts,
                    opportunity_type=OpportunityType.FOULING,
                    score=score,
                    severity=severity,
                    trigger_values=trigger_values,
                    recommendation_category="fouling_remediation",
                    description=f"Fouling index at {df.loc[idx, 'fouling_index']:.2f} - schedule cleaning"
                )
                opportunities.append(opp)

            if triggers.loc[idx, 'instability']:
                trigger_values['stability'] = df.loc[idx, 'operational_stability_score'] if 'operational_stability_score' in df.columns else 0
                opp = Opportunity(
                    timestamp=ts,
                    opportunity_type=OpportunityType.INSTABILITY,
                    score=50,
                    severity="high",
                    trigger_values=trigger_values,
                    recommendation_category="stabilize_operation",
                    description="Operational instability detected - review control parameters"
                )
                opportunities.append(opp)

        return opportunities

    def generate_all(self, df: pd.DataFrame) -> dict:
        """Generate complete opportunity detection outputs."""
        logger.info("Starting opportunity detection")

        # Compute scores
        opportunity_score = self.compute_overall_opportunity_score(df)

        # Detect triggers
        triggers = self.detect_trigger_events(df)

        # Identify candidates
        candidates = self.identify_optimization_candidates(df, triggers)

        # Create output dataframe
        results = pd.DataFrame({
            'opportunity_score': opportunity_score,
            'oxygen_opportunity': self.compute_excess_oxygen_opportunity(df),
            'stack_temp_opportunity': self.compute_stack_temp_opportunity(df),
            'fouling_opportunity': self.compute_fouling_opportunity(df),
            'instability_opportunity': self.compute_instability_opportunity(df),
            'fuel_efficiency_opportunity': self.compute_fuel_efficiency_opportunity(df),
            'air_fuel_opportunity': self.compute_air_fuel_imbalance_opportunity(df),
        })

        # Add trigger flags
        for col in triggers.columns:
            results[col] = triggers[col]

        # Add severity classification
        results['opportunity_severity'] = pd.cut(
            results['opportunity_score'],
            bins=[0, 25, 50, 75, 100],
            labels=['low', 'medium', 'high', 'critical']
        )

        logger.info(f"Detected {len(candidates)} optimization opportunities")
        logger.info(f"High-severity opportunities: {sum(1 for c in candidates if c.severity in ['high', 'critical'])}")

        return {
            'results': results,
            'candidates': candidates,
            'triggers': triggers
        }


def export_opportunities(opportunities: List[Opportunity], output_dir: Path) -> dict:
    """Export detected opportunities to file."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Export as DataFrame
    opp_list = [o.to_dict() for o in opportunities]
    df_opps = pd.DataFrame(opp_list)

    if len(df_opps) > 0:
        df_opps.to_csv(output_dir / "detected_opportunities.csv", index=False)
        logger.info(f"Exported {len(df_opps)} opportunities to {output_dir}")

    return {
        'total_opportunities': len(opportunities),
        'by_type': pd.Series([o.opportunity_type.value for o in opportunities]).value_counts().to_dict() if opportunities else {},
        'by_severity': pd.Series([o.severity for o in opportunities]).value_counts().to_dict() if opportunities else {}
    }


if __name__ == "__main__":
    from pathlib import Path
    import yaml

    # Load feature data
    features_dir = Path("outputs/features")
    df = pd.read_parquet(features_dir / "engineered_features.parquet")

    # Run detection
    detector = OpportunityDetector()
    outputs = detector.generate_all(df)

    # Export
    results = outputs['results']
    results.to_parquet(Path("outputs/detection") / "opportunity_scores.parquet")

    metadata = export_opportunities(outputs['candidates'], Path("outputs/detection"))

    print("\n=== Opportunity Detection Summary ===")
    print(f"Total timesteps analyzed: {len(results)}")
    print(f"High-severity opportunities: {len([c for c in outputs['candidates'] if c.severity in ['high', 'critical']])}")
    print(f"\nOpportunity type distribution:")
    for k, v in metadata['by_type'].items():
        print(f"  {k}: {v}")
    print(f"\nSeverity distribution:")
    for k, v in metadata['by_severity'].items():
        print(f"  {k}: {v}")

    # Score statistics
    print(f"\n=== Opportunity Score Statistics ===")
    print(f"Mean score: {results['opportunity_score'].mean():.1f}")
    print(f"Max score: {results['opportunity_score'].max():.1f}")
    print(f"High-severity timesteps: {(results['opportunity_score'] > 50).sum()}")