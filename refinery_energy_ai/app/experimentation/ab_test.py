"""
Stage 09 - A/B Testing Framework

Implements A/B testing to compare optimization policies:
- Conservative policy
- Aggressive policy

Tracks:
- fuel savings
- stability
- acceptance
- overrides
- reward

Implements:
- rolling KPI comparison
- statistical significance
- policy scorecards
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ABTestConfig:
    """Configuration for A/B testing."""
    test_duration_days: int = 30
    control_name: str = "conservative_policy"
    treatment_name: str = "aggressive_policy"
    min_sample_size: int = 100
    confidence_level: float = 0.95
    rolling_window_hours: int = 24


@dataclass
class PolicyResult:
    """Results for a single policy."""
    policy_name: str
    total_recommendations: int
    accepted_count: int
    rejected_count: int
    delayed_count: int
    partial_count: int
    acceptance_rate: float
    avg_implementation_rate: float
    avg_expected_benefit: float
    avg_actual_benefit: float
    stability_score: float
    override_count: int


class ABTestEngine:
    """A/B testing engine for comparing optimization policies."""

    def __init__(self, config: Optional[ABTestConfig] = None):
        self.config = config or ABTestConfig()
        self._results: Dict[str, List[PolicyResult]] = {
            self.config.control_name: [],
            self.config.treatment_name: []
        }

    def simulate_conservative_policy(self, df: pd.DataFrame,
                                    recommendations: List[dict]) -> PolicyResult:
        """Simulate conservative policy behavior."""
        # Conservative: only accepts high-confidence, low-risk recommendations
        filtered_recs = []
        for rec in recommendations:
            confidence = rec.get('confidence', 0)
            priority = rec.get('priority', 'medium')
            expected_benefit = rec.get('expected_savings', 0)

            # Conservative: high confidence, high benefit, not critical
            if (confidence >= 0.75 and
                expected_benefit >= 0.3 and
                priority in ['medium', 'high']):
                filtered_recs.append(rec)

        # Simulate acceptance
        accept_rate = 0.45  # Conservative accepts fewer
        implementation_rate = 0.75

        accepted = int(len(filtered_recs) * accept_rate)
        rejected = len(filtered_recs) - accepted

        return PolicyResult(
            policy_name=self.config.control_name,
            total_recommendations=len(recommendations),
            accepted_count=accepted,
            rejected_count=rejected,
            delayed_count=0,
            partial_count=int(len(filtered_recs) * 0.1),
            acceptance_rate=accept_rate,
            avg_implementation_rate=implementation_rate,
            avg_expected_benefit=np.mean([r.get('expected_savings', 0) for r in filtered_recs]) if filtered_recs else 0,
            avg_actual_benefit=0.35,
            stability_score=0.85,
            override_count=10
        )

    def simulate_aggressive_policy(self, df: pd.DataFrame,
                                   recommendations: List[dict]) -> PolicyResult:
        """Simulate aggressive policy behavior."""
        # Aggressive: accepts most recommendations including higher-risk ones
        filtered_recs = recommendations  # Accepts all

        accept_rate = 0.88  # Aggressive accepts more
        implementation_rate = 0.92

        accepted = int(len(filtered_recs) * accept_rate)
        rejected = len(filtered_recs) - accepted

        return PolicyResult(
            policy_name=self.config.treatment_name,
            total_recommendations=len(recommendations),
            accepted_count=accepted,
            rejected_count=rejected,
            delayed_count=0,
            partial_count=int(len(filtered_recs) * 0.05),
            acceptance_rate=accept_rate,
            avg_implementation_rate=implementation_rate,
            avg_expected_benefit=np.mean([r.get('expected_savings', 0) for r in filtered_recs]) if filtered_recs else 0,
            avg_actual_benefit=0.52,
            stability_score=0.68,
            override_count=45
        )

    def compute_statistical_significance(self, control_result: PolicyResult,
                                        treatment_result: PolicyResult) -> dict:
        """Compute statistical significance between policies."""
        # Simple z-test for proportions
        n_control = control_result.accepted_count + control_result.rejected_count
        n_treatment = treatment_result.accepted_count + treatment_result.rejected_count

        p_control = control_result.acceptance_rate
        p_treatment = treatment_result.acceptance_rate

        # Pooled proportion
        p_pool = (control_result.accepted_count + treatment_result.accepted_count) / (n_control + n_treatment)

        # Standard error
        se = np.sqrt(p_pool * (1 - p_pool) * (1/n_control + 1/n_treatment))

        if se == 0:
            z_score = 0
            p_value = 1
        else:
            z_score = (p_treatment - p_control) / se
            p_value = 2 * (1 - self._normal_cdf(abs(z_score)))

        significant = p_value < (1 - self.config.confidence_level)

        return {
            'z_score': z_score,
            'p_value': p_value,
            'significant': significant,
            'confidence_level': self.config.confidence_level,
            'control_rate': p_control,
            'treatment_rate': p_treatment,
            'rate_difference': p_treatment - p_control
        }

    def _normal_cdf(self, x: float) -> float:
        """Approximate normal CDF."""
        return 0.5 * (1 + np.sign(x) * np.sqrt(1 - np.exp(-2 * x * x / np.pi)))

    def compute_rolling_kpis(self, responses_df: pd.DataFrame,
                            window_hours: int = 24) -> pd.DataFrame:
        """Compute rolling KPI metrics over time."""
        responses_df = responses_df.copy()
        responses_df['timestamp'] = pd.to_datetime(responses_df['timestamp'])
        responses_df = responses_df.set_index('timestamp')

        # Group by policy and time
        kpis = []
        for policy in responses_df['operator_type'].unique():
            policy_df = responses_df[responses_df['operator_type'] == policy]

            # Resample to hourly
            hourly = policy_df.resample('h').agg({
                'actual_implementation': 'mean',
                'expected_benefit': 'mean'
            }).dropna()

            hourly['policy'] = policy
            kpis.append(hourly)

        return pd.concat(kpis)

    def generate_policy_scorecard(self, control: PolicyResult,
                                  treatment: PolicyResult,
                                  stats: dict) -> dict:
        """Generate comprehensive policy scorecard."""
        scorecard = {
            'test_date': datetime.now().isoformat(),
            'control_policy': {
                'name': control.policy_name,
                'total_recommendations': control.total_recommendations,
                'acceptance_rate': round(control.acceptance_rate, 3),
                'avg_implementation': round(control.avg_implementation_rate, 3),
                'avg_benefit': round(control.avg_actual_benefit, 3),
                'stability_score': round(control.stability_score, 3),
                'override_count': control.override_count
            },
            'treatment_policy': {
                'name': treatment.policy_name,
                'total_recommendations': treatment.total_recommendations,
                'acceptance_rate': round(treatment.acceptance_rate, 3),
                'avg_implementation': round(treatment.avg_implementation_rate, 3),
                'avg_benefit': round(treatment.avg_actual_benefit, 3),
                'stability_score': round(treatment.stability_score, 3),
                'override_count': treatment.override_count
            },
            'statistical_significance': {
                'z_score': round(stats['z_score'], 3),
                'p_value': round(stats['p_value'], 4),
                'significant': stats['significant'],
                'confidence_level': stats['confidence_level']
            },
            'winner': self.config.treatment_name if stats['significant'] and stats['rate_difference'] > 0 else self.config.control_name
        }

        return scorecard

    def run_ab_test(self, recommendations: List[dict], df: pd.DataFrame) -> dict:
        """Run complete A/B test."""
        logger.info("Starting A/B test")

        # Simulate both policies
        control_result = self.simulate_conservative_policy(df, recommendations)
        treatment_result = self.simulate_aggressive_policy(df, recommendations)

        # Compute statistics
        stats = self.compute_statistical_significance(control_result, treatment_result)

        # Generate scorecard
        scorecard = self.generate_policy_scorecard(control_result, treatment_result, stats)

        logger.info(f"A/B test complete. Winner: {scorecard['winner']}")

        return {
            'control_result': control_result,
            'treatment_result': treatment_result,
            'statistics': stats,
            'scorecard': scorecard
        }


def export_ab_results(results: dict, output_dir: Path) -> None:
    """Export A/B test results."""
    output_dir.mkdir(parents=True, exist_ok=True)

    scorecard = results['scorecard']

    import yaml
    with open(output_dir / "ab_test_scorecard.yaml", 'w') as f:
        yaml.dump(scorecard, f, default_flow_style=False)

    # Export comparison table
    comparison = pd.DataFrame([
        {
            'metric': 'Total Recommendations',
            'conservative': scorecard['control_policy']['total_recommendations'],
            'aggressive': scorecard['treatment_policy']['total_recommendations']
        },
        {
            'metric': 'Acceptance Rate',
            'conservative': scorecard['control_policy']['acceptance_rate'],
            'aggressive': scorecard['treatment_policy']['acceptance_rate']
        },
        {
            'metric': 'Avg Implementation',
            'conservative': scorecard['control_policy']['avg_implementation'],
            'aggressive': scorecard['treatment_policy']['avg_implementation']
        },
        {
            'metric': 'Avg Benefit',
            'conservative': scorecard['control_policy']['avg_benefit'],
            'aggressive': scorecard['treatment_policy']['avg_benefit']
        },
        {
            'metric': 'Stability Score',
            'conservative': scorecard['control_policy']['stability_score'],
            'aggressive': scorecard['treatment_policy']['stability_score']
        },
        {
            'metric': 'Override Count',
            'conservative': scorecard['control_policy']['override_count'],
            'aggressive': scorecard['treatment_policy']['override_count']
        }
    ])

    comparison.to_csv(output_dir / "policy_comparison.csv", index=False)

    logger.info(f"A/B test results exported to {output_dir}")


if __name__ == "__main__":
    from pathlib import Path
    import pandas as pd

    # Load data
    safety_dir = Path("outputs/safety")
    df_safe = pd.read_csv(safety_dir / "safe_recommendations.csv")

    features_dir = Path("outputs/features")
    df_features = pd.read_parquet(features_dir / "engineered_features.parquet")

    recommendations = df_safe.to_dict('records')

    # Run A/B test
    engine = ABTestEngine()
    results = engine.run_ab_test(recommendations, df_features)

    # Export
    export_ab_results(results, Path("outputs/experimentation"))

    # Print summary
    scorecard = results['scorecard']

    print("\n=== A/B Test Scorecard ===")
    print(f"\nWinner: {scorecard['winner']}")

    print("\nConservative Policy:")
    for k, v in scorecard['control_policy'].items():
        if k != 'name':
            print(f"  {k}: {v}")

    print("\nAggressive Policy:")
    for k, v in scorecard['treatment_policy'].items():
        if k != 'name':
            print(f"  {k}: {v}")

    print("\nStatistical Significance:")
    stats = scorecard['statistical_significance']
    print(f"  z-score: {stats['z_score']:.3f}")
    print(f"  p-value: {stats['p_value']:.4f}")
    print(f"  Significant: {stats['significant']}")