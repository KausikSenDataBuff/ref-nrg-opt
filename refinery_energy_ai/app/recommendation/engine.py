"""
Stage 06 - Recommendation Engine

Generates refinery optimization recommendations.

Initial recommendations:
- reduce excess oxygen
- adjust air/fuel ratio
- reduce stack losses

Each recommendation includes:
- recommended_action: string
- confidence_score: float (0-1)
- expected_benefit: float
- operational_rationale: string

Output format:
{
  "recommendation": "Reduce excess oxygen to 4.1%",
  "confidence": 0.87,
  "expected_savings": 1.2,
  "reason": "Stack losses elevated under stable load"
}
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class RecommendationCategory(Enum):
    """Categories of recommendations."""
    REDUCE_EXCESS_OXYGEN = "reduce_excess_oxygen"
    REDUCE_STACK_LOSSES = "reduce_stack_losses"
    OPTIMIZE_AIR_FUEL_RATIO = "optimize_air_fuel_ratio"
    FOULING_REMEDIATION = "fouling_remediation"
    STABILIZE_OPERATION = "stabilize_operation"
    LOAD_OPTIMIZATION = "load_optimization"


@dataclass
class RecommendationConfig:
    """Configuration for recommendation generation."""
    oxygen_optimal_min: float = 3.0
    oxygen_optimal_max: float = 3.5
    stack_temp_target: float = 300.0
    air_fuel_ratio_optimal: float = 5.5
    confidence_base: float = 0.7
    benefit_per_unit_oxygen: float = 0.5  # % efficiency improvement per 1% O2 reduction
    benefit_per_unit_stack_temp: float = 0.02  # % efficiency per degree reduction


@dataclass
class Recommendation:
    """Represents a single recommendation."""
    timestamp: pd.Timestamp
    category: RecommendationCategory
    action: str
    confidence: float
    expected_benefit: float
    rationale: str
    current_value: float
    target_value: float
    priority: str  # "low", "medium", "high", "critical"

    def to_dict(self) -> dict:
        return {
            "timestamp": str(self.timestamp),
            "category": self.category.value,
            "recommendation": self.action,
            "confidence": round(self.confidence, 2),
            "expected_savings": round(self.expected_benefit, 2),
            "reason": self.rationale,
            "current_value": round(self.current_value, 2),
            "target_value": round(self.target_value, 2),
            "priority": self.priority
        }


class RecommendationEngine:
    """Generate optimization recommendations from detected opportunities."""

    def __init__(self, config: Optional[RecommendationConfig] = None):
        self.config = config or RecommendationConfig()
        self._confidence_factors = {
            'regime_stability': 0.15,
            'historical_success': 0.10,
            'data_quality': 0.05
        }

    def estimate_confidence(self, current_value: float, target_value: float,
                           df: pd.DataFrame, idx: pd.Timestamp) -> float:
        """Estimate confidence in recommendation effectiveness."""
        confidence = self.config.confidence_base

        # Stability factor: lower variance = higher confidence
        if 'operational_stability_score' in df.columns:
            stability = df.loc[idx, 'operational_stability_score']
            confidence += (stability / 100) * self._confidence_factors['regime_stability']

        # Data quality: use rolling window consistency
        window_std = df.loc[idx - pd.Timedelta('6h'):idx, 'oxygen'].std() if idx > df.index[0] else 0.5
        if window_std < 0.5:
            confidence += self._confidence_factors['data_quality']

        # Regime factor: normal regime more predictable
        if 'regime' in df.columns and df.loc[idx, 'regime'] == 'normal':
            confidence += self._confidence_factors['historical_success']

        return min(confidence, 0.95)

    def estimate_benefit(self, category: RecommendationCategory,
                        current_value: float, target_value: float) -> float:
        """Estimate expected benefit from recommendation."""
        if category == RecommendationCategory.REDUCE_EXCESS_OXYGEN:
            reduction = current_value - target_value
            return max(0, reduction * self.config.benefit_per_unit_oxygen)
        elif category == RecommendationCategory.REDUCE_STACK_LOSSES:
            reduction = current_value - target_value
            return max(0, reduction * self.config.benefit_per_unit_stack_temp)
        elif category == RecommendationCategory.OPTIMIZE_AIR_FUEL_RATIO:
            ratio_deviation = abs(current_value - self.config.air_fuel_ratio_optimal)
            return max(0, (1 - ratio_deviation / 2) * 0.5)
        elif category == RecommendationCategory.FOULING_REMEDIATION:
            # Benefit from cleaning scales with fouling level
            return current_value * 0.3
        else:
            return 0.2

    def generate_reduce_oxygen_recommendation(self, df: pd.DataFrame,
                                              idx: pd.Timestamp) -> Optional[Recommendation]:
        """Generate recommendation to reduce excess oxygen."""
        oxygen = df.loc[idx, 'oxygen']

        if oxygen <= self.config.oxygen_optimal_max:
            return None  # Already at acceptable level

        target_oxygen = self.config.oxygen_optimal_max

        # Determine action based on magnitude
        reduction_needed = oxygen - target_oxygen
        if reduction_needed > 1.5:
            action = f"Reduce excess oxygen from {oxygen:.1f}% to {target_oxygen:.1f}% - requires significant air flow reduction"
        elif reduction_needed > 0.5:
            action = f"Reduce excess oxygen from {oxygen:.1f}% to {target_oxygen:.1f}% - adjust damper position"
        else:
            action = f"Tighten oxygen control to {target_oxygen:.1f}% - minor adjustment needed"

        rationale = f"Stack losses elevated under current oxygen level. Excess oxygen carries heat up the stack."
        confidence = self.estimate_confidence(oxygen, target_oxygen, df, idx)
        benefit = self.estimate_benefit(RecommendationCategory.REDUCE_EXCESS_OXYGEN, oxygen, target_oxygen)
        priority = "critical" if reduction_needed > 1.5 else "high" if reduction_needed > 0.5 else "medium"

        return Recommendation(
            timestamp=idx,
            category=RecommendationCategory.REDUCE_EXCESS_OXYGEN,
            action=action,
            confidence=confidence,
            expected_benefit=benefit,
            rationale=rationale,
            current_value=oxygen,
            target_value=target_oxygen,
            priority=priority
        )

    def generate_reduce_stack_loss_recommendation(self, df: pd.DataFrame,
                                                  idx: pd.Timestamp) -> Optional[Recommendation]:
        """Generate recommendation to reduce stack heat losses."""
        stack_temp = df.loc[idx, 'stack_temp']

        if stack_temp <= self.config.stack_temp_target * 1.1:
            return None  # Already near acceptable

        target_stack = self.config.stack_temp_target * 1.1

        reduction_needed = stack_temp - target_stack
        if reduction_needed > 50:
            action = f"Reduce stack temperature from {stack_temp:.0f}°C to ~{target_stack:.0f}°C - investigate fouling or heat exchanger issues"
        elif reduction_needed > 20:
            action = f"Reduce stack temperature from {stack_temp:.0f}°C to ~{target_stack:.0f}°C - optimize combustion conditions"
        else:
            action = f"Monitor stack temperature - currently at {stack_temp:.0f}°C"

        rationale = f"Stack temperature elevated indicates heat loss. Recovery potential exists with better heat exchange."
        confidence = self.estimate_confidence(stack_temp, target_stack, df, idx)
        benefit = self.estimate_benefit(RecommendationCategory.REDUCE_STACK_LOSSES, stack_temp, target_stack)
        priority = "critical" if reduction_needed > 50 else "high" if reduction_needed > 20 else "medium"

        return Recommendation(
            timestamp=idx,
            category=RecommendationCategory.REDUCE_STACK_LOSSES,
            action=action,
            confidence=confidence,
            expected_benefit=benefit,
            rationale=rationale,
            current_value=stack_temp,
            target_value=target_stack,
            priority=priority
        )

    def generate_air_fuel_optimization_recommendation(self, df: pd.DataFrame,
                                                      idx: pd.Timestamp) -> Optional[Recommendation]:
        """Generate air-fuel ratio optimization recommendation."""
        if 'air_fuel_ratio' not in df.columns:
            return None

        ratio = df.loc[idx, 'air_fuel_ratio']
        optimal = self.config.air_fuel_ratio_optimal

        if abs(ratio - optimal) < 0.5:
            return None  # Already optimal

        if ratio > optimal:
            action = f"Reduce air-fuel ratio from {ratio:.2f} to {optimal:.2f} - too much excess air"
        else:
            action = f"Increase air-fuel ratio from {ratio:.2f} to {optimal:.2f} - incomplete combustion risk"

        rationale = f"Air-fuel ratio deviation reduces combustion efficiency. Optimal ratio improves heat release."
        confidence = self.estimate_confidence(ratio, optimal, df, idx)
        benefit = self.estimate_benefit(RecommendationCategory.OPTIMIZE_AIR_FUEL_RATIO, ratio, optimal)
        priority = "medium"

        return Recommendation(
            timestamp=idx,
            category=RecommendationCategory.OPTIMIZE_AIR_FUEL_RATIO,
            action=action,
            confidence=confidence,
            expected_benefit=benefit,
            rationale=rationale,
            current_value=ratio,
            target_value=optimal,
            priority=priority
        )

    def generate_fouling_remediation_recommendation(self, df: pd.DataFrame,
                                                    idx: pd.Timestamp) -> Optional[Recommendation]:
        """Generate fouling remediation recommendation."""
        fouling = df.loc[idx, 'fouling_index']
        threshold = 0.7

        if fouling < threshold:
            return None

        target_fouling = threshold * 0.8

        if fouling > 0.85:
            action = f"Critical fouling level ({fouling:.2f}) - schedule immediate cleaning"
        elif fouling > 0.8:
            action = f"Elevated fouling ({fouling:.2f}) - plan cleaning within 2 weeks"
        else:
            action = f"Fouling increasing ({fouling:.2f}) - schedule routine cleaning"

        rationale = f"Fouling reduces heat transfer efficiency and increases fuel consumption. Cleaning restores performance."
        confidence = self.estimate_confidence(fouling, target_fouling, df, idx)
        benefit = self.estimate_benefit(RecommendationCategory.FOULING_REMEDIATION, fouling, target_fouling)
        priority = "critical" if fouling > 0.85 else "high"

        return Recommendation(
            timestamp=idx,
            category=RecommendationCategory.FOULING_REMEDIATION,
            action=action,
            confidence=confidence,
            expected_benefit=benefit,
            rationale=rationale,
            current_value=fouling,
            target_value=target_fouling,
            priority=priority
        )

    def generate_stabilization_recommendation(self, df: pd.DataFrame,
                                              idx: pd.Timestamp) -> Optional[Recommendation]:
        """Generate operational stabilization recommendation."""
        if 'operational_stability_score' not in df.columns:
            return None

        stability = df.loc[idx, 'operational_stability_score']

        if stability > 70:
            return None  # Already stable

        target_stability = 80

        if stability < 30:
            action = f"Critical instability detected (score: {stability:.0f}) - review control parameters immediately"
        elif stability < 50:
            action = f"Stability below target ({stability:.0f}) - investigate cause and adjust setpoints"
        else:
            action = f"Stability marginal ({stability:.0f}) - fine-tune control loops"

        rationale = f"Operational instability increases maintenance needs and reduces equipment life. Stabilization improves efficiency."
        confidence = 0.75  # Stability recommendations always have moderate confidence
        benefit = (target_stability - stability) / 100 * 0.5
        priority = "critical" if stability < 30 else "high" if stability < 50 else "medium"

        return Recommendation(
            timestamp=idx,
            category=RecommendationCategory.STABILIZE_OPERATION,
            action=action,
            confidence=confidence,
            expected_benefit=benefit,
            rationale=rationale,
            current_value=stability,
            target_value=target_stability,
            priority=priority
        )

    def generate_all_recommendations(self, df: pd.DataFrame) -> List[Recommendation]:
        """Generate recommendations for all timesteps with opportunities."""
        logger.info("Starting recommendation generation")

        recommendations = []

        generators = [
            self.generate_reduce_oxygen_recommendation,
            self.generate_reduce_stack_loss_recommendation,
            self.generate_air_fuel_optimization_recommendation,
            self.generate_fouling_remediation_recommendation,
            self.generate_stabilization_recommendation
        ]

        # Only generate for timesteps with detected opportunities
        # Use detection results to filter
        detection_path = Path("outputs/detection/opportunity_scores.parquet")
        if detection_path.exists():
            detection_results = pd.read_parquet(detection_path)
            opportunity_mask = detection_results['opportunity_score'] > 25
            candidate_indices = detection_results.index[opportunity_mask]
        else:
            candidate_indices = df.index

        for idx in candidate_indices:
            for generator in generators:
                rec = generator(df, idx)
                if rec:
                    recommendations.append(rec)

        logger.info(f"Generated {len(recommendations)} recommendations")
        return recommendations

    def generate_recommendation_summary(self, recommendations: List[Recommendation]) -> dict:
        """Generate summary statistics for recommendations."""
        if not recommendations:
            return {"total": 0}

        df_recs = pd.DataFrame([r.to_dict() for r in recommendations])

        summary = {
            'total': len(recommendations),
            'by_category': df_recs['category'].value_counts().to_dict(),
            'by_priority': df_recs['priority'].value_counts().to_dict(),
            'avg_confidence': df_recs['confidence'].mean(),
            'avg_expected_benefit': df_recs['expected_savings'].mean(),
            'high_confidence_count': (df_recs['confidence'] > 0.8).sum(),
            'high_benefit_count': (df_recs['expected_savings'] > 0.5).sum()
        }

        return summary


def export_recommendations(recommendations: List[Recommendation], output_dir: Path) -> dict:
    """Export recommendations to files."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if not recommendations:
        return {"total": 0}

    df_recs = pd.DataFrame([r.to_dict() for r in recommendations])

    # Export full recommendations
    df_recs.to_csv(output_dir / "recommendations.csv", index=False)

    # Summary
    summary = {
        'total_recommendations': len(recommendations),
        'by_priority': df_recs['priority'].value_counts().to_dict(),
        'by_category': df_recs['category'].value_counts().to_dict(),
        'avg_confidence': float(df_recs['confidence'].mean()),
        'avg_expected_benefit': float(df_recs['expected_savings'].mean())
    }

    import yaml
    with open(output_dir / "recommendation_summary.yaml", 'w') as f:
        yaml.dump(summary, f, default_flow_style=False)

    logger.info(f"Exported {len(recommendations)} recommendations to {output_dir}")

    return summary


if __name__ == "__main__":
    from pathlib import Path

    # Load feature data
    features_dir = Path("outputs/features")
    df = pd.read_parquet(features_dir / "engineered_features.parquet")

    # Generate recommendations
    engine = RecommendationEngine()
    recommendations = engine.generate_all_recommendations(df)

    # Export
    summary = export_recommendations(recommendations, Path("outputs/recommendation"))

    print("\n=== Recommendation Summary ===")
    print(f"Total recommendations: {summary['total_recommendations']}")
    print(f"\nBy Priority:")
    for k, v in summary['by_priority'].items():
        print(f"  {k}: {v}")
    print(f"\nBy Category:")
    for k, v in summary['by_category'].items():
        print(f"  {k}: {v}")
    print(f"\nAverage confidence: {summary['avg_confidence']:.2f}")
    print(f"Average expected benefit: {summary['avg_expected_benefit']:.2f}")

    # Sample recommendations
    print("\n=== Sample Recommendations ===")
    sample_recs = pd.DataFrame([r.to_dict() for r in recommendations[:5]])
    print(sample_recs[['timestamp', 'category', 'recommendation', 'confidence', 'expected_savings']].to_string())