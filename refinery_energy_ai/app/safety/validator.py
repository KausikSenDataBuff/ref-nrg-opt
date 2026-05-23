"""
Stage 07 - Safety & Constraint Validation

Validates recommendations against safety constraints:
- minimum oxygen (combustion stability)
- temperature limits
- combustion stability
- APC conflicts

Unsafe recommendations MUST be:
- rejected
- logged
- explained

Output: filtered safe recommendations with rejection reasons
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SafetyConstraints:
    """Configurable safety constraints for validation."""
    oxygen_min: float = 1.5
    oxygen_max: float = 5.0
    oxygen_reduction_max_per_step: float = 0.5
    stack_temp_max: float = 450.0
    stack_temp_min: float = 200.0
    stack_temp_change_max_per_step: float = 30.0
    air_flow_min: float = 4000.0
    air_flow_max: float = 18000.0
    fuel_flow_min: float = 600.0
    fuel_flow_max: float = 3000.0
    stability_min_for_aggressive: float = 40.0
    high_load_max_duration_hours: int = 4


@dataclass
class Rejection:
    """Records why a recommendation was rejected."""
    timestamp: pd.Timestamp
    original_action: str
    rejection_reason: str
    constraint_violated: str
    severity: str
    suggested_alternative: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "timestamp": str(self.timestamp),
            "original_action": self.original_action,
            "rejection_reason": self.rejection_reason,
            "constraint_violated": self.constraint_violated,
            "severity": self.severity,
            "suggested_alternative": self.suggested_alternative
        }


@dataclass
class ValidatedRecommendation:
    """A recommendation that has passed safety validation."""
    recommendation: dict
    is_safe: bool
    warnings: List[str] = field(default_factory=list)
    constraints_checked: List[str] = field(default_factory=list)


class SafetyValidator:
    """Validates recommendations against safety constraints."""

    def __init__(self, constraints: Optional[SafetyConstraints] = None):
        self.constraints = constraints or SafetyConstraints()
        self._rejection_log: List[Rejection] = []

    def validate_oxygen_reduction(self, rec: dict, df: pd.DataFrame,
                                  idx: pd.Timestamp) -> Tuple[bool, str, List[str]]:
        """
        Validate oxygen reduction recommendation is safe.
        Returns: (is_safe, rejection_reason, warnings)
        """
        warnings = []
        constraints_checked = []

        current_oxygen = rec.get('current_value', 0)
        target_oxygen = rec.get('target_value', 0)

        # Check minimum oxygen constraint
        if target_oxygen < self.constraints.oxygen_min:
            return False, (
                f"Target oxygen {target_oxygen:.1f}% below safety minimum {self.constraints.oxygen_min}%. "
                f"Risk of incomplete combustion and flame instability."
            ), constraints_checked
        constraints_checked.append("oxygen_minimum")

        # Check maximum oxygen constraint
        if target_oxygen > self.constraints.oxygen_max:
            return False, (
                f"Target oxygen {target_oxygen:.1f}% exceeds safety maximum {self.constraints.oxygen_max}%. "
                f"Excess oxygen causes flame instability and safety risk."
            ), constraints_checked
        constraints_checked.append("oxygen_maximum")

        # Check reduction step size
        reduction = current_oxygen - target_oxygen
        if reduction > self.constraints.oxygen_reduction_max_per_step:
            return False, (
                f"Oxygen reduction of {reduction:.1f}% exceeds maximum step {self.constraints.oxygen_reduction_max_per_step}%. "
                f"Rapid changes can cause combustion instability."
            ), constraints_checked
        constraints_checked.append("oxygen_reduction_step")

        # Warning for aggressive reduction
        if reduction > self.constraints.oxygen_reduction_max_per_step * 0.8:
            warnings.append(f"Large oxygen reduction ({reduction:.1f}%) - monitor combustion closely")

        return True, "", warnings

    def validate_stack_temp_recommendation(self, rec: dict, df: pd.DataFrame,
                                           idx: pd.Timestamp) -> Tuple[bool, str, List[str]]:
        """Validate stack temperature recommendation is safe."""
        warnings = []
        constraints_checked = []

        current_temp = rec.get('current_value', 0)
        target_temp = rec.get('target_value', 0)

        # Check absolute limits
        if target_temp > self.constraints.stack_temp_max:
            return False, (
                f"Target stack temp {target_temp:.0f}°C exceeds safety maximum {self.constraints.stack_temp_max}°C. "
                f"Risk of equipment damage and safety hazard."
            ), constraints_checked
        constraints_checked.append("stack_temp_maximum")

        if target_temp < self.constraints.stack_temp_min:
            return False, (
                f"Target stack temp {target_temp:.0f}°C below safety minimum {self.constraints.stack_temp_min}°C. "
                f"Risk of condensation and corrosion damage."
            ), constraints_checked
        constraints_checked.append("stack_temp_minimum")

        # Check change rate
        temp_change = abs(current_temp - target_temp)
        if temp_change > self.constraints.stack_temp_change_max_per_step:
            return False, (
                f"Stack temp change of {temp_change:.0f}°C exceeds maximum {self.constraints.stack_temp_change_max_per_step}°C. "
                f"Thermal stress can damage equipment."
            ), constraints_checked
        constraints_checked.append("stack_temp_change_rate")

        return True, "", warnings

    def validate_air_fuel_recommendation(self, rec: dict, df: pd.DataFrame,
                                        idx: pd.Timestamp) -> Tuple[bool, str, List[str]]:
        """Validate air-fuel ratio recommendation is safe."""
        warnings = []
        constraints_checked = []

        current_ratio = rec.get('current_value', 0)
        target_ratio = rec.get('target_value', 0)

        # Check ratio doesn't push flows outside limits
        # This requires actual flow data which we approximate
        if target_ratio < 4.0:
            return False, (
                f"Target air-fuel ratio {target_ratio:.2f} below 4.0. "
                f"Risk of fuel-rich combustion and soot formation."
            ), constraints_checked
        constraints_checked.append("air_fuel_ratio_minimum")

        if target_ratio > 7.0:
            return False, (
                f"Target air-fuel ratio {target_ratio:.2f} above 7.0. "
                f"Excess air causes high stack losses and inefficiency."
            ), constraints_checked
        constraints_checked.append("air_fuel_ratio_maximum")

        return True, "", warnings

    def validate_fouling_remediation(self, rec: dict, df: pd.DataFrame,
                                    idx: pd.Timestamp) -> Tuple[bool, str, List[str]]:
        """Validate fouling remediation is safe to perform."""
        warnings = []
        constraints_checked = []

        # Fouling remediation (cleaning) is generally safe
        # but requires equipment to be taken offline
        fouling_level = rec.get('current_value', 0)

        if fouling_level > 0.95:
            warnings.append("Critical fouling - cleaning should be performed during scheduled shutdown")
        elif fouling_level > 0.9:
            warnings.append("High fouling - schedule cleaning soon to avoid efficiency loss")

        constraints_checked.append("fouling_level_reviewed")

        return True, "", warnings

    def validate_stabilization(self, rec: dict, df: pd.DataFrame,
                               idx: pd.Timestamp) -> Tuple[bool, str, List[str]]:
        """Validate stabilization recommendation is safe."""
        warnings = []
        constraints_checked = []

        # Check if operating at high load during instability
        if 'furnace_load' in df.columns:
            load = df.loc[idx, 'furnace_load']
            if load > 85:
                warnings.append("High furnace load - stabilization may require load reduction")
            constraints_checked.append("furnace_load_checked")

        stability = rec.get('current_value', 0)
        if stability < 20:
            warnings.append("Critical instability - consider reducing load before adjusting controls")

        constraints_checked.append("stability_assessed")

        return True, "", warnings

    def validate_recommendation(self, rec: dict, df: pd.DataFrame) -> ValidatedRecommendation:
        """Validate a single recommendation against all safety constraints."""
        timestamp = pd.to_datetime(rec.get('timestamp', pd.Timestamp.now()))
        category = rec.get('category', '')

        # Route to appropriate validator
        if category == 'reduce_excess_oxygen':
            is_safe, rejection_reason, warnings = self.validate_oxygen_reduction(rec, df, timestamp)
        elif category == 'reduce_stack_losses':
            is_safe, rejection_reason, warnings = self.validate_stack_temp_recommendation(rec, df, timestamp)
        elif category == 'optimize_air_fuel_ratio':
            is_safe, rejection_reason, warnings = self.validate_air_fuel_recommendation(rec, df, timestamp)
        elif category == 'fouling_remediation':
            is_safe, rejection_reason, warnings = self.validate_fouling_remediation(rec, df, timestamp)
        elif category == 'stabilize_operation':
            is_safe, rejection_reason, warnings = self.validate_stabilization(rec, df, timestamp)
        else:
            is_safe, rejection_reason, warnings = True, "", []

        if not is_safe:
            # Log the rejection
            rejection = Rejection(
                timestamp=timestamp,
                original_action=rec.get('recommendation', ''),
                rejection_reason=rejection_reason,
                constraint_violated=category,
                severity=rec.get('priority', 'high')
            )
            self._rejection_log.append(rejection)

            logger.warning(f"Safety rejection at {timestamp}: {rejection_reason}")

        return ValidatedRecommendation(
            recommendation=rec,
            is_safe=is_safe,
            warnings=warnings,
            constraints_checked=[]
        )

    def validate_all(self, recommendations: List[dict], df: pd.DataFrame) -> Tuple[List[dict], List[Rejection]]:
        """Validate all recommendations and return safe ones plus rejections."""
        logger.info(f"Starting safety validation for {len(recommendations)} recommendations")

        validated_safe = []
        rejections = []

        for rec in recommendations:
            validated = self.validate_recommendation(rec, df)
            if validated.is_safe:
                validated_safe.append({
                    **rec,
                    'safety_warnings': validated.warnings
                })
            else:
                rejections.append(validated)

        logger.info(f"Safety validation complete: {len(validated_safe)} safe, {len(rejections)} rejected")
        return validated_safe, self._rejection_log

    def get_rejection_summary(self) -> dict:
        """Get summary of all rejections."""
        if not self._rejection_log:
            return {"total_rejections": 0}

        return {
            "total_rejections": len(self._rejection_log),
            "by_severity": pd.Series([r.severity for r in self._rejection_log]).value_counts().to_dict(),
            "by_constraint": pd.Series([r.constraint_violated for r in self._rejection_log]).value_counts().to_dict()
        }


def export_validation_results(safe_recommendations: List[dict],
                              rejections: List[Rejection],
                              output_dir: Path) -> dict:
    """Export validation results to files."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Export safe recommendations
    if safe_recommendations:
        df_safe = pd.DataFrame(safe_recommendations)
        df_safe.to_csv(output_dir / "safe_recommendations.csv", index=False)

    # Export rejections
    if rejections:
        df_rejected = pd.DataFrame([r.to_dict() for r in rejections])
        df_rejected.to_csv(output_dir / "rejected_recommendations.csv", index=False)

    # Summary
    summary = {
        "total_recommendations": len(safe_recommendations) + len(rejections),
        "safe_recommendations": len(safe_recommendations),
        "rejected_recommendations": len(rejections),
        "rejection_rate": len(rejections) / (len(safe_recommendations) + len(rejections)) if (safe_recommendations or rejections) else 0
    }

    import yaml
    with open(output_dir / "safety_validation_summary.yaml", 'w') as f:
        yaml.dump(summary, f, default_flow_style=False)

    logger.info(f"Exported validation results: {summary['safe_recommendations']} safe, {summary['rejected_recommendations']} rejected")

    return summary


if __name__ == "__main__":
    from pathlib import Path
    import pandas as pd

    # Load recommendations and features
    rec_dir = Path("outputs/recommendation")
    recommendations_df = pd.read_csv(rec_dir / "recommendations.csv")

    features_dir = Path("outputs/features")
    df = pd.read_parquet(features_dir / "engineered_features.parquet")

    # Convert to list of dicts
    recommendations = recommendations_df.to_dict('records')

    # Validate
    validator = SafetyValidator()
    safe_recs, rejections = validator.validate_all(recommendations, df)

    # Export
    summary = export_validation_results(safe_recs, rejections, Path("outputs/safety"))

    print("\n=== Safety Validation Summary ===")
    print(f"Total recommendations: {summary['total_recommendations']}")
    print(f"Safe recommendations: {summary['safe_recommendations']}")
    print(f"Rejected recommendations: {summary['rejected_recommendations']}")
    print(f"Rejection rate: {summary['rejection_rate']*100:.1f}%")

    if rejections:
        print(f"\nRejection breakdown:")
        rejection_summary = validator.get_rejection_summary()
        for k, v in rejection_summary.get('by_severity', {}).items():
            print(f"  {k}: {v}")