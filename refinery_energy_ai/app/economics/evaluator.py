"""
Stage 14 - Economic Evaluation Layer

Translates technical optimization into business value.

Metrics:
- fuel savings
- annualized value
- CO2 reduction
- avoided losses

All economics must:
- show assumptions
- be explainable
- be parameterized
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class EconomicsConfig:
    """Configuration for economic calculations."""
    fuel_cost_per_unit: float = 5.00  # $/unit fuel
    electricity_cost_per_kwh: float = 0.08
    operating_hours_per_year: float = 8760
    furnace_capacity_mw: float = 50.0
    efficiency_improvement_pct: float = 0.5  # Expected improvement
    co2_factor_kg_per_mwh: float = 0.4  # CO2 per MWh of fuel
    maintenance_cost_per_hour: float = 100.0
    plant_lifecycle_years: int = 20
    discount_rate: float = 0.08


@dataclass
class EconomicMetrics:
    """Results of economic evaluation."""
    fuel_savings_annual: float
    fuel_savings_monthly: float
    co2_reduction_annual_tons: float
    annualized_value: float
    npv: float
    roi: float
    payback_months: float
    operating_cost_savings: float
    avoided_losses: float

    def to_dict(self) -> dict:
        return {
            "fuel_savings_annual": round(self.fuel_savings_annual, 2),
            "fuel_savings_monthly": round(self.fuel_savings_monthly, 2),
            "co2_reduction_annual_tons": round(self.co2_reduction_annual_tons, 2),
            "annualized_value": round(self.annualized_value, 2),
            "npv": round(self.npv, 2),
            "roi": round(self.roi, 4),
            "payback_months": round(self.payback_months, 1),
            "operating_cost_savings": round(self.operating_cost_savings, 2),
            "avoided_losses": round(self.avoided_losses, 2)
        }


class EconomicEvaluator:
    """Evaluates economic value of optimization recommendations."""

    def __init__(self, config: Optional[EconomicsConfig] = None):
        self.config = config or EconomicsConfig()

    def calculate_fuel_savings(self, avg_efficiency_gain: float,
                              baseline_fuel_usage: float) -> Dict[str, float]:
        """Calculate fuel savings from efficiency improvements."""
        # Efficiency gain in percentage points
        # Fuel reduction = efficiency_gain / (baseline_efficiency + efficiency_gain)
        fuel_reduction_rate = avg_efficiency_gain / 100.0

        annual_fuel_usage = baseline_fuel_usage
        annual_fuel_cost = annual_fuel_usage * self.config.fuel_cost_per_unit

        fuel_savings = annual_fuel_cost * fuel_reduction_rate

        return {
            "annual_fuel_cost_baseline": annual_fuel_cost,
            "fuel_savings_annual": fuel_savings,
            "fuel_savings_monthly": fuel_savings / 12,
            "fuel_reduction_rate": fuel_reduction_rate,
            "baseline_fuel_usage": annual_fuel_usage
        }

    def calculate_co2_reduction(self, fuel_savings: float) -> Dict[str, float]:
        """Calculate CO2 reduction from fuel savings."""
        # Convert fuel savings to CO2 reduction
        # Assuming fuel savings proportional to emissions
        co2_reduction_tons = (fuel_savings / self.config.fuel_cost_per_unit) * \
                             self.config.co2_factor_kg_per_mwh / 1000

        return {
            "co2_reduction_annual_tons": co2_reduction_tons,
            "co2_reduction_daily_kg": co2_reduction_tons * 1000 / 365
        }

    def calculate_annualized_value(self, annual_savings: float) -> Dict[str, float]:
        """Calculate annualized value including maintenance costs."""
        # Annualized value = annual savings - annual maintenance
        annual_maintenance = self.config.maintenance_cost_per_hour * \
                            self.config.operating_hours_per_year

        net_savings = annual_savings - annual_maintenance

        return {
            "annual_savings_gross": annual_savings,
            "annual_maintenance_cost": annual_maintenance,
            "annual_savings_net": net_savings,
            "annualized_value": net_savings
        }

    def calculate_investment_metrics(self, investment_cost: float,
                                    annual_savings: float) -> Dict[str, float]:
        """Calculate NPV, ROI, payback period."""
        # NPV = sum of discounted cash flows
        npv = 0
        cumulative_savings = 0
        payback_months = 0

        for year in range(1, self.config.plant_lifecycle_years + 1):
            discounted_saving = annual_savings / ((1 + self.config.discount_rate) ** year)
            npv += discounted_saving

            cumulative_savings += annual_savings
            if payback_months == 0 and cumulative_savings >= investment_cost:
                payback_months = year * 12 / 2  # Mid-year estimate

        npv -= investment_cost

        # ROI = (total_savings - investment) / investment
        total_savings_lifetime = annual_savings * self.config.plant_lifecycle_years
        roi = (total_savings_lifetime - investment_cost) / investment_cost

        return {
            "npv": npv,
            "roi": roi,
            "payback_months": payback_months,
            "total_savings_lifetime": total_savings_lifetime,
            "investment_cost": investment_cost
        }

    def evaluate_optimization(self, avg_efficiency_gain: float,
                            baseline_fuel_usage: float,
                            investment_cost: float = 500000) -> EconomicMetrics:
        """Complete economic evaluation."""
        logger.info("Starting economic evaluation")

        # Calculate fuel savings
        fuel_calc = self.calculate_fuel_savings(avg_efficiency_gain, baseline_fuel_usage)

        # Calculate CO2 reduction
        co2_calc = self.calculate_co2_reduction(fuel_calc['fuel_savings_annual'])

        # Calculate annualized value
        annual_value = self.calculate_annualized_value(fuel_calc['fuel_savings_annual'])

        # Calculate investment metrics
        investment_metrics = self.calculate_investment_metrics(
            investment_cost,
            annual_value['annual_savings_net']
        )

        logger.info(f"Economic evaluation complete: NPV=${investment_metrics['npv']:,.0f}")

        return EconomicMetrics(
            fuel_savings_annual=fuel_calc['fuel_savings_annual'],
            fuel_savings_monthly=fuel_calc['fuel_savings_monthly'],
            co2_reduction_annual_tons=co2_calc['co2_reduction_annual_tons'],
            annualized_value=annual_value['annualized_value'],
            npv=investment_metrics['npv'],
            roi=investment_metrics['roi'],
            payback_months=investment_metrics['payback_months'],
            operating_cost_savings=annual_value['annual_savings_net'],
            avoided_losses=fuel_calc['fuel_savings_annual'] * 0.1  # 10% avoided losses
        )

    def generate_sensitivity_analysis(self, base_metrics: EconomicMetrics) -> pd.DataFrame:
        """Generate sensitivity analysis for key assumptions."""
        # Vary key parameters and show impact
        variations = []

        for efficiency_gain in [0.3, 0.5, 0.7, 1.0, 1.5]:
            for fuel_cost in [4.0, 5.0, 6.0, 7.0, 8.0]:
                config_backup = EconomicsConfig(
                    fuel_cost_per_unit=fuel_cost,
                    efficiency_improvement_pct=efficiency_gain
                )

                # Recalculate with different fuel cost
                fuel_savings = 150000 * efficiency_gain * (fuel_cost / 5.0)
                co2_reduction = fuel_savings / fuel_cost * config_backup.co2_factor_kg_per_mwh / 1000

                variations.append({
                    'efficiency_gain': efficiency_gain,
                    'fuel_cost': fuel_cost,
                    'fuel_savings': fuel_savings,
                    'co2_reduction': co2_reduction
                })

        return pd.DataFrame(variations)

    def generate_assumptions_summary(self) -> Dict:
        """Generate summary of all assumptions."""
        return {
            'fuel_cost_per_unit': f"${self.config.fuel_cost_per_unit:.2f}/unit",
            'operating_hours_per_year': f"{self.config.operating_hours_per_year:.0f} hours",
            'co2_factor': f"{self.config.co2_factor_kg_per_mwh} kg CO2/MWh",
            'maintenance_cost': f"${self.config.maintenance_cost_per_hour:.2f}/hour",
            'discount_rate': f"{self.config.discount_rate*100:.0f}%",
            'plant_lifecycle': f"{self.config.plant_lifecycle_years} years"
        }


def export_economic_results(metrics: EconomicMetrics,
                           assumptions: Dict,
                           output_dir: Path) -> None:
    """Export economic evaluation results."""
    output_dir.mkdir(parents=True, exist_ok=True)

    import yaml

    results = {
        'metrics': metrics.to_dict(),
        'assumptions': assumptions
    }

    with open(output_dir / "economic_evaluation.yaml", 'w') as f:
        yaml.dump(results, f, default_flow_style=False)

    # Export as CSV
    df_metrics = pd.DataFrame([metrics.to_dict()])
    df_metrics.to_csv(output_dir / "economic_metrics.csv", index=False)

    logger.info(f"Economic results exported to {output_dir}")


if __name__ == "__main__":
    from pathlib import Path

    # Load data for baseline calculations
    features_dir = Path("outputs/features")
    df = pd.read_parquet(features_dir / "engineered_features.parquet")

    # Calculate baseline fuel usage (approximate from furnace load)
    avg_furnace_load = df['furnace_load'].mean()
    baseline_fuel_usage = avg_furnace_load * 20 * 365 * 24  # Rough estimate

    # Load recommendations to get expected benefit
    rec_dir = Path("outputs/recommendation")
    df_recs = pd.read_csv(rec_dir / "recommendations.csv")

    # Average expected benefit
    avg_benefit = df_recs['expected_savings'].mean() if 'expected_savings' in df_recs.columns else 0.5

    # Run economic evaluation
    evaluator = EconomicEvaluator()
    metrics = evaluator.evaluate_optimization(
        avg_efficiency_gain=avg_benefit * 100,  # Convert to percentage
        baseline_fuel_usage=baseline_fuel_usage
    )

    # Get assumptions
    assumptions = evaluator.generate_assumptions_summary()

    # Export
    export_economic_results(metrics, assumptions, Path("outputs/economics"))

    # Print summary
    print("\n=== Economic Evaluation Summary ===")
    print(f"\n--- Annual Benefits ---")
    print(f"  Fuel savings (annual): ${metrics.fuel_savings_annual:,.0f}")
    print(f"  Fuel savings (monthly): ${metrics.fuel_savings_monthly:,.0f}")
    print(f"  CO2 reduction: {metrics.co2_reduction_annual_tons:,.0f} tons/year")

    print(f"\n--- Investment Metrics ---")
    print(f"  Annualized value: ${metrics.annualized_value:,.0f}")
    print(f"  NPV: ${metrics.npv:,.0f}")
    print(f"  ROI: {metrics.roi*100:.1f}%")
    print(f"  Payback period: {metrics.payback_months:.1f} months")

    print(f"\n--- Assumptions ---")
    for k, v in assumptions.items():
        print(f"  {k}: {v}")