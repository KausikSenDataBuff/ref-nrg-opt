"""
Stage 15 - End-to-End Pipeline (Lightweight Version)

Runs the pipeline by chaining existing outputs:
Data → Features → Detection → Recommendation → Safety → Operator
→ Reward → A/B Test → RL → Orchestration → Dashboard → Economics

This version uses pre-generated data to demonstrate the full closed loop.
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class EndToEndPipeline:
    """Executes the complete refinery optimization pipeline using existing outputs."""

    def __init__(self):
        self.stages_completed: List[str] = []
        self.stage_outputs: Dict[str, any] = {}
        self.results_summary: Dict = {}

    def load_existing_data(self) -> bool:
        """Load existing generated data."""
        logger.info("Loading existing data from outputs/")

        # Load features
        features_path = Path("outputs/features/engineered_features.parquet")
        if features_path.exists():
            self.stage_outputs["features"] = pd.read_parquet(features_path)
            logger.info(f"Loaded features: {self.stage_outputs['features'].shape}")
        else:
            logger.warning("Features not found")
            return False

        # Load detection results
        detection_path = Path("outputs/detection/opportunity_scores.parquet")
        if detection_path.exists():
            self.stage_outputs["opportunities"] = pd.read_parquet(detection_path)
            logger.info(f"Loaded opportunities: {len(self.stage_outputs['opportunities'])} rows")
        else:
            logger.warning("Detection results not found")

        # Load recommendations
        rec_path = Path("outputs/recommendation/recommendations.csv")
        if rec_path.exists():
            self.stage_outputs["recommendations"] = pd.read_csv(rec_path)
            logger.info(f"Loaded recommendations: {len(self.stage_outputs['recommendations'])}")
        else:
            logger.warning("Recommendations not found")

        # Load safety results
        safety_path = Path("outputs/safety/safe_recommendations.csv")
        if safety_path.exists():
            self.stage_outputs["safe_recommendations"] = pd.read_csv(safety_path)
            logger.info(f"Loaded safe recommendations: {len(self.stage_outputs['safe_recommendations'])}")
        else:
            logger.warning("Safety results not found")

        # Load operator responses
        operator_path = Path("outputs/operator/simulated_responses.csv")
        if operator_path.exists():
            self.stage_outputs["responses"] = pd.read_csv(operator_path)
            logger.info(f"Loaded responses: {len(self.stage_outputs['responses'])}")
        else:
            logger.warning("Operator responses not found")

        # Load rewards
        rewards_path = Path("outputs/rewards/reward_results.csv")
        if rewards_path.exists():
            self.stage_outputs["rewards"] = pd.read_csv(rewards_path)
            logger.info(f"Loaded rewards: {len(self.stage_outputs['rewards'])}")
        else:
            logger.warning("Rewards not found")

        # Load A/B results
        ab_path = Path("outputs/experimentation/ab_test_scorecard.yaml")
        if ab_path.exists():
            import yaml
            try:
                with open(ab_path) as f:
                    self.stage_outputs["ab_results"] = yaml.safe_load(f)
                logger.info("Loaded A/B results")
            except yaml.constructor.ConstructorError:
                logger.warning("A/B results have numpy types, skipping")
                self.stage_outputs["ab_results"] = {}
        else:
            logger.warning("A/B results not found")

        # Load learning results
        learning_path = Path("outputs/learning/learning_evaluation.yaml")
        if learning_path.exists():
            import yaml
            try:
                with open(learning_path) as f:
                    self.stage_outputs["learning"] = yaml.safe_load(f)
                logger.info("Loaded learning results")
            except yaml.constructor.ConstructorError:
                logger.warning("Learning results have numpy types, skipping")
                self.stage_outputs["learning"] = {}
        else:
            logger.warning("Learning results not found")

        return True

    def run_orchestration(self):
        """Stage: Decision Orchestration"""
        logger.info("=" * 60)
        logger.info("STAGE: Decision Orchestration")
        logger.info("=" * 60)

        from app.orchestration.engine import DecisionOrchestrationEngine, export_orchestration_results
        import pandas as pd

        engine = DecisionOrchestrationEngine()
        features = self.stage_outputs.get("features")
        if features is not None and len(features) > 0:
            sample_row = features.iloc[0]
            input_data = {
                "oxygen": float(sample_row.get("oxygen", 3.5)),
                "stack_temp": float(sample_row.get("stack_temp", 300)),
                "furnace_load": float(sample_row.get("furnace_load", 70)),
                "fouling_index": float(sample_row.get("fouling_index", 0.5)),
                "regime": str(sample_row.get("regime", "normal"))
            }
            context = engine.execute_decision(pd.Timestamp.now(), input_data)
            trace = engine.get_execution_trace()
            export_orchestration_results(context, trace, Path("outputs/orchestration"))
            self.stages_completed.append("orchestration")
            logger.info("Orchestration complete")
        else:
            logger.warning("No features available for orchestration")

    def run_dashboards(self):
        """Stage: Dashboard Generation"""
        logger.info("=" * 60)
        logger.info("STAGE: Dashboard Generation")
        logger.info("=" * 60)

        from app.visualization.dashboards import generate_dashboards

        files = generate_dashboards(Path("outputs/visualization"))
        self.stages_completed.append("dashboards")
        logger.info(f"Generated {len(files)} dashboards")

    def run_economics(self):
        """Stage: Economic Evaluation"""
        logger.info("=" * 60)
        logger.info("STAGE: Economic Evaluation")
        logger.info("=" * 60)

        from app.economics.evaluator import EconomicEvaluator, export_economic_results

        avg_benefit = 0.5
        if "recommendations" in self.stage_outputs:
            recs = self.stage_outputs["recommendations"]
            if len(recs) > 0 and "expected_savings" in recs.columns:
                avg_benefit = recs["expected_savings"].mean()

        evaluator = EconomicEvaluator()
        metrics = evaluator.evaluate_optimization(
            avg_efficiency_gain=avg_benefit * 100,
            baseline_fuel_usage=30000000
        )
        assumptions = evaluator.generate_assumptions_summary()
        export_economic_results(metrics, assumptions, Path("outputs/economics"))

        self.stage_outputs["economics"] = metrics.to_dict()
        self.stages_completed.append("economics")
        logger.info(f"Economic evaluation complete. NPV: ${metrics.npv:,.0f}")

    def generate_pipeline_summary(self) -> Dict:
        """Generate summary of pipeline execution."""
        summary = {
            "execution_time": datetime.now().isoformat(),
            "stages_orchestrated": self.stages_completed,
            "data_summary": {},
            "recommendation_summary": {},
            "economic_summary": self.stage_outputs.get("economics", {})
        }

        # Data summary
        if "features" in self.stage_outputs:
            features = self.stage_outputs["features"]
            summary["data_summary"] = {
                "total_timesteps": len(features),
                "features_generated": features.shape[1],
                "date_range": f"{features.index[0]} to {features.index[-1]}"
            }

        # Recommendation summary
        if "safe_recommendations" in self.stage_outputs:
            safe = self.stage_outputs["safe_recommendations"]
            summary["recommendation_summary"] = {
                "total_recommendations": len(safe),
                "high_priority": (safe["priority"].isin(["high", "critical"])).sum() if "priority" in safe.columns else 0
            }

        return summary

    def run_full_pipeline(self):
        """Execute pipeline stages in sequence."""
        logger.info("=" * 60)
        logger.info("STARTING END-TO-END PIPELINE (Simplified)")
        logger.info(f"Start time: {datetime.now()}")
        logger.info("=" * 60)

        pipeline_start = datetime.now()

        # Load existing data
        if not self.load_existing_data():
            logger.error("Failed to load required data")
            return

        # Run remaining stages
        self.run_orchestration()
        self.run_dashboards()
        self.run_economics()

        pipeline_end = datetime.now()
        duration = (pipeline_end - pipeline_start).total_seconds()

        # Generate summary
        self.results_summary = self.generate_pipeline_summary()
        self.results_summary["duration_seconds"] = duration

        logger.info("=" * 60)
        logger.info("PIPELINE COMPLETE")
        logger.info(f"Duration: {duration:.1f} seconds")
        logger.info(f"Stages orchestrated: {len(self.stages_completed)}")
        logger.info("=" * 60)

        return self.results_summary


def run_e2e_pipeline():
    """Run the end-to-end pipeline."""
    pipeline = EndToEndPipeline()
    results = pipeline.run_full_pipeline()
    return results


if __name__ == "__main__":
    results = run_e2e_pipeline()

    print("\n" + "=" * 60)
    print("END-TO-END PIPELINE EXECUTION COMPLETE")
    print("=" * 60)

    if results:
        print(f"\nStages orchestrated: {len(results.get('stages_orchestrated', []))}")
        for stage in results.get('stages_orchestrated', []):
            print(f"  - {stage}")

        print(f"\nData Summary:")
        for k, v in results.get('data_summary', {}).items():
            print(f"  {k}: {v}")

        print(f"\nEconomic Summary:")
        econ = results.get('economic_summary', {})
        if econ:
            print(f"  Annual fuel savings: ${econ.get('fuel_savings_annual', 0):,.0f}")
            print(f"  NPV: ${econ.get('npv', 0):,.0f}")
            print(f"  CO2 reduction: {econ.get('co2_reduction_annual_tons', 0):,.0f} tons/year")