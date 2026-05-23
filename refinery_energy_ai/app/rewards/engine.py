"""
Stage 10 - Reward Engine

Evaluates recommendation effectiveness with configurable reward functions.

Reward Inputs:
- energy savings
- stability
- operator acceptance
- safety penalties

Reward functions must:
- be configurable
- support experimentation
- support future RL
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class RewardWeights:
    """Weights for reward components."""
    energy_savings: float = 0.40
    stability: float = 0.25
    acceptance: float = 0.20
    safety: float = 0.15


@dataclass
class RewardConfig:
    """Configuration for reward calculation."""
    weights: RewardWeights = field(default_factory=RewardWeights)
    base_reward: float = 0.0
    min_reward: float = -1.0
    max_reward: float = 1.0
    energy_unit_value: float = 0.1  # $ per unit efficiency
    safety_penalty_multiplier: float = 2.0
    acceptance_bonus: float = 0.1


@dataclass
class RewardResult:
    """Results of reward calculation."""
    timestamp: pd.Timestamp
    recommendation_id: str
    total_reward: float
    components: Dict[str, float]
    energy_savings: float
    stability_change: float
    acceptance_reward: float
    safety_penalty: float
    outcome_category: str  # "success", "partial", "failure"

    def to_dict(self) -> dict:
        return {
            "timestamp": str(self.timestamp),
            "recommendation_id": self.recommendation_id,
            "total_reward": round(self.total_reward, 4),
            "energy_savings": round(self.energy_savings, 4),
            "stability_change": round(self.stability_change, 4),
            "acceptance_reward": round(self.acceptance_reward, 4),
            "safety_penalty": round(self.safety_penalty, 4),
            "outcome_category": self.outcome_category
        }


class RewardEngine:
    """Calculates rewards for recommendation outcomes."""

    def __init__(self, config: Optional[RewardConfig] = None):
        self.config = config or RewardConfig()

    def compute_energy_savings_reward(self, recommendation: dict,
                                      actual_implementation: float) -> float:
        """Calculate energy savings component of reward."""
        expected_benefit = recommendation.get('expected_savings', 0)
        confidence = recommendation.get('confidence', 0.5)

        # Reward is proportional to expected benefit * implementation rate * confidence
        raw_savings = expected_benefit * actual_implementation

        # Scale by confidence (higher confidence = more reliable prediction)
        scaled_savings = raw_savings * (0.5 + 0.5 * confidence)

        return scaled_savings

    def compute_stability_reward(self, before_stability: float,
                                after_stability: float) -> float:
        """Calculate stability change component of reward."""
        stability_change = after_stability - before_stability

        # Positive change is good, negative is bad
        # Scale to -0.5 to +0.5 range
        reward = np.clip(stability_change * 0.1, -0.5, 0.5)

        return reward

    def compute_acceptance_reward(self, response: str,
                                  expected_benefit: float) -> float:
        """Calculate operator acceptance component of reward."""
        if response == 'accept':
            # Full acceptance: full expected benefit credited
            return expected_benefit * self.config.acceptance_bonus
        elif response == 'partial':
            # Partial: half credit
            return expected_benefit * self.config.acceptance_bonus * 0.5
        elif response == 'delay':
            # Delayed: small credit for engagement
            return expected_benefit * 0.05
        else:
            # Rejected: no acceptance reward
            return 0.0

    def compute_safety_penalty(self, recommendation: dict,
                             safety_warnings: List[str]) -> float:
        """Calculate safety penalty (if any)."""
        if not safety_warnings:
            return 0.0

        # Penalty proportional to number and severity of warnings
        # High severity warnings get doubled penalty
        base_penalty = len(safety_warnings) * 0.1

        # Check for critical warnings
        critical_count = sum(1 for w in safety_warnings if 'critical' in w.lower())
        if critical_count > 0:
            base_penalty *= self.config.safety_penalty_multiplier

        return min(base_penalty, 0.5)  # Cap penalty at 0.5

    def categorize_outcome(self, total_reward: float) -> str:
        """Categorize outcome based on total reward."""
        if total_reward >= 0.4:
            return "success"
        elif total_reward >= 0.1:
            return "partial"
        elif total_reward >= -0.2:
            return "marginal"
        else:
            return "failure"

    def compute_reward(self, recommendation: dict,
                      response: str,
                      actual_implementation: float,
                      before_stability: float,
                      after_stability: float,
                      safety_warnings: List[str] = None) -> RewardResult:
        """Compute complete reward for a recommendation outcome."""
        timestamp = pd.to_datetime(recommendation.get('timestamp', pd.Timestamp.now()))
        rec_id = f"{timestamp.strftime('%Y%m%d%H%M%S')}_{hash(recommendation.get('recommendation', '')) % 10000}"

        # Compute each component
        energy_reward = self.compute_energy_savings_reward(recommendation, actual_implementation)
        stability_reward = self.compute_stability_reward(before_stability, after_stability)
        acceptance_reward = self.compute_acceptance_reward(response, recommendation.get('expected_savings', 0))
        safety_penalty = self.compute_safety_penalty(recommendation, safety_warnings or [])

        # Weighted total
        weights = self.config.weights
        total_reward = (
            energy_reward * weights.energy_savings +
            stability_reward * weights.stability +
            acceptance_reward * weights.acceptance -
            safety_penalty * weights.safety
        )

        # Clip to configured range
        total_reward = np.clip(total_reward, self.config.min_reward, self.config.max_reward)

        return RewardResult(
            timestamp=timestamp,
            recommendation_id=rec_id,
            total_reward=total_reward,
            components={
                'energy_savings': energy_reward,
                'stability': stability_reward,
                'acceptance': acceptance_reward,
                'safety': -safety_penalty
            },
            energy_savings=energy_reward,
            stability_change=stability_reward,
            acceptance_reward=acceptance_reward,
            safety_penalty=safety_penalty,
            outcome_category=self.categorize_outcome(total_reward)
        )

    def compute_batch_rewards(self, recommendations: List[dict],
                            responses: List[dict]) -> List[RewardResult]:
        """Compute rewards for a batch of recommendations with responses."""
        logger.info(f"Computing rewards for {len(recommendations)} recommendations")

        rewards = []

        for i, (rec, resp) in enumerate(zip(recommendations, responses)):
            # Simulate stability change (in real system would be measured)
            before_stability = np.random.uniform(0.5, 0.9)
            after_stability = before_stability + np.random.uniform(-0.1, 0.15)

            reward = self.compute_reward(
                recommendation=rec,
                response=resp.get('response', 'accept'),
                actual_implementation=resp.get('actual_implementation', 1.0),
                before_stability=before_stability,
                after_stability=after_stability,
                safety_warnings=resp.get('safety_warnings', '')
            )
            rewards.append(reward)

        logger.info(f"Computed {len(rewards)} rewards")
        return rewards

    def aggregate_rewards(self, rewards: List[RewardResult]) -> dict:
        """Aggregate reward statistics."""
        if not rewards:
            return {}

        df = pd.DataFrame([r.to_dict() for r in rewards])

        return {
            'total_rewards': len(rewards),
            'mean_reward': df['total_reward'].mean(),
            'std_reward': df['total_reward'].std(),
            'min_reward': df['total_reward'].min(),
            'max_reward': df['total_reward'].max(),
            'success_rate': (df['outcome_category'] == 'success').mean(),
            'failure_rate': (df['outcome_category'] == 'failure').mean(),
            'avg_energy_savings': df['energy_savings'].mean(),
            'avg_stability_change': df['stability_change'].mean(),
            'avg_safety_penalty': df['safety_penalty'].mean(),
            'total_energy_savings': df['energy_savings'].sum(),
            'rewards_by_category': df.groupby('outcome_category')['total_reward'].mean().to_dict()
        }


def export_rewards(rewards: List[RewardResult], output_dir: Path) -> dict:
    """Export reward results."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if not rewards:
        return {}

    df = pd.DataFrame([r.to_dict() for r in rewards])
    df.to_csv(output_dir / "reward_results.csv", index=False)

    # Compute aggregations
    engine = RewardEngine()
    agg = engine.aggregate_rewards(rewards)

    import yaml
    with open(output_dir / "reward_summary.yaml", 'w') as f:
        yaml.dump(agg, f, default_flow_style=False)

    logger.info(f"Exported {len(rewards)} reward results")
    return agg


if __name__ == "__main__":
    from pathlib import Path
    import pandas as pd

    # Load recommendations and simulated responses
    safety_dir = Path("outputs/safety")
    df_recs = pd.read_csv(safety_dir / "safe_recommendations.csv")

    operator_dir = Path("outputs/operator")
    df_responses = pd.read_csv(operator_dir / "simulated_responses.csv")

    # Match recommendations with responses (sample for speed)
    df_recs_sample = df_recs.sample(n=min(500, len(df_recs)), random_state=42)
    df_responses_sample = df_responses.sample(n=min(500, len(df_responses)), random_state=42)

    recommendations = df_recs_sample.to_dict('records')
    responses = df_responses_sample.to_dict('records')

    # Compute rewards
    engine = RewardEngine()
    rewards = engine.compute_batch_rewards(recommendations, responses)

    # Export
    summary = export_rewards(rewards, Path("outputs/rewards"))

    print("\n=== Reward Engine Summary ===")
    print(f"Total rewards computed: {summary['total_rewards']}")
    print(f"\nReward Statistics:")
    print(f"  Mean reward: {summary['mean_reward']:.4f}")
    print(f"  Std reward: {summary['std_reward']:.4f}")
    print(f"  Min reward: {summary['min_reward']:.4f}")
    print(f"  Max reward: {summary['max_reward']:.4f}")
    print(f"\nOutcome Categories:")
    for cat, val in summary['rewards_by_category'].items():
        print(f"  {cat}: avg reward = {val:.4f}")
    print(f"\nSuccess rate: {summary['success_rate']*100:.1f}%")
    print(f"Failure rate: {summary['failure_rate']*100:.1f}%")