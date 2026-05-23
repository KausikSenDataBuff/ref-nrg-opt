"""
Stage 08 - Operator Simulation Layer

Simulates refinery operator behavior with different operator types:
- conservative
- aggressive
- balanced
- shift-based operators

Operators may:
- accept
- reject
- delay
- partially implement recommendations

Acceptance logic depends on:
- trust (in the recommendation system)
- recommendation aggressiveness
- historical success
- shift profile
"""

import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import random

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class OperatorType(Enum):
    """Types of simulated operators."""
    CONSERVATIVE = "conservative"
    AGGRESSIVE = "aggressive"
    BALANCED = "balanced"


class OperatorResponse(Enum):
    """Possible operator responses to recommendations."""
    ACCEPT = "accept"
    REJECT = "reject"
    DELAY = "delay"
    PARTIAL = "partial"


@dataclass
class OperatorConfig:
    """Configuration for operator behavior simulation."""
    base_trust: float = 0.65
    conservative_trust_modifier: float = -0.15
    aggressive_trust_modifier: float = 0.10
    balanced_trust_modifier: float = 0.0
    shift_hours: list = field(default_factory=lambda: [6, 14, 22])
    experience_level: float = 0.75


@dataclass
class ShiftProfile:
    """Profile for a specific shift."""
    name: str
    start_hour: int
    end_hour: int
    stress_level: float  # 0-1
    caution_level: float  # 0-1


class Operator:
    """Simulated refinery operator."""

    def __init__(self, operator_type: OperatorType, config: Optional[OperatorConfig] = None):
        self.operator_type = operator_type
        self.config = config or OperatorConfig()
        self.trust = self._compute_trust()
        self.historical_success = 0.5
        self.response_history: List[Dict] = []

    def _compute_trust(self) -> float:
        """Compute operator trust based on type."""
        trust = self.config.base_trust
        if self.operator_type == OperatorType.CONSERVATIVE:
            trust += self.config.conservative_trust_modifier
        elif self.operator_type == OperatorType.AGGRESSIVE:
            trust += self.config.aggressive_trust_modifier
        return max(0.3, min(0.95, trust))

    def get_shift_profile(self, timestamp: pd.Timestamp) -> ShiftProfile:
        """Determine shift profile based on timestamp."""
        hour = timestamp.hour

        if 6 <= hour < 14:
            return ShiftProfile(name="morning", start_hour=6, end_hour=14,
                              stress_level=0.6, caution_level=0.5)
        elif 14 <= hour < 22:
            return ShiftProfile(name="afternoon", start_hour=14, end_hour=22,
                              stress_level=0.7, caution_level=0.6)
        else:
            return ShiftProfile(name="night", start_hour=22, end_hour=6,
                              stress_level=0.5, caution_level=0.4)

    def compute_acceptance_probability(self, recommendation: dict,
                                      shift: ShiftProfile) -> float:
        """Compute probability of accepting a recommendation."""
        base_prob = self.trust

        # Adjust for recommendation priority
        priority = recommendation.get('priority', 'medium')
        priority_modifier = {
            'critical': 0.15,
            'high': 0.08,
            'medium': 0.0,
            'low': -0.05
        }.get(priority, 0.0)

        # Adjust for recommendation confidence
        confidence = recommendation.get('confidence', 0.5)
        confidence_modifier = (confidence - 0.5) * 0.3

        # Adjust for shift profile (high stress = more conservative)
        stress_modifier = -shift.stress_level * 0.2
        caution_modifier = shift.caution_level * 0.1

        # Adjust for historical success rate
        history_modifier = (self.historical_success - 0.5) * 0.2

        # Operator type modifier
        type_modifier = {
            OperatorType.CONSERVATIVE: -0.1,
            OperatorType.AGGRESSIVE: 0.1,
            OperatorType.BALANCED: 0.0
        }[self.operator_type]

        final_prob = (base_prob + priority_modifier + confidence_modifier +
                     stress_modifier + caution_modifier + history_modifier + type_modifier)

        return max(0.1, min(0.95, final_prob))

    def generate_response(self, recommendation: dict,
                         timestamp: pd.Timestamp) -> Tuple[OperatorResponse, float]:
        """Generate operator response to a recommendation."""
        shift = self.get_shift_profile(timestamp)
        acceptance_prob = self.compute_acceptance_probability(recommendation, shift)

        # Random draw based on acceptance probability
        roll = random.random()

        if roll < acceptance_prob * 0.8:
            response = OperatorResponse.ACCEPT
            implementation_rate = random.uniform(0.8, 1.0)
        elif roll < acceptance_prob * 0.95:
            response = OperatorResponse.PARTIAL
            implementation_rate = random.uniform(0.4, 0.7)
        elif roll < acceptance_prob:
            response = OperatorResponse.DELAY
            implementation_rate = 0.0
        else:
            response = OperatorResponse.REJECT
            implementation_rate = 0.0

        return response, implementation_rate

    def update_historical_success(self, outcome: float):
        """Update historical success based on recommendation outcome."""
        # outcome: 0 = failed, 1 = succeeded
        self.historical_success = (self.historical_success * 0.8 + outcome * 0.2)


@dataclass
class SimulatedResponse:
    """Records a simulated operator response."""
    timestamp: pd.Timestamp
    operator_type: str
    recommendation: str
    response: str
    confidence: float
    expected_benefit: float
    actual_implementation: float
    shift: str
    reasoning: str

    def to_dict(self) -> dict:
        return {
            "timestamp": str(self.timestamp),
            "operator_type": self.operator_type,
            "recommendation": self.recommendation,
            "response": self.response,
            "confidence": self.confidence,
            "expected_benefit": self.expected_benefit,
            "actual_implementation": self.actual_implementation,
            "shift": self.shift,
            "reasoning": self.reasoning
        }


class OperatorSimulator:
    """Simulates multiple operators responding to recommendations."""

    def __init__(self, config: Optional[OperatorConfig] = None):
        self.config = config or OperatorConfig()
        self.operators = {
            OperatorType.CONSERVATIVE: Operator(OperatorType.CONSERVATIVE, config),
            OperatorType.AGGRESSIVE: Operator(OperatorType.AGGRESSIVE, config),
            OperatorType.BALANCED: Operator(OperatorType.BALANCED, config)
        }

    def simulate_single_recommendation(self, recommendation: dict,
                                       timestamp: pd.Timestamp,
                                       operator_types: List[OperatorType] = None) -> List[SimulatedResponse]:
        """Simulate responses from one or more operator types."""
        if operator_types is None:
            operator_types = list(OperatorType)

        responses = []
        for op_type in operator_types:
            operator = self.operators[op_type]
            response, implementation_rate = operator.generate_response(recommendation, timestamp)
            shift = operator.get_shift_profile(timestamp)

            reasoning = self._generate_reasoning(operator, response, recommendation, shift)

            sim_response = SimulatedResponse(
                timestamp=timestamp,
                operator_type=op_type.value,
                recommendation=recommendation.get('recommendation', ''),
                response=response.value,
                confidence=recommendation.get('confidence', 0),
                expected_benefit=recommendation.get('expected_savings', 0),
                actual_implementation=implementation_rate,
                shift=shift.name,
                reasoning=reasoning
            )
            responses.append(sim_response)

        return responses

    def _generate_reasoning(self, operator: Operator, response: OperatorResponse,
                           recommendation: dict, shift: ShiftProfile) -> str:
        """Generate human-readable reasoning for the response."""
        if response == OperatorResponse.ACCEPT:
            return f"{operator.operator_type.value.title()} operator accepts (trust: {operator.trust:.2f})"
        elif response == OperatorResponse.REJECT:
            return f"{operator.operator_type.value.title()} operator rejects due to {shift.name} shift caution"
        elif response == OperatorResponse.DELAY:
            return f"{operator.operator_type.value.title()} operator delays for more data"
        else:
            return f"{operator.operator_type.value.title()} operator partially implements ({operator.historical_success:.2f} success rate)"

    def simulate_all(self, recommendations: List[dict],
                    operator_types: List[OperatorType] = None) -> List[SimulatedResponse]:
        """Simulate operator responses to all recommendations."""
        logger.info(f"Simulating operator responses for {len(recommendations)} recommendations")

        all_responses = []

        for rec in recommendations:
            timestamp = pd.to_datetime(rec.get('timestamp', pd.Timestamp.now()))
            responses = self.simulate_single_recommendation(rec, timestamp, operator_types)
            all_responses.extend(responses)

        logger.info(f"Generated {len(all_responses)} simulated responses")
        return all_responses

    def get_response_statistics(self, responses: List[SimulatedResponse]) -> dict:
        """Compute statistics on simulated responses."""
        df = pd.DataFrame([r.to_dict() for r in responses])

        stats = {
            'total_responses': len(responses),
            'by_operator_type': df['operator_type'].value_counts().to_dict(),
            'by_response': df['response'].value_counts().to_dict(),
            'by_shift': df['shift'].value_counts().to_dict(),
            'avg_implementation_rate': df['actual_implementation'].mean(),
            'avg_expected_benefit': df['expected_benefit'].mean()
        }

        # Acceptance rate by operator type
        acceptance_by_type = {}
        for op_type in df['operator_type'].unique():
            subset = df[df['operator_type'] == op_type]
            accept_count = (subset['response'] == 'accept').sum() + (subset['response'] == 'partial').sum()
            acceptance_by_type[op_type] = accept_count / len(subset)
        stats['acceptance_rate_by_type'] = acceptance_by_type

        return stats


def export_simulated_responses(responses: List[SimulatedResponse], output_dir: Path) -> dict:
    """Export simulated responses to files."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if not responses:
        return {"total": 0}

    df = pd.DataFrame([r.to_dict() for r in responses])
    df.to_csv(output_dir / "simulated_responses.csv", index=False)

    # Summary stats
    stats = {
        'total_responses': len(responses),
        'accept_count': (df['response'] == 'accept').sum(),
        'reject_count': (df['response'] == 'reject').sum(),
        'delay_count': (df['response'] == 'delay').sum(),
        'partial_count': (df['response'] == 'partial').sum(),
        'overall_acceptance_rate': ((df['response'] == 'accept').sum() + (df['response'] == 'partial').sum()) / len(df)
    }

    import yaml
    with open(output_dir / "operator_simulation_summary.yaml", 'w') as f:
        yaml.dump(stats, f, default_flow_style=False)

    logger.info(f"Exported {len(responses)} simulated responses")
    return stats


if __name__ == "__main__":
    from pathlib import Path
    import pandas as pd

    # Load safe recommendations
    safety_dir = Path("outputs/safety")
    df_safe = pd.read_csv(safety_dir / "safe_recommendations.csv")

    # Sample recommendations for faster simulation
    df_sample = df_safe.sample(n=min(500, len(df_safe)), random_state=42)

    recommendations = df_sample.to_dict('records')

    # Simulate responses
    simulator = OperatorSimulator()
    responses = simulator.simulate_all(recommendations)

    # Get stats
    stats = simulator.get_response_statistics(responses)

    # Export
    summary = export_simulated_responses(responses, Path("outputs/operator"))

    print("\n=== Operator Simulation Summary ===")
    print(f"Total responses: {summary['total_responses']}")
    print(f"  Accept: {summary['accept_count']}")
    print(f"  Reject: {summary['reject_count']}")
    print(f"  Delay: {summary['delay_count']}")
    print(f"  Partial: {summary['partial_count']}")
    print(f"Overall acceptance rate: {summary['overall_acceptance_rate']*100:.1f}%")

    print(f"\n=== Acceptance Rate by Operator Type ===")
    for op_type, rate in stats['acceptance_rate_by_type'].items():
        print(f"  {op_type}: {rate*100:.1f}%")