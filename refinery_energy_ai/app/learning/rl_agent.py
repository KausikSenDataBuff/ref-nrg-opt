"""
Stage 11 - Reinforcement Learning Layer

Implements adaptive recommendation learning using contextual bandits.

Learning goal:
- Improve recommendation quality
- Improve operator acceptance
- Improve refinery KPIs

Uses contextual bandits with epsilon-greedy exploration.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import random

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class Action:
    """An action the RL agent can take."""
    action_id: int
    name: str
    parameters: Dict = field(default_factory=dict)


@dataclass
class Context:
    """Context for contextual bandit (state representation)."""
    oxygen_level: float
    stack_temp: float
    furnace_load: float
    fouling_index: float
    stability_score: float
    regime: str

    def to_vector(self) -> np.ndarray:
        return np.array([
            self.oxygen_level / 10.0,  # Normalize
            self.stack_temp / 500.0,
            self.furnace_load / 100.0,
            self.fouling_index,
            self.stability_score / 100.0,
            1.0 if self.regime == 'normal' else 0.0
        ])


@dataclass
class LearningConfig:
    """Configuration for RL learning."""
    epsilon: float = 0.1  # Exploration rate
    learning_rate: float = 0.1
    discount_factor: float = 0.95
    initial_q_values: Dict[str, float] = field(default_factory=lambda: {
        'reduce_excess_oxygen': 0.5,
        'reduce_stack_losses': 0.5,
        'fouling_remediation': 0.4,
        'stabilize_operation': 0.5,
        'optimize_air_fuel_ratio': 0.4
    })


class ContextualBanditAgent:
    """Contextual bandit agent for recommendation optimization."""

    def __init__(self, config: Optional[LearningConfig] = None):
        self.config = config or LearningConfig()
        self.q_values: Dict[str, float] = self.config.initial_q_values.copy()
        self.action_counts: Dict[str, int] = {k: 1 for k in self.q_values.keys()}
        self.total_reward = 0.0
        self.episode_rewards: List[float] = []

    def get_action(self, context: Context) -> Tuple[Action, str]:
        """
        Select action using epsilon-greedy strategy.
        Returns: (action, exploration_type)
        """
        if random.random() < self.config.epsilon:
            # Explore: random action
            action_names = list(self.q_values.keys())
            action_name = random.choice(action_names)
            exploration = "explore"
        else:
            # Exploit: best action
            action_name = max(self.q_values.keys(), key=lambda k: self.q_values[k])
            exploration = "exploit"

        action = Action(
            action_id=list(self.q_values.keys()).index(action_name),
            name=action_name,
            parameters={}
        )

        return action, exploration

    def update_q_value(self, action_name: str, reward: float, context: Context) -> None:
        """Update Q-value using temporal difference learning."""
        n = self.action_counts[action_name]

        # Incremental mean update
        current_q = self.q_values[action_name]
        new_q = current_q + (reward - current_q) / n

        self.q_values[action_name] = new_q
        self.action_counts[action_name] += 1
        self.total_reward += reward
        self.episode_rewards.append(reward)

    def get_policy_summary(self) -> dict:
        """Get current policy summary."""
        return {
            'q_values': self.q_values.copy(),
            'action_counts': self.action_counts.copy(),
            'total_reward': self.total_reward,
            'avg_reward': np.mean(self.episode_rewards) if self.episode_rewards else 0.0,
            'best_action': max(self.q_values.keys(), key=lambda k: self.q_values[k])
        }


class RLLearningEngine:
    """Orchestrates RL learning for recommendation system."""

    def __init__(self, config: Optional[LearningConfig] = None):
        self.config = config or LearningConfig()
        self.agent = ContextualBanditAgent(config)

    def create_context(self, df_row: dict) -> Context:
        """Create context from data row."""
        return Context(
            oxygen_level=df_row.get('oxygen', 3.5),
            stack_temp=df_row.get('stack_temp', 300),
            furnace_load=df_row.get('furnace_load', 70),
            fouling_index=df_row.get('fouling_index', 0.5),
            stability_score=df_row.get('operational_stability_score', 70),
            regime=df_row.get('regime', 'normal')
        )

    def run_learning_episode(self, df: pd.DataFrame,
                            rewards: List[dict]) -> dict:
        """Run a learning episode over the data."""
        logger.info("Starting RL learning episode")

        episode_rewards = []
        exploration_count = {"explore": 0, "exploit": 0}

        for idx, (_, row) in enumerate(df.iterrows()):
            context = self.create_context(row.to_dict())

            # Get action from agent
            action, exploration = self.agent.get_action(context)
            exploration_count[exploration] += 1

            # Get reward for this action
            reward = rewards[idx % len(rewards)]['total_reward'] if rewards else 0.0

            # Update Q-value
            self.agent.update_q_value(action.name, reward, context)
            episode_rewards.append(reward)

        logger.info(f"Episode complete: {len(episode_rewards)} steps, "
                   f"explore={exploration_count['explore']}, exploit={exploration_count['exploit']}")

        return {
            'episode_rewards': episode_rewards,
            'exploration_count': exploration_count,
            'policy_summary': self.agent.get_policy_summary()
        }

    def run_multiple_episodes(self, df: pd.DataFrame,
                             rewards: List[dict],
                             n_episodes: int = 10) -> List[dict]:
        """Run multiple learning episodes."""
        logger.info(f"Running {n_episodes} learning episodes")

        results = []
        for episode in range(n_episodes):
            logger.info(f"Episode {episode + 1}/{n_episodes}")
            result = self.run_learning_episode(df, rewards)
            result['episode'] = episode
            results.append(result)

            # Decay epsilon over episodes
            self.config.epsilon = max(0.05, self.config.epsilon * 0.95)

        return results

    def evaluate_learning(self, results: List[dict]) -> dict:
        """Evaluate learning progress across episodes."""
        if not results:
            return {}

        avg_rewards = [np.mean(r['episode_rewards']) for r in results]
        best_actions = [r['policy_summary']['best_action'] for r in results]

        return {
            'n_episodes': len(results),
            'initial_avg_reward': avg_rewards[0] if avg_rewards else 0,
            'final_avg_reward': avg_rewards[-1] if avg_rewards else 0,
            'improvement': (avg_rewards[-1] - avg_rewards[0]) if avg_rewards else 0,
            'learning_trend': avg_rewards,
            'final_policy': results[-1]['policy_summary']['q_values'],
            'best_actions_over_time': best_actions
        }


def export_learning_results(results: dict, output_dir: Path) -> None:
    """Export RL learning results."""
    output_dir.mkdir(parents=True, exist_ok=True)

    import yaml

    # Export evaluation
    with open(output_dir / "learning_evaluation.yaml", 'w') as f:
        yaml.dump(results, f, default_flow_style=False)

    # Export final policy
    with open(output_dir / "final_policy.yaml", 'w') as f:
        yaml.dump(results.get('final_policy', {}), f, default_flow_style=False)

    logger.info(f"Learning results exported to {output_dir}")


if __name__ == "__main__":
    from pathlib import Path
    import pandas as pd

    # Load data
    features_dir = Path("outputs/features")
    df = pd.read_parquet(features_dir / "engineered_features.parquet")

    # Load rewards
    rewards_dir = Path("outputs/rewards")
    df_rewards = pd.read_csv(rewards_dir / "reward_results.csv")
    rewards = df_rewards.to_dict('records')

    # Initialize and run learning
    engine = RLLearningEngine()
    results = engine.run_multiple_episodes(df, rewards, n_episodes=10)

    # Evaluate learning
    evaluation = engine.evaluate_learning(results)

    # Export
    export_learning_results(evaluation, Path("outputs/learning"))

    # Print summary
    print("\n=== RL Learning Summary ===")
    print(f"Episodes run: {evaluation['n_episodes']}")
    print(f"Initial avg reward: {evaluation['initial_avg_reward']:.4f}")
    print(f"Final avg reward: {evaluation['final_avg_reward']:.4f}")
    print(f"Improvement: {evaluation['improvement']:.4f}")

    print("\nFinal Policy Q-Values:")
    for action, q in evaluation['final_policy'].items():
        print(f"  {action:30s}: {q:.4f}")

    print(f"\nBest action: {max(evaluation['final_policy'], key=evaluation['final_policy'].get)}")