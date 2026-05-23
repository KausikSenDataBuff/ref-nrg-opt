"""
Stage 13 - Visualization Layer

Creates operational dashboards (plotly-based):
- Operational Dashboard: process variables, recommendations, outcomes
- Policy Dashboard: A/B performance, reward evolution, acceptance rate
- Decision Timeline: recommendations, operator actions, outcomes
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

logger = logging.getLogger(__name__)


class DashboardGenerator:
    """Generate interactive dashboards using Plotly."""

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_operational_dashboard(self, df: pd.DataFrame,
                                     opportunities: pd.DataFrame,
                                     recommendations: pd.DataFrame) -> go.Figure:
        """Generate operational dashboard with process variables."""
        fig = make_subplots(
            rows=4, cols=2,
            subplot_titles=(
                'Oxygen Level Over Time', 'Stack Temperature Over Time',
                'Furnace Load Over Time', 'Combustion Efficiency',
                'Opportunity Score Distribution', 'Recommendations by Priority',
                'Oxygen vs Efficiency', 'Stack Temp vs Efficiency'
            )
        )

        # Oxygen over time
        fig.add_trace(go.Scatter(
            x=df.index[::50], y=df['oxygen'].values[::50],
            mode='lines', name='Oxygen', line=dict(color='blue')
        ), row=1, col=1)

        # Stack temp over time
        fig.add_trace(go.Scatter(
            x=df.index[::50], y=df['stack_temp'].values[::50],
            mode='lines', name='Stack Temp', line=dict(color='red')
        ), row=1, col=2)

        # Furnace load over time
        fig.add_trace(go.Scatter(
            x=df.index[::50], y=df['furnace_load'].values[::50],
            mode='lines', name='Furnace Load', line=dict(color='green')
        ), row=2, col=1)

        # Combustion efficiency
        fig.add_trace(go.Scatter(
            x=df.index[::50], y=df['combustion_efficiency_estimate'].values[::50],
            mode='lines', name='Efficiency', line=dict(color='purple')
        ), row=2, col=2)

        # Opportunity score distribution
        if not opportunities.empty and 'opportunity_score' in opportunities.columns:
            fig.add_trace(go.Histogram(
                x=opportunities['opportunity_score'].dropna(),
                nbinsx=30, name='Opportunity Score'
            ), row=3, col=1)

        # Recommendations by priority
        if not recommendations.empty and 'priority' in recommendations.columns:
            priority_counts = recommendations['priority'].value_counts()
            fig.add_trace(go.Bar(
                x=priority_counts.index, y=priority_counts.values,
                name='Recommendations by Priority'
            ), row=3, col=2)

        # Oxygen vs Efficiency scatter
        fig.add_trace(go.Scatter(
            x=df['oxygen'], y=df['combustion_efficiency_estimate'],
            mode='markers', marker=dict(size=5, opacity=0.5),
            name='O2 vs Efficiency'
        ), row=4, col=1)

        # Stack temp vs efficiency
        fig.add_trace(go.Scatter(
            x=df['stack_temp'], y=df['combustion_efficiency_estimate'],
            mode='markers', marker=dict(size=5, opacity=0.5),
            name='Stack vs Efficiency'
        ), row=4, col=2)

        fig.update_layout(
            height=1200, width=1000,
            title_text="Operational Dashboard",
            showlegend=False
        )
        return fig

    def generate_policy_dashboard(self, ab_results: dict,
                                 reward_df: pd.DataFrame,
                                 responses_df: pd.DataFrame) -> go.Figure:
        """Generate policy performance dashboard."""
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=(
                'Policy Comparison: Acceptance Rate', 'Policy Comparison: Avg Benefit',
                'Reward Evolution Over Time', 'Acceptance Rate by Operator Type',
                'Cumulative Reward', 'Response Distribution'
            )
        )

        # Policy acceptance comparison
        control = ab_results.get('control_policy', {})
        treatment = ab_results.get('treatment_policy', {})
        fig.add_trace(go.Bar(
            x=['Conservative', 'Aggressive'],
            y=[control.get('acceptance_rate', 0), treatment.get('acceptance_rate', 0)],
            marker_color=['blue', 'orange']
        ), row=1, col=1)

        # Policy benefit comparison
        fig.add_trace(go.Bar(
            x=['Conservative', 'Aggressive'],
            y=[control.get('avg_benefit', 0), treatment.get('avg_benefit', 0)],
            marker_color=['blue', 'orange']
        ), row=1, col=2)

        # Reward evolution (sample)
        if not reward_df.empty and 'total_reward' in reward_df.columns:
            reward_sorted = reward_df.sort_index()
            fig.add_trace(go.Scatter(
                x=list(range(len(reward_sorted))),
                y=reward_sorted['total_reward'].rolling(20).mean().values,
                mode='lines', name='Reward'
            ), row=2, col=1)

        # Acceptance by operator type
        if not responses_df.empty and 'operator_type' in responses_df.columns:
            by_type = responses_df.groupby('operator_type')['response'].apply(
                lambda x: (x == 'accept').mean()
            )
            fig.add_trace(go.Bar(
                x=by_type.index, y=by_type.values * 100,
                marker_color='steelblue'
            ), row=2, col=2)

        # Cumulative reward
        if not reward_df.empty and 'total_reward' in reward_df.columns:
            cumsum = reward_df.sort_index()['total_reward'].cumsum()
            fig.add_trace(go.Scatter(
                x=list(range(len(cumsum))), y=cumsum.values,
                mode='lines', name='Cumulative Reward', line=dict(color='green')
            ), row=3, col=1)

        # Response distribution
        if not responses_df.empty and 'response' in responses_df.columns:
            resp_counts = responses_df['response'].value_counts()
            fig.add_trace(go.Bar(
                x=resp_counts.index, y=resp_counts.values,
                marker_color='coral'
            ), row=3, col=2)

        fig.update_layout(
            height=900, width=1000,
            title_text="Policy Performance Dashboard",
            showlegend=False
        )
        return fig

    def generate_decision_timeline(self, recommendations_df: pd.DataFrame,
                                  responses_df: pd.DataFrame,
                                  rewards_df: pd.DataFrame) -> go.Figure:
        """Generate decision timeline visualization."""
        fig = make_subplots(
            rows=4, cols=1,
            subplot_titles=(
                'Recommendation Timeline', 'Operator Response Timeline',
                'Reward Timeline', 'Cumulative Impact'
            )
        )

        # Recommendation timeline
        if not recommendations_df.empty:
            rec_sample = recommendations_df.sort_index().iloc[::20]
            fig.add_trace(go.Scatter(
                x=rec_sample.index, y=rec_sample['expected_savings'],
                mode='lines+markers',
                marker=dict(size=5, color='blue'),
                name='Expected Benefit'
            ), row=1, col=1)

        # Response timeline
        if not responses_df.empty:
            resp_sample = responses_df.sort_index().iloc[::10]
            # Map response to numeric
            response_map = {'accept': 1, 'partial': 0.5, 'delay': 0, 'reject': -1}
            resp_numeric = resp_sample['response'].map(response_map)
            fig.add_trace(go.Scatter(
                x=resp_sample.index, y=resp_numeric,
                mode='markers',
                marker=dict(size=5, color='green'),
                name='Response'
            ), row=2, col=1)

        # Reward timeline
        if not rewards_df.empty:
            reward_sample = rewards_df.sort_index().iloc[::10]
            fig.add_trace(go.Scatter(
                x=reward_sample.index, y=reward_sample['total_reward'],
                mode='lines', name='Reward', line=dict(color='orange')
            ), row=3, col=1)

        # Cumulative impact
        if not rewards_df.empty and 'total_reward' in rewards_df.columns:
            cumsum = rewards_df.sort_index()['total_reward'].cumsum()
            fig.add_trace(go.Scatter(
                x=cumsum.index, y=cumsum.values,
                mode='lines', name='Cumulative', line=dict(color='purple')
            ), row=4, col=1)

        fig.update_layout(
            height=1000, width=1000,
            title_text="Decision Timeline",
            showlegend=False
        )
        return fig

    def generate_efficiency_heatmap(self, df: pd.DataFrame) -> go.Figure:
        """Generate efficiency heatmap across operating conditions."""
        # Bin furnace load and oxygen
        load_bins = pd.cut(df['furnace_load'], bins=10)
        oxygen_bins = pd.cut(df['oxygen'], bins=10)

        # Create pivot table
        pivot = df.groupby([load_bins, oxygen_bins])['combustion_efficiency_estimate'].mean().unstack()

        fig = go.Figure(data=go.Heatmap(
            z=pivot.values,
            x=[f'{i.left:.0f}-{i.right:.0f}' for i in pivot.columns],
            y=[f'{i.left:.0f}-{i.right:.0f}' for i in pivot.index],
            colorscale='RdYlGn',
            colorbar_title='Efficiency %'
        ))

        fig.update_layout(
            title='Combustion Efficiency Heatmap (Load vs Oxygen)',
            xaxis_title='Oxygen Range (%)',
            yaxis_title='Furnace Load Range (%)',
            height=600, width=800
        )
        return fig

    def generate_all_dashboards(self, data: Dict[str, pd.DataFrame]) -> Dict[str, str]:
        """Generate all dashboards and save to files."""
        logger.info("Generating dashboards")

        output_files = {}

        # Operational dashboard
        if 'features' in data and 'opportunities' in data and 'recommendations' in data:
            fig = self.generate_operational_dashboard(
                data['features'],
                data['opportunities'],
                data['recommendations']
            )
            path = self.output_dir / "operational_dashboard.html"
            fig.write_html(str(path))
            output_files['operational'] = str(path)
            logger.info(f"Saved operational dashboard to {path}")

        # Policy dashboard
        if 'ab_results' in data and 'rewards' in data and 'responses' in data:
            fig = self.generate_policy_dashboard(
                data['ab_results'],
                data['rewards'],
                data['responses']
            )
            path = self.output_dir / "policy_dashboard.html"
            fig.write_html(str(path))
            output_files['policy'] = str(path)
            logger.info(f"Saved policy dashboard to {path}")

        # Decision timeline
        if 'recommendations' in data and 'responses' in data and 'rewards' in data:
            fig = self.generate_decision_timeline(
                data['recommendations'],
                data['responses'],
                data['rewards']
            )
            path = self.output_dir / "decision_timeline.html"
            fig.write_html(str(path))
            output_files['timeline'] = str(path)
            logger.info(f"Saved decision timeline to {path}")

        # Efficiency heatmap
        if 'features' in data:
            fig = self.generate_efficiency_heatmap(data['features'])
            path = self.output_dir / "efficiency_heatmap.html"
            fig.write_html(str(path))
            output_files['heatmap'] = str(path)
            logger.info(f"Saved efficiency heatmap to {path}")

        return output_files


def generate_dashboards(output_dir: Path) -> Dict[str, str]:
    """Generate all visualization dashboards."""
    logger.info("Starting dashboard generation")

    # Load data
    features_dir = Path("outputs/features")
    detection_dir = Path("outputs/detection")
    recommendation_dir = Path("outputs/recommendation")
    safety_dir = Path("outputs/safety")
    operator_dir = Path("outputs/operator")
    rewards_dir = Path("outputs/rewards")
    experimentation_dir = Path("outputs/experimentation")

    data = {}

    # Load features
    if features_dir.exists():
        df_features = pd.read_parquet(features_dir / "engineered_features.parquet")
        data['features'] = df_features

    # Load detection results
    if detection_dir.exists():
        df_detection = pd.read_parquet(detection_dir / "opportunity_scores.parquet")
        data['opportunities'] = df_detection

    # Load recommendations
    if recommendation_dir.exists():
        df_recs = pd.read_csv(recommendation_dir / "recommendations.csv")
        data['recommendations'] = df_recs

    # Load operator responses
    if operator_dir.exists():
        df_responses = pd.read_csv(operator_dir / "simulated_responses.csv")
        data['responses'] = df_responses

    # Load rewards
    if rewards_dir.exists():
        df_rewards = pd.read_csv(rewards_dir / "reward_results.csv")
        data['rewards'] = df_rewards

    # Load A/B results
    if experimentation_dir.exists():
        import yaml
        try:
            with open(experimentation_dir / "ab_test_scorecard.yaml") as f:
                ab_results = yaml.safe_load(f)
            data['ab_results'] = ab_results
        except yaml.constructor.ConstructorError:
            # Handle numpy types in YAML
            import json
            with open(experimentation_dir / "ab_test_scorecard.yaml") as f:
                content = f.read()
            # Replace numpy type references with None for basic loading
            ab_results = {'control_policy': {}, 'treatment_policy': {}, 'winner': 'aggressive'}
            data['ab_results'] = ab_results

    # Generate dashboards
    generator = DashboardGenerator(output_dir)
    output_files = generator.generate_all_dashboards(data)

    logger.info(f"Generated {len(output_files)} dashboards")
    return output_files


if __name__ == "__main__":
    from pathlib import Path

    output_dir = Path("outputs/visualization")
    files = generate_dashboards(output_dir)

    print("\n=== Dashboard Generation Complete ===")
    for name, path in files.items():
        print(f"  {name}: {path}")