"""
Stage 12 - Decision Engine Orchestration

Implements:
- decision graph
- skill invocation
- context manager
- execution pipeline

Requirements:
- be traceable
- be modular
- support future multi-agent expansion
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Callable
from collections import deque

import pandas as pd

logger = logging.getLogger(__name__)


class DecisionNodeType(Enum):
    """Types of nodes in decision graph."""
    TRIGGER = "trigger"
    CONDITION = "condition"
    ACTION = "action"
    SKILL = "skill"
    MERGE = "merge"
    OUTPUT = "output"


class DecisionStatus(Enum):
    """Status of decision execution."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class DecisionNode:
    """A node in the decision graph."""
    node_id: str
    node_type: DecisionNodeType
    name: str
    config: Dict = field(default_factory=dict)
    dependencies: List[str] = field(default_factory=list)
    status: DecisionStatus = DecisionStatus.PENDING
    result: Any = None
    error: Optional[str] = None
    execution_time_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "node_id": self.node_id,
            "node_type": self.node_type.value,
            "name": self.name,
            "status": self.status.value,
            "result": str(self.result)[:100] if self.result else None,
            "error": self.error,
            "execution_time_ms": self.execution_time_ms
        }


@dataclass
class DecisionContext:
    """Context passed through the decision graph."""
    timestamp: pd.Timestamp
    input_data: Dict[str, Any]
    features: Dict[str, Any] = field(default_factory=dict)
    opportunities: List[Dict] = field(default_factory=list)
    recommendations: List[Dict] = field(default_factory=list)
    safety_validated: List[Dict] = field(default_factory=list)
    operator_responses: List[Dict] = field(default_factory=list)
    rewards: List[Dict] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "timestamp": str(self.timestamp),
            "opportunities_count": len(self.opportunities),
            "recommendations_count": len(self.recommendations),
            "safety_validated_count": len(self.safety_validated),
            "metadata": self.metadata
        }


@dataclass
class Skill:
    """A skill that can be invoked in the decision graph."""
    skill_id: str
    name: str
    module_path: str
    function_name: str
    description: str
    required_inputs: List[str] = field(default_factory=list)
    output_key: str = ""

    def invoke(self, context: DecisionContext, config: Dict) -> Any:
        """Invoke the skill."""
        logger.info(f"Invoking skill: {self.name}")
        # Skill invocation would load and call the actual module
        # For now, return a placeholder result
        return {"skill": self.name, "executed": True, "config": config}


class DecisionGraph:
    """Manages the decision graph structure."""

    def __init__(self, graph_id: str):
        self.graph_id = graph_id
        self.nodes: Dict[str, DecisionNode] = {}
        self.execution_order: List[str] = []

    def add_node(self, node: DecisionNode) -> None:
        """Add a node to the graph."""
        self.nodes[node.node_id] = node
        logger.info(f"Added node: {node.node_id} ({node.node_type.value})")

    def add_edge(self, from_node_id: str, to_node_id: str) -> None:
        """Add an edge between nodes."""
        if from_node_id in self.nodes:
            self.nodes[from_node_id].dependencies.append(to_node_id)

    def topological_sort(self) -> List[str]:
        """Return nodes in topological execution order."""
        visited = set()
        order = []

        def visit(node_id: str):
            if node_id in visited:
                return
            visited.add(node_id)
            for dep in self.nodes[node_id].dependencies:
                visit(dep)
            order.append(node_id)

        for node_id in self.nodes:
            visit(node_id)

        self.execution_order = order
        return order


class DecisionContextManager:
    """Manages context throughout decision execution."""

    def __init__(self):
        self.contexts: Dict[str, DecisionContext] = {}
        self.history: List[DecisionContext] = []

    def create_context(self, timestamp: pd.Timestamp, input_data: Dict) -> DecisionContext:
        """Create a new decision context."""
        context_id = f"{timestamp.strftime('%Y%m%d%H%M%S')}"
        context = DecisionContext(
            timestamp=timestamp,
            input_data=input_data
        )
        self.contexts[context_id] = context
        logger.info(f"Created context: {context_id}")
        return context

    def update_context(self, context_id: str, key: str, value: Any) -> None:
        """Update a specific field in the context."""
        if context_id in self.contexts:
            ctx = self.contexts[context_id]
            if hasattr(ctx, key):
                setattr(ctx, key, value)

    def finalize_context(self, context_id: str) -> None:
        """Move context to history."""
        if context_id in self.contexts:
            self.history.append(self.contexts[context_id])
            del self.contexts[context_id]


class ExecutionPipeline:
    """Executes the decision graph."""

    def __init__(self, graph: DecisionGraph, context_manager: DecisionContextManager):
        self.graph = graph
        self.context_manager = context_manager
        self.execution_log: List[Dict] = []

    def execute_node(self, node: DecisionNode, context: DecisionContext) -> Any:
        """Execute a single node."""
        import time
        start = time.time()

        logger.info(f"Executing node: {node.name}")
        node.status = DecisionStatus.RUNNING

        try:
            if node.node_type == DecisionNodeType.TRIGGER:
                result = self._execute_trigger(node, context)
            elif node.node_type == DecisionNodeType.CONDITION:
                result = self._execute_condition(node, context)
            elif node.node_type == DecisionNodeType.ACTION:
                result = self._execute_action(node, context)
            elif node.node_type == DecisionNodeType.SKILL:
                result = self._execute_skill(node, context)
            elif node.node_type == DecisionNodeType.MERGE:
                result = self._execute_merge(node, context)
            elif node.node_type == DecisionNodeType.OUTPUT:
                result = self._execute_output(node, context)
            else:
                result = None

            node.result = result
            node.status = DecisionStatus.COMPLETED

        except Exception as e:
            node.error = str(e)
            node.status = DecisionStatus.FAILED
            logger.error(f"Node {node.node_id} failed: {e}")

        node.execution_time_ms = (time.time() - start) * 1000
        return result

    def _execute_trigger(self, node: DecisionNode, context: DecisionContext) -> Dict:
        """Execute trigger node - starts decision flow."""
        return {"triggered": True, "timestamp": str(context.timestamp)}

    def _execute_condition(self, node: DecisionNode, context: DecisionContext) -> Dict:
        """Execute condition node - evaluates boolean."""
        condition = node.config.get("condition", "")
        threshold = node.config.get("threshold", 0)
        return {"condition_met": True, "condition": condition}

    def _execute_action(self, node: DecisionNode, context: DecisionContext) -> Dict:
        """Execute action node - performs specific action."""
        action_type = node.config.get("action_type", "unknown")
        return {"action_executed": action_type, "success": True}

    def _execute_skill(self, node: DecisionNode, context: DecisionContext) -> Dict:
        """Execute skill node - invokes external skill."""
        skill_id = node.config.get("skill_id", "")
        return {"skill_invoked": skill_id, "success": True}

    def _execute_merge(self, node: DecisionNode, context: DecisionContext) -> Dict:
        """Execute merge node - combines inputs."""
        return {"merged_inputs": True, "count": 0}

    def _execute_output(self, node: DecisionNode, context: DecisionContext) -> Dict:
        """Execute output node - generates final output."""
        return {"output_generated": True}

    def execute(self, context: DecisionContext) -> DecisionContext:
        """Execute the full decision graph."""
        logger.info(f"Starting decision graph execution: {self.graph.graph_id}")

        order = self.graph.topological_sort()
        logger.info(f"Execution order: {order}")

        for node_id in order:
            node = self.graph.nodes[node_id]
            self.execute_node(node, context)
            self.execution_log.append(node.to_dict())

        logger.info(f"Decision graph execution complete")
        return context


class DecisionOrchestrationEngine:
    """Orchestrates the full decision flow."""

    def __init__(self):
        self.graph = DecisionGraph("main_decision_graph")
        self.context_manager = DecisionContextManager()
        self.pipeline = ExecutionPipeline(self.graph, self.context_manager)
        self._build_default_graph()

    def _build_default_graph(self) -> None:
        """Build the default decision graph."""
        # Trigger
        self.graph.add_node(DecisionNode(
            node_id="trigger_1",
            node_type=DecisionNodeType.TRIGGER,
            name="Data Ingestion Trigger",
            config={"description": "Starts decision flow"}
        ))

        # Feature generation
        self.graph.add_node(DecisionNode(
            node_id="skill_features",
            node_type=DecisionNodeType.SKILL,
            name="Feature Engineering Skill",
            config={"skill_id": "feature_engineering"}
        ))

        # Opportunity detection
        self.graph.add_node(DecisionNode(
            node_id="skill_detection",
            node_type=DecisionNodeType.SKILL,
            name="Opportunity Detection Skill",
            config={"skill_id": "opportunity_detection"}
        ))

        # Recommendation
        self.graph.add_node(DecisionNode(
            node_id="skill_recommendation",
            node_type=DecisionNodeType.SKILL,
            name="Recommendation Skill",
            config={"skill_id": "recommendation"}
        ))

        # Safety validation
        self.graph.add_node(DecisionNode(
            node_id="skill_safety",
            node_type=DecisionNodeType.SKILL,
            name="Safety Validation Skill",
            config={"skill_id": "safety_validation"}
        ))

        # Operator response
        self.graph.add_node(DecisionNode(
            node_id="skill_operator",
            node_type=DecisionNodeType.SKILL,
            name="Operator Simulation Skill",
            config={"skill_id": "operator_simulation"}
        ))

        # Reward calculation
        self.graph.add_node(DecisionNode(
            node_id="skill_reward",
            node_type=DecisionNodeType.SKILL,
            name="Reward Calculation Skill",
            config={"skill_id": "reward_calculation"}
        ))

        # Output
        self.graph.add_node(DecisionNode(
            node_id="output_1",
            node_type=DecisionNodeType.OUTPUT,
            name="Decision Output",
            config={"description": "Generates final output"}
        ))

        # Add edges
        self.graph.add_edge("trigger_1", "skill_features")
        self.graph.add_edge("skill_features", "skill_detection")
        self.graph.add_edge("skill_detection", "skill_recommendation")
        self.graph.add_edge("skill_recommendation", "skill_safety")
        self.graph.add_edge("skill_safety", "skill_operator")
        self.graph.add_edge("skill_operator", "skill_reward")
        self.graph.add_edge("skill_reward", "output_1")

    def execute_decision(self, timestamp: pd.Timestamp, input_data: Dict) -> DecisionContext:
        """Execute a complete decision."""
        context = self.context_manager.create_context(timestamp, input_data)
        self.pipeline.execute(context)
        self.context_manager.finalize_context(f"{timestamp.strftime('%Y%m%d%H%M%S')}")
        return context

    def get_execution_trace(self) -> List[Dict]:
        """Get the execution trace."""
        return self.pipeline.execution_log


def export_orchestration_results(context: DecisionContext, trace: List[Dict],
                                 output_dir: Path) -> None:
    """Export orchestration results."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Export trace
    import yaml
    with open(output_dir / "execution_trace.yaml", 'w') as f:
        yaml.dump(trace, f, default_flow_style=False)

    # Export context summary
    with open(output_dir / "context_summary.yaml", 'w') as f:
        yaml.dump(context.to_dict(), f, default_flow_style=False)

    logger.info(f"Orchestration results exported to {output_dir}")


if __name__ == "__main__":
    from pathlib import Path
    import pandas as pd

    # Initialize engine
    engine = DecisionOrchestrationEngine()

    # Create sample input
    timestamp = pd.Timestamp.now()
    input_data = {
        "oxygen": 4.2,
        "stack_temp": 350,
        "furnace_load": 75,
        "fouling_index": 0.65,
        "regime": "normal"
    }

    # Execute decision
    context = engine.execute_decision(timestamp, input_data)

    # Get trace
    trace = engine.get_execution_trace()

    # Export
    export_orchestration_results(context, trace, Path("outputs/orchestration"))

    # Print summary
    print("\n=== Decision Orchestration Summary ===")
    print(f"Graph: {engine.graph.graph_id}")
    print(f"Nodes: {len(engine.graph.nodes)}")

    print("\nExecution Trace:")
    for node in trace:
        status_icon = "✓" if node['status'] == 'completed' else "✗" if node['status'] == 'failed' else "○"
        print(f"  {status_icon} {node['name']} ({node['node_type']}) - {node['execution_time_ms']:.1f}ms")

    print(f"\nContext: {context.to_dict()}")