Refinery Energy Optimization Decision Engine Prototype
Project Overview

This project builds a standalone Python application for a refinery energy optimization decision engine using:

recommender systems,
operator-in-the-loop reinforcement,
A/B testing,
policy learning,
decision orchestration.

The implementation may be developed iteratively inside Claude Code, but the final application MUST:

run independently of Claude,
contain no Claude-specific runtime dependency,
be executable locally or in cloud notebooks,
follow production-quality modular design principles.

The system represents a simplified prototype of a future refinery operational intelligence platform aligned with:

energy optimization,
decision intelligence,
PlantBrain-style architectures,
closed-loop operational learning.
Core Design Principles
1. Standalone Executable System

The application MUST:

run entirely as standard Python code,
execute outside Claude Code,
support local execution,
support Google Colab,
support future containerization.

NEVER:

hardcode Claude-specific APIs,
depend on conversational state,
depend on proprietary runtime behavior.

Claude is only the development assistant.

2. Modular Architecture

Every major capability must be implemented as an isolated module.

Preferred structure:

refinery_energy_ai/
│
├── app/
│   ├── data/
│   ├── features/
│   ├── detection/
│   ├── recommendation/
│   ├── safety/
│   ├── operator/
│   ├── experimentation/
│   ├── rewards/
│   ├── learning/
│   ├── orchestration/
│   ├── visualization/
│   └── economics/
│
├── notebooks/
├── tests/
├── configs/
├── outputs/
├── docs/
│
├── main.py
├── requirements.txt
└── README.md
3. Incremental Development Strategy

The application MUST be developed stage-by-stage.

Each stage must:

execute successfully before moving ahead,
include validation,
include visualization,
produce reusable outputs,
avoid excessive coupling.

Do NOT jump ahead.

4. Development Philosophy

Prefer:

clarity over cleverness,
explainability over complexity,
deterministic logic before advanced AI,
business realism over academic novelty.

The prototype should feel like:

“A realistic refinery operational intelligence system.”

5. Technology Stack

Preferred stack:

Layer	Technology
Language	Python 3.11+
Notebook	Jupyter / Colab
Data	pandas, numpy
ML	scikit-learn
RL	contextual bandits / stable-baselines3
Visualization	plotly, matplotlib
Config	YAML
Storage	parquet / csv
Testing	pytest

Avoid unnecessary frameworks initially.

6. Coding Standards
General Rules
Use type hints.
Use docstrings.
Use dataclasses where appropriate.
Use small reusable functions.
Avoid monolithic notebooks.
Separate logic from visualization.
Logging

Use structured logging:

import logging

All major actions should log:

stage,
recommendation,
reward,
operator response,
policy outcome.
Configuration

All configurable parameters MUST be externalized.

Use:

YAML,
JSON,
or dataclass configs.

NEVER hardcode:

thresholds,
constraints,
optimization parameters.
7. Simulation Philosophy

This project initially uses synthetic refinery data.

Synthetic data should:

look operationally realistic,
include noise,
include drift,
include operational regimes,
include abnormal conditions.

Avoid toy random datasets.

8. Application Stages
STAGE 01 — Project Bootstrap
Objective

Create the foundational project structure.

Required Deliverables
Create:
folder structure,
requirements.txt,
README.md,
configuration files,
logging framework.
Requirements

The application must:

run with one command,
initialize correctly,
create output folders automatically.
Validation

Running:

python main.py

should:

initialize application,
load configs,
log startup,
exit successfully.
STAGE 02 — Synthetic Refinery Dataset Generator
Objective

Build realistic refinery furnace operational data.

Scope

Simulate:

furnace load,
oxygen,
fuel gas flow,
air flow,
stack temperature,
throughput,
ambient conditions,
fouling index.
Requirements

Dataset must:

be time-series,
include operating regimes,
include noise,
include anomalies,
include optimization opportunities.
Deliverables

Create:

dataset generator module,
exported parquet/csv,
metadata dictionary,
visualization notebook.
Validation

Visual inspection should show:

operational realism,
correlated variables,
energy inefficiency patterns.
STAGE 03 — Exploratory Data Analysis
Objective

Understand system behavior.

Required Analysis

Generate:

correlation matrix,
trend analysis,
efficiency curves,
anomaly regions,
operating envelopes.
Deliverables

Create:

EDA notebook,
plots,
baseline KPI calculations.
STAGE 04 — Feature Engineering Layer
Objective

Build reusable refinery features.

Features

Examples:

rolling averages,
oxygen deviation,
fuel efficiency ratio,
stack loss indicator,
fouling severity,
operational stability score.
Requirements

Feature generation must:

be modular,
support batch execution,
support future streaming.
STAGE 05 — Opportunity Detection Engine
Objective

Detect energy optimization opportunities.

Initial Implementation

Start with:

rule-based logic,
threshold scoring,
multivariate heuristics.
Future Extension

Architecture must allow:

anomaly detection,
ML scoring,
probabilistic scoring.
Deliverables

Generate:

opportunity score,
trigger events,
optimization candidates.
STAGE 06 — Recommendation Engine
Objective

Generate refinery optimization recommendations.

Initial Recommendations

Examples:

reduce excess oxygen,
adjust air/fuel ratio,
reduce stack losses.
Requirements

Recommendations must include:

recommended action,
confidence score,
expected benefit,
operational rationale.
Output Example
{
  "recommendation": "Reduce excess oxygen to 4.1%",
  "confidence": 0.87,
  "expected_savings": 1.2,
  "reason": "Stack losses elevated under stable load"
}
STAGE 07 — Safety & Constraint Validation
Objective

Prevent unsafe recommendations.

Constraints

Validate:

minimum oxygen,
temperature limits,
combustion stability,
APC conflicts.
Requirements

Unsafe recommendations MUST:

be rejected,
logged,
explained.
STAGE 08 — Operator Simulation Layer
Objective

Simulate refinery operator behavior.

Operator Types

Implement:

conservative,
aggressive,
balanced,
shift-based operators.
Behaviors

Operators may:

accept,
reject,
delay,
partially implement.
Requirements

Acceptance logic must depend on:

trust,
recommendation aggressiveness,
historical success,
shift profile.
STAGE 09 — A/B Testing Framework
Objective

Compare optimization policies.

Policies

Implement:

conservative policy,
aggressive policy.
Measurements

Track:

fuel savings,
stability,
acceptance,
overrides,
reward.
Statistical Evaluation

Implement:

rolling KPI comparison,
statistical significance,
policy scorecards.
STAGE 10 — Reward Engine
Objective

Evaluate recommendation effectiveness.

Reward Inputs

Include:

energy savings,
stability,
operator acceptance,
safety penalties.
Requirements

Reward functions must:

be configurable,
support experimentation,
support future RL.
STAGE 11 — Reinforcement Learning Layer
Objective

Implement adaptive recommendation learning.

Initial Recommendation

Use:

contextual bandits.

Avoid:

overly complex RL initially.
Learning Goal

Improve:

recommendation quality,
operator acceptance,
refinery KPIs.
STAGE 12 — Decision Engine Orchestration
Objective

Create reusable orchestration flow.

Components

Implement:

decision graph,
skill invocation,
context manager,
execution pipeline.
Requirements

Decision flow must:

be traceable,
be modular,
support future multi-agent expansion.
STAGE 13 — Visualization Layer
Objective

Create interactive operational dashboards.

Required Dashboards
Operational Dashboard
process variables,
recommendations,
outcomes.
Policy Dashboard
A/B performance,
reward evolution,
acceptance rate.
Decision Timeline
recommendations,
operator actions,
resulting outcomes.
STAGE 14 — Economic Evaluation Layer
Objective

Translate technical optimization into business value.

Metrics

Calculate:

fuel savings,
annualized value,
CO₂ reduction,
avoided losses.
Requirements

All economics must:

show assumptions,
be explainable,
be parameterized.
STAGE 15 — End-to-End Pipeline
Objective

Run full closed-loop simulation.

Pipeline Flow
Data
→ Features
→ Opportunity Detection
→ Recommendation
→ Safety Validation
→ Operator Decision
→ Outcome Simulation
→ Reward Evaluation
→ Policy Learning
→ Dashboard
STAGE 16 — Production Readiness Preparation
Objective

Prepare architecture for future scaling.

Required Improvements

Prepare for:

streaming data,
APIs,
Docker,
cloud deployment,
microservices,
real refinery historians.
9. Mandatory Architectural Constraints
MUST DO
Keep modules independent.
Keep business logic separated.
Maintain explainability.
Build reusable components.
Preserve refinery realism.
Always work on virtual environment .venv
always ask when in doubt

MUST NOT DO
No hidden state.
No notebook-only logic.
No hardcoded refinery assumptions.
No giant scripts.
No tightly coupled pipelines.
10. Documentation Requirements

Every stage must include:

architecture notes,
assumptions,
refinery interpretation,
limitations,
future extensions.
11. Expected Final Outcome

The completed application should demonstrate:

Functional Capabilities
refinery energy optimization,
contextual recommendations,
operator-in-the-loop learning,
A/B policy experimentation,
reinforcement-driven improvement,
decision orchestration.
Architectural Capabilities
modularity,
scalability,
explainability,
future PlantBrain alignment.
12. Final Instruction to Claude

When implementing each stage:

Complete ONLY the current stage.
Ensure executable correctness.
Validate outputs.
Avoid premature optimization.
Explain refinery interpretation.
Preserve extensibility.
Maintain production-style structure.

Do not skip stages.
Do not collapse architecture into notebooks.
Do not overcomplicate early phases.

Build the system incrementally as a real industrial AI platform prototype."