# Refinery Energy Optimization Decision Engine

**Version:** 0.1.0

A standalone Python application for refinery energy optimization using recommender systems, operator-in-the-loop reinforcement learning, A/B testing, policy learning, and decision orchestration.

## Quick Start

```bash
cd refinery_energy_ai

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt

# Run the application
python main.py

# Run end-to-end pipeline
.venv/bin/python -m app.orchestration.pipeline
```

## Project Structure

```
refinery_energy_ai/
├── app/
│   ├── data/           # Synthetic data generator
│   ├── features/       # Feature engineering + EDA
│   ├── detection/      # Opportunity detection engine
│   ├── recommendation/ # Recommendation generation
│   ├── safety/         # Safety & constraint validation
│   ├── operator/       # Operator simulation layer
│   ├── experimentation/ # A/B testing framework
│   ├── rewards/        # Reward evaluation engine
│   ├── learning/       # Reinforcement learning (contextual bandits)
│   ├── orchestration/  # Decision orchestration + E2E pipeline
│   ├── visualization/  # Interactive dashboards
│   ├── economics/      # Economic evaluation
│   └── production/     # Production readiness
├── configs/            # YAML configuration files
├── notebooks/         # Jupyter notebooks (13 stage notebooks)
├── outputs/           # Generated data, models, dashboards
├── tests/             # Test suite
├── main.py            # Application entry point
└── requirements.txt   # Python dependencies
```

## Usage

### Running the Application

```bash
# Activate virtual environment
source .venv/bin/activate

# Run main application (Stage 01 bootstrap)
python main.py

# Run individual modules
.venv/bin/python -m app.data.generator          # Generate synthetic data
.venv/bin/python -m app.features.eda           # Run EDA
.venv/bin/python -m app.features.engineering   # Generate features
.venv/bin/python -m app.detection.engine      # Detect opportunities
.venv/bin/python -m app.recommendation.engine # Generate recommendations
.venv/bin/python -m app.safety.validator      # Validate safety
.venv/bin/python -m app.operator.simulator    # Simulate operators
.venv/bin/python -m app.experimentation.ab_test # A/B testing
.venv/bin/python -m app.rewards.engine         # Compute rewards
.venv/bin/python -m app.learning.rl_agent     # RL learning
.venv/bin/python -m app.orchestration.engine  # Decision orchestration
.venv/bin/python -m app.orchestration.pipeline # End-to-end pipeline
.venv/bin/python -m app.visualization.dashboards # Generate dashboards
.venv/bin/python -m app.economics.evaluator    # Economic evaluation
```

### Running the End-to-End Pipeline

```bash
.venv/bin/python -m app.orchestration.pipeline
```

### Running Notebooks

```bash
# Start Jupyter
jupyter notebook notebooks/
```

Open any `stage_##_*.ipynb` notebook to see that stage's analysis and visualizations.

## Key Results

| Metric | Value |
|--------|-------|
| Opportunities detected | 7,737 |
| Recommendations generated | 6,718 |
| Safe recommendations | 4,947 (73.6%) |
| Operator acceptance rate | 67.6% |
| A/B test winner | Aggressive policy |
| Annual fuel savings | $60.3M |
| NPV (20 years) | $582.7M |
| CO2 reduction | 4,822 tons/year |
| Payback period | 6 months |

## Architecture

The system implements a closed-loop optimization flow:

```
Data → Features → Detection → Recommendation → Safety
    → Operator Decision → Outcome → Reward → Learning → Dashboard
```

**Modules:**
- **data/** - Synthetic refinery furnace data generator
- **features/** - Rolling averages, oxygen deviation, fouling severity, stability scores
- **detection/** - Rule-based + threshold scoring for opportunity detection
- **recommendation/** - Action recommendations with confidence and expected benefit
- **safety/** - Constraint validation (oxygen min/max, temperature limits, change rates)
- **operator/** - Conservative/aggressive/balanced operator simulation
- **experimentation/** - A/B testing comparing policies with statistical significance
- **rewards/** - Weighted reward functions (energy 40%, stability 25%, acceptance 20%, safety 15%)
- **learning/** - Contextual bandits with epsilon-greedy exploration
- **orchestration/** - Decision graph with skill invocation
- **visualization/** - Plotly-based interactive dashboards
- **economics/** - NPV, ROI, payback period, CO2 reduction calculations

## Configuration

All parameters are externalized in `configs/config.yaml` and `configs/logging.yaml`. Key parameters include:
- Oxygen optimal range (3.0-3.5%)
- Stack temperature baseline (300°C)
- Rolling window sizes (1H/6H/24H)
- Safety thresholds for all constrained variables

## Production Readiness

The `outputs/production/` directory contains:
- `Dockerfile` - Container image definition
- `docker-compose.yml` - Local development stack
- `api_spec.yaml` - OpenAPI specification for REST API
- `DEPLOYMENT.md` - Deployment guide
- `production_readiness_report.yaml` - Readiness assessment

**Ready for:**
- Docker containerization
- Cloud deployment (AWS/GCP/Azure)
- REST API integration
- Streaming data (Kafka-ready)
- Real refinery historian integration

## Requirements

- Python 3.11+
- pandas, numpy, scikit-learn
- plotly, matplotlib
- pyyaml, pytest

See `requirements.txt` for full list.

## License

Proprietary - Internal Use Only