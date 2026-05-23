"""
Stage 16 - Production Readiness Preparation

Prepares architecture for future scaling:
- streaming data support
- APIs
- Docker
- cloud deployment
- microservices
- real refinery historians
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import yaml

logger = logging.getLogger(__name__)


@dataclass
class ProductionConfig:
    """Configuration for production deployment."""
    app_name: str = "refinery_energy_ai"
    version: str = "0.1.0"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    docker_base_image: str = "python:3.11-slim"
    enable_streaming: bool = False
    enable_api: bool = True
    enable_metrics: bool = True


class ProductionReadinessChecker:
    """Checks and documents production readiness gaps and improvements."""

    def __init__(self):
        self.findings: List[Dict] = []
        self.recommendations: List[str] = []

    def check_modularity(self) -> Dict:
        """Check modular architecture readiness."""
        modules = [
            "app/data/generator.py",
            "app/features/engineering.py",
            "app/features/eda.py",
            "app/detection/engine.py",
            "app/recommendation/engine.py",
            "app/safety/validator.py",
            "app/operator/simulator.py",
            "app/experimentation/ab_test.py",
            "app/rewards/engine.py",
            "app/learning/rl_agent.py",
            "app/orchestration/engine.py",
            "app/orchestration/pipeline.py",
            "app/visualization/dashboards.py",
            "app/economics/evaluator.py"
        ]

        all_exist = True
        for mod in modules:
            if not Path(mod).exists():
                all_exist = False
                self.findings.append({"module": mod, "status": "missing"})

        return {
            "aspect": "modular_architecture",
            "status": "ready" if all_exist else "needs_work",
            "modules_found": sum(1 for m in modules if Path(m).exists()),
            "modules_total": len(modules)
        }

    def check_configuration(self) -> Dict:
        """Check configuration management."""
        config_files = [
            "configs/config.yaml",
            "configs/logging.yaml"
        ]

        all_exist = True
        for cfg in config_files:
            if not Path(cfg).exists():
                all_exist = False

        return {
            "aspect": "configuration_management",
            "status": "ready" if all_exist else "needs_work",
            "externalized": all_exist
        }

    def check_logging(self) -> Dict:
        """Check logging implementation."""
        log_dirs = ["outputs/logs"]
        all_exist = all(Path(d).exists() for d in log_dirs)

        return {
            "aspect": "structured_logging",
            "status": "ready" if all_exist else "needs_work",
            "outputs": log_dirs
        }

    def check_testing(self) -> Dict:
        """Check testing readiness."""
        tests_dir = Path("tests")
        test_files = list(tests_dir.glob("test_*.py")) if tests_dir.exists() else []

        return {
            "aspect": "testing",
            "status": "minimal" if len(test_files) < 5 else "ready",
            "test_files_found": len(test_files),
            "recommendation": "Add comprehensive pytest coverage"
        }

    def check_docker(self) -> Dict:
        """Check Docker readiness."""
        docker_files = ["Dockerfile", "docker-compose.yml", ".dockerignore"]
        existing = [f for f in docker_files if Path(f).exists()]

        return {
            "aspect": "docker_containerization",
            "status": "not_ready" if not existing else "ready",
            "files_found": existing,
            "files_missing": [f for f in docker_files if f not in existing]
        }

    def check_api(self) -> Dict:
        """Check API readiness."""
        api_module = Path("app/api")
        api_exists = api_module.exists()

        return {
            "aspect": "api_exposure",
            "status": "not_ready" if not api_exists else "ready",
            "recommendation": "Create FastAPI/Flask REST API for production"
        }

    def check_streaming(self) -> Dict:
        """Check streaming data readiness."""
        return {
            "aspect": "streaming_support",
            "status": "not_ready",
            "recommendation": "Integrate Apache Kafka or similar for real-time data"
        }

    def check_monitoring(self) -> Dict:
        """Check monitoring readiness."""
        return {
            "aspect": "monitoring_observability",
            "status": "not_ready",
            "recommendation": "Add Prometheus metrics and Grafana dashboards"
        }

    def run_all_checks(self) -> Dict:
        """Run all production readiness checks."""
        checks = [
            self.check_modularity,
            self.check_configuration,
            self.check_logging,
            self.check_testing,
            self.check_docker,
            self.check_api,
            self.check_streaming,
            self.check_monitoring
        ]

        results = []
        for check in checks:
            result = check()
            results.append(result)
            logger.info(f"Production check: {result['aspect']} - {result['status']}")

        ready_count = sum(1 for r in results if r['status'] == 'ready')
        logger.info(f"Production readiness: {ready_count}/{len(results)} aspects ready")

        return {
            "checks": results,
            "ready_aspects": ready_count,
            "total_aspects": len(results),
            "overall_status": "ready" if ready_count >= len(results) * 0.5 else "needs_work"
        }


class ProductionReadinessGenerator:
    """Generates production-ready artifacts."""

    def __init__(self, config: ProductionConfig):
        self.config = config

    def generate_dockerfile(self) -> str:
        """Generate production Dockerfile."""
        return f'''# Refinery Energy Optimization Decision Engine
# Version: {self.config.version}

FROM {self.config.docker_base_image}

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \\
    gcc \\
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create output directories
RUN mkdir -p outputs/logs outputs/data outputs/features outputs/detection \\
    outputs/recommendation outputs/safety outputs/operator \\
    outputs/experimentation outputs/rewards outputs/learning \\
    outputs/orchestration outputs/visualization outputs/economics

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV APP_NAME={self.config.app_name}
ENV APP_VERSION={self.config.version}

# Default command
CMD ["python", "main.py"]
'''

    def generate_docker_compose(self) -> str:
        """Generate docker-compose.yml for local development."""
        return f'''version: '3.8'

services:
  refinery-energy-ai:
    build: .
    container_name: refinery_energy_ai
    ports:
      - "{self.config.api_port}:8000"
    volumes:
      - ./outputs:/app/outputs
      - ./configs:/app/configs
    environment:
      - APP_NAME={self.config.app_name}
      - LOG_LEVEL=INFO
    restart: unless-stopped

  # Optional: Redis for caching
  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"
    volumes:
      - redis_data:/data

  # Optional: Prometheus for metrics
  prometheus:
    image: prom/prometheus:latest
    ports:
      - "9090:9090"
    volumes:
      - ./configs/prometheus.yml:/etc/prometheus/prometheus.yml

volumes:
  redis_data:
'''

    def generate_api_spec(self) -> str:
        """Generate OpenAPI spec for REST API."""
        return '''
openapi: 3.0.0
info:
  title: Refinery Energy Optimization API
  version: 0.1.0
  description: REST API for refinery energy optimization decision engine

paths:
  /health:
    get:
      summary: Health check
      responses:
        200:
          description: Service is healthy

  /recommendations:
    get:
      summary: Get optimization recommendations
      parameters:
        - name: limit
          in: query
          schema:
            type: integer
            default: 100
      responses:
        200:
          description: List of recommendations

  /opportunities:
    get:
      summary: Get detected opportunities
      responses:
        200:
          description: List of opportunities

  /economics:
    get:
      summary: Get economic evaluation
      responses:
        200:
          description: Economic metrics
'''

    def generate_deployment_guide(self) -> str:
        """Generate deployment guide markdown."""
        return '''# Deployment Guide

## Local Development

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run application
python main.py
```

## Docker Deployment

```bash
# Build image
docker build -t refinery_energy_ai:latest .

# Run container
docker run -p 8000:8000 refinery_energy_ai:latest
```

## Docker Compose (with Redis and Prometheus)

```bash
docker-compose up -d
```

## Cloud Deployment (AWS/GCP/Azure)

1. Push Docker image to cloud registry
2. Use cloud container service (ECS/GKE/ACI)
3. Configure environment variables
4. Set up monitoring and alerting

## Production Checklist

- [ ] All configuration externalized
- [ ] Logging configured and tested
- [ ] Health check endpoint implemented
- [ ] API documentation complete
- [ ] Metrics exposed (Prometheus)
- [ ] Docker image built and tested
- [ ] CI/CD pipeline configured
- [ ] Security scanning completed
'''


def generate_production_artifacts(output_dir: Path) -> Dict:
    """Generate all production readiness artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)

    config = ProductionConfig()
    generator = ProductionReadinessGenerator(config)
    checker = ProductionReadinessChecker()

    # Run checks
    check_results = checker.run_all_checks()

    # Generate artifacts
    artifacts = {}

    # Dockerfile
    dockerfile_content = generator.generate_dockerfile()
    dockerfile_path = output_dir / "Dockerfile"
    dockerfile_path.write_text(dockerfile_content)
    artifacts["dockerfile"] = str(dockerfile_path)

    # docker-compose.yml
    compose_content = generator.generate_docker_compose()
    compose_path = output_dir / "docker-compose.yml"
    compose_path.write_text(compose_content)
    artifacts["docker_compose"] = str(compose_path)

    # API spec
    api_spec_content = generator.generate_api_spec()
    api_spec_path = output_dir / "api_spec.yaml"
    api_spec_path.write_text(api_spec_content)
    artifacts["api_spec"] = str(api_spec_path)

    # Deployment guide
    deploy_guide_content = generator.generate_deployment_guide()
    deploy_guide_path = output_dir / "DEPLOYMENT.md"
    deploy_guide_path.write_text(deploy_guide_content)
    artifacts["deployment_guide"] = str(deploy_guide_path)

    # Production readiness report
    report = {
        "check_results": check_results,
        "artifacts_generated": list(artifacts.keys()),
        "recommendations": checker.recommendations
    }

    report_path = output_dir / "production_readiness_report.yaml"
    with open(report_path, 'w') as f:
        yaml.dump(report, f, default_flow_style=False)
    artifacts["report"] = str(report_path)

    logger.info(f"Generated {len(artifacts)} production artifacts")
    return artifacts


if __name__ == "__main__":
    from pathlib import Path

    output_dir = Path("outputs/production")
    artifacts = generate_production_artifacts(output_dir)

    print("\n=== Production Readiness Report ===")
    print(f"\nArtifacts generated:")
    for name, path in artifacts.items():
        print(f"  {name}: {path}")

    print(f"\n=== Readiness Checks ===")
    checker = ProductionReadinessChecker()
    results = checker.run_all_checks()

    print(f"\nOverall status: {results['overall_status']}")
    print(f"Ready: {results['ready_aspects']}/{results['total_aspects']}")

    for check in results['checks']:
        status_icon = "✓" if check['status'] == 'ready' else "✗"
        print(f"  {status_icon} {check['aspect']}: {check['status']}")