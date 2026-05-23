# Deployment Guide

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
