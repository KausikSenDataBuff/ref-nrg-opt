# Refinery Energy Optimization Decision Engine
# Version: 0.1.0

FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create output directories
RUN mkdir -p outputs/logs outputs/data outputs/features outputs/detection \
    outputs/recommendation outputs/safety outputs/operator \
    outputs/experimentation outputs/rewards outputs/learning \
    outputs/orchestration outputs/visualization outputs/economics

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV APP_NAME=refinery_energy_ai
ENV APP_VERSION=0.1.0

# Default command
CMD ["python", "main.py"]
