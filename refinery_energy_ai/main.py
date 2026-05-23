"""
Refinery Energy Optimization Decision Engine
Stage 01 - Project Bootstrap
"""

import logging
import logging.config
import os
import sys
from pathlib import Path

import yaml


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def setup_logging(config: dict) -> None:
    """Initialize logging from configuration."""
    log_config_path = Path("configs/logging.yaml")
    if log_config_path.exists():
        with open(log_config_path, "r") as f:
            log_config = yaml.safe_load(f)
            logging.config.dictConfig(log_config)
    else:
        logging.basicConfig(
            level=logging.INFO,
            format=config["logging"]["format"]
        )


def create_output_folders(config: dict) -> None:
    """Create output directories defined in configuration."""
    logger = logging.getLogger(__name__)
    output_dir = Path(config["paths"]["outputs"])
    log_dir = Path(config["paths"]["logs"])
    data_dir = Path(config["paths"]["data"])

    for dir_path in [output_dir, log_dir, data_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created output directory: {dir_path}")


def initialize_application() -> None:
    """Main initialization routine."""
    # Ensure all output directories exist before any logging
    config = load_config("configs/config.yaml")
    create_output_folders(config)

    # Now safe to configure logging - directories exist
    setup_logging(config)

    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info("Initializing Refinery Energy Optimization Decision Engine")
    logger.info("=" * 60)
    logger.info(f"Application: {config['application']['name']}")
    logger.info(f"Version: {config['application']['version']}")
    logger.info(f"Environment: {config['application']['environment']}")
    logger.info("Initialization complete.")


if __name__ == "__main__":
    initialize_application()