"""
Configuration management utilities.
"""

import yaml
from pathlib import Path
from typing import Dict, Any


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    config_file = Path(config_path)
    
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


def get_default_config() -> Dict[str, Any]:
    """
    Get default configuration.
    
    Returns:
        Default configuration dictionary
    """
    return {
        "text_analysis": {
            "enabled": True,
            "model_path": "models/text_detector.pkl",
            "threshold": 0.7,
            "features": ["sentiment", "readability", "linguistic_patterns"]
        },
        "image_analysis": {
            "enabled": True,
            "model_path": "models/image_detector.h5",
            "threshold": 0.6,
            "image_size": [224, 224],
            "preprocessing": "resnet"
        },
        "behavioral_analysis": {
            "enabled": True,
            "model_path": "models/behavioral_detector.pkl",
            "threshold": 0.65,
            "features": ["activity_patterns", "interaction_frequency", "posting_times"]
        },
        "fusion": {
            "method": "weighted_average",
            "weights": {
                "text": 0.4,
                "image": 0.3,
                "behavioral": 0.3
            },
            "threshold": 0.7
        },
        "logging": {
            "level": "INFO",
            "file": "logs/detection.log"
        }
    } 