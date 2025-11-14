#!/usr/bin/env python3
"""
Main entry point for the Multi-Modal Fake Profile Detection System.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from fusion.multimodal_detector import MultiModalDetector
from utils.config import load_config, get_default_config
from utils.logger import setup_logger

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Multi-Modal Fake Profile Detection System"
    )
    parser.add_argument(
        "--profile_data", 
        type=str, 
        required=True,
        help="Path to profile data JSON file"
    )
    parser.add_argument(
        "--output", 
        type=str, 
        default="results.json",
        help="Output file path for results"
    )
    parser.add_argument(
        "--config", 
        type=str, 
        default="config/default.yaml",
        help="Configuration file path"
    )
    parser.add_argument(
        "--verbose", 
        action="store_true",
        help="Enable verbose logging"
    )
    return parser.parse_args()

def main():
    """Main function."""
    args = parse_arguments()
    
    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logger = setup_logger(log_level)
    
    try:
        # Load configuration
        try:
            config = load_config(args.config)
            logger.info(f"Configuration loaded from {args.config}")
        except FileNotFoundError:
            config = get_default_config()
            logger.info("Using default configuration")
        
        # Initialize multi-modal detector
        detector = MultiModalDetector(config)
        logger.info("Multi-modal detector initialized")
        
        # Load profile data
        with open(args.profile_data, 'r') as f:
            profile_data = json.load(f)
        logger.info(f"Loaded profile data from {args.profile_data}")
        
        # Perform multi-modal detection
        results = detector.detect_fake_profile(profile_data)
        logger.info("Multi-modal detection completed")
        
        # Save results
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved to {args.output}")
        
        # Print summary
        print("\n" + "="*50)
        print("FAKE PROFILE DETECTION RESULTS")
        print("="*50)
        print(f"Profile ID: {results.get('profile_id', 'Unknown')}")
        print(f"Overall Score: {results.get('overall_score', 0):.3f}")
        print(f"Classification: {results.get('classification', 'Unknown')}")
        print(f"Confidence: {results.get('confidence', 0):.3f}")
        
        print("\nModality Scores:")
        for modality, score in results.get('modality_scores', {}).items():
            print(f"  {modality}: {score:.3f}")
        
        print("\nRisk Factors:")
        for factor in results.get('risk_factors', []):
            print(f"  - {factor}")
        
        print("\nDetailed Results:")
        for modality, modality_result in results.get('modality_results', {}).items():
            print(f"\n{modality.upper()} ANALYSIS:")
            print(f"  Fake Probability: {modality_result.get('fake_probability', 0):.3f}")
            print(f"  Confidence: {modality_result.get('confidence', 0):.3f}")
            print(f"  Risk Factors: {len(modality_result.get('risk_factors', []))}")
        
    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON format: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main() 