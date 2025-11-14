#!/usr/bin/env python3
"""
Test script to check if imports work correctly.
"""

import sys
import os

# Add the src directory to the Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

try:
    from fusion.multimodal_detector import MultiModalDetector
    print("✓ Fusion import successful")
except ImportError as e:
    print(f"✗ Fusion import failed: {e}")

try:
    from text_analysis.text_detector import TextDetector
    print("✓ Text detector import successful")
except ImportError as e:
    print(f"✗ Text detector import failed: {e}")

try:
    from image_analysis.image_detector import ImageDetector
    print("✓ Image detector import successful")
except ImportError as e:
    print(f"✗ Image detector import failed: {e}")

try:
    from behavioral_analysis.behavioral_detector import BehavioralDetector
    print("✓ Behavioral detector import successful")
except ImportError as e:
    print(f"✗ Behavioral detector import failed: {e}")

try:
    from utils.config import get_default_config
    print("✓ Utils import successful")
except ImportError as e:
    print(f"✗ Utils import failed: {e}")

print("\nAll imports tested!") 