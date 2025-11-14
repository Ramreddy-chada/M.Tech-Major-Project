#!/usr/bin/env python3
"""
Test script to verify imports work for web app.
"""

import os
import sys

# Add the project root to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, 'src'))

print(f"Project root: {project_root}")
print(f"Python path includes: {[p for p in sys.path if 'Major Project' in p]}")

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
    from utils.config import get_default_config
    print("✓ Utils import successful")
except ImportError as e:
    print(f"✗ Utils import failed: {e}")

print("\nImport test completed!") 