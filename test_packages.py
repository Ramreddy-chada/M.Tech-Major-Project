#!/usr/bin/env python3
"""
Test script to verify all required packages are installed.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

def test_imports():
    """Test if all required packages can be imported."""
    packages = [
        ('numpy', 'np'),
        ('pandas', 'pd'),
        ('cv2', 'cv2'),
        ('PIL', 'PIL'),
        ('textblob', 'TextBlob'),
        ('nltk', 'nltk'),
        ('sklearn', 'sklearn'),
        ('yaml', 'yaml')
    ]
    
    print("Testing package imports...")
    all_good = True
    
    for package, alias in packages:
        try:
            if package == 'cv2':
                import cv2
            elif package == 'PIL':
                from PIL import Image
            elif package == 'textblob':
                from textblob import TextBlob
            elif package == 'nltk':
                import nltk
            elif package == 'sklearn':
                from sklearn.ensemble import RandomForestClassifier
            elif package == 'yaml':
                import yaml
            else:
                exec(f"import {package} as {alias}")
            
            print(f"✓ {package} imported successfully")
        except ImportError as e:
            print(f"✗ {package} import failed: {e}")
            all_good = False
    
    return all_good

if __name__ == "__main__":
    if test_imports():
        print("\n🎉 All packages are installed correctly!")
        print("You can now run the fake profile detection system.")
    else:
        print("\n❌ Some packages are missing.")
        print("Please run: pip install -r requirements.txt") 