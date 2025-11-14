#!/usr/bin/env python3
"""
Test script to identify and fix errors in the fake profile detection system.
"""

import sys
import os
from pathlib import Path

def test_imports():
    """Test if all required packages can be imported."""
    print("Testing imports...")
    
    try:
        import numpy as np
        print("✓ numpy imported successfully")
    except ImportError as e:
        print(f"✗ numpy import failed: {e}")
        return False
    
    try:
        import pandas as pd
        print("✓ pandas imported successfully")
    except ImportError as e:
        print(f"✗ pandas import failed: {e}")
        return False
    
    try:
        from textblob import TextBlob
        print("✓ textblob imported successfully")
    except ImportError as e:
        print(f"✗ textblob import failed: {e}")
        return False
    
    try:
        import nltk
        print("✓ nltk imported successfully")
    except ImportError as e:
        print(f"✗ nltk import failed: {e}")
        return False
    
    try:
        from sklearn.ensemble import RandomForestClassifier
        print("✓ sklearn imported successfully")
    except ImportError as e:
        print(f"✗ sklearn import failed: {e}")
        return False
    
    try:
        import yaml
        print("✓ yaml imported successfully")
    except ImportError as e:
        print(f"✗ yaml import failed: {e}")
        return False
    
    return True

def test_nltk_data():
    """Test if NLTK data is available."""
    print("\nTesting NLTK data...")
    
    try:
        import nltk
        nltk.data.find('tokenizers/punkt')
        print("✓ NLTK punkt tokenizer available")
    except LookupError:
        print("✗ NLTK punkt tokenizer not found, attempting download...")
        try:
            nltk.download('punkt')
            print("✓ NLTK punkt tokenizer downloaded successfully")
        except Exception as e:
            print(f"✗ Failed to download NLTK punkt: {e}")
            return False
    
    try:
        import nltk
        nltk.data.find('corpora/stopwords')
        print("✓ NLTK stopwords available")
    except LookupError:
        print("✗ NLTK stopwords not found, attempting download...")
        try:
            nltk.download('stopwords')
            print("✓ NLTK stopwords downloaded successfully")
        except Exception as e:
            print(f"✗ Failed to download NLTK stopwords: {e}")
            return False
    
    return True

def test_directories():
    """Test if required directories exist."""
    print("\nTesting directories...")
    
    required_dirs = ['models', 'logs', 'data', 'config']
    
    for dir_name in required_dirs:
        dir_path = Path(dir_name)
        if dir_path.exists():
            print(f"✓ {dir_name}/ directory exists")
        else:
            print(f"✗ {dir_name}/ directory missing, creating...")
            try:
                dir_path.mkdir(parents=True, exist_ok=True)
                print(f"✓ {dir_name}/ directory created")
            except Exception as e:
                print(f"✗ Failed to create {dir_name}/ directory: {e}")
                return False
    
    return True

def test_config_files():
    """Test if configuration files exist."""
    print("\nTesting configuration files...")
    
    config_file = Path("config/default.yaml")
    if config_file.exists():
        print("✓ config/default.yaml exists")
    else:
        print("✗ config/default.yaml missing")
        return False
    
    return True

def test_sample_data():
    """Test if sample data exists."""
    print("\nTesting sample data...")
    
    sample_file = Path("data/sample_profile.json")
    if sample_file.exists():
        print("✓ data/sample_profile.json exists")
    else:
        print("✗ data/sample_profile.json missing")
        return False
    
    return True

def test_text_detector():
    """Test if text detector can be imported and initialized."""
    print("\nTesting text detector...")
    
    try:
        from src.text_analysis.text_detector import TextDetector
        from src.utils.config import get_default_config
        
        config = get_default_config()
        detector = TextDetector(config['text_analysis'])
        print("✓ TextDetector initialized successfully")
        
        # Test with sample data
        test_data = {
            'bio': 'Test bio',
            'posts': ['Test post'],
            'comments': ['Test comment'],
            'username': 'test_user'
        }
        
        result = detector.detect_fake(test_data)
        print("✓ Text detection test completed successfully")
        print(f"  Fake probability: {result['fake_probability']:.3f}")
        
    except Exception as e:
        print(f"✗ Text detector test failed: {e}")
        return False
    
    return True

def main():
    """Run all tests."""
    print("="*50)
    print("FAKE PROFILE DETECTION SYSTEM - ERROR CHECK")
    print("="*50)
    
    tests = [
        test_imports,
        test_nltk_data,
        test_directories,
        test_config_files,
        test_sample_data,
        test_text_detector
    ]
    
    all_passed = True
    for test in tests:
        if not test():
            all_passed = False
            print(f"\n❌ Test failed: {test.__name__}")
        else:
            print(f"\n✅ Test passed: {test.__name__}")
    
    print("\n" + "="*50)
    if all_passed:
        print("🎉 ALL TESTS PASSED! System is ready to use.")
        print("\nTo run the system:")
        print("python src/main.py --profile_data data/sample_profile.json --output results.json")
    else:
        print("❌ SOME TESTS FAILED! Please fix the issues above.")
    print("="*50)

if __name__ == "__main__":
    main() 