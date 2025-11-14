#!/usr/bin/env python3
"""
Script to fix import statements in the fake profile detection system.
"""

import os
import re

def fix_imports_in_file(file_path):
    """Fix import statements in a file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Replace src. imports with relative imports
    content = re.sub(r'from src\.', 'from ', content)
    content = re.sub(r'import src\.', 'import ', content)
    
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"Fixed imports in {file_path}")

def main():
    """Fix imports in all Python files."""
    files_to_fix = [
        'src/main.py',
        'src/text_analysis/text_detector.py'
    ]
    
    for file_path in files_to_fix:
        if os.path.exists(file_path):
            fix_imports_in_file(file_path)
        else:
            print(f"File not found: {file_path}")

if __name__ == "__main__":
    main() 