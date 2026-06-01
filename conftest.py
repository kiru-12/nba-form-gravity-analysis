"""
conftest.py
-----------
Pytest configuration: adds the project root to sys.path so that
'from src.form_analyzer import FormAnalyzer' works in all test files
without needing an editable install.
"""
import sys
from pathlib import Path

# Insert project root at the front of the module search path
sys.path.insert(0, str(Path(__file__).parent))
