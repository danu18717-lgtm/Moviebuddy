import importlib.util
import sys


def test_python_version_3_11():
    assert sys.version_info[:2] == (3, 11), f"Expected Python 3.11, got {sys.version}"


def test_required_packages_importable():
    for pkg in ("openpyxl", "pandas", "fastembed", "chromadb", "groq", "dotenv", "fastapi", "uvicorn"):
        assert importlib.util.find_spec(pkg) is not None, f"Missing package: {pkg}"


def test_heavy_ml_packages_absent():
    for forbidden in ("torch", "sentence_transformers"):
        assert importlib.util.find_spec(forbidden) is None, f"Forbidden heavy package installed: {forbidden}"
