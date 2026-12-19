"""
Verify the AzLingua development environment.

Run from the project root:
    python scripts/verify_environment.py
"""

import importlib
import random
import subprocess
import sys
import unicodedata
from importlib.metadata import version
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def check_python() -> None:
    """Verify Python version and virtual environment."""

    print("\n[1/6] Python environment")

    if sys.version_info < (3, 13):
        raise RuntimeError("Python 3.13 or higher is required.")

    if sys.prefix == sys.base_prefix:
        raise RuntimeError("Virtual environment is not active.")

    print(f"Python version: {sys.version.split()[0]}")
    print(f"Python executable: {sys.executable}")
    print("Virtual environment: PASS")


def check_dependencies() -> None:
    """Verify required development dependencies."""

    print("\n[2/6] Dependencies")

    dependencies = {
        "numpy": "numpy",
        "pandas": "pandas",
        "matplotlib": "matplotlib",
        "seaborn": "seaborn",
        "scikit-learn": "sklearn",
        "scipy": "scipy",
        "joblib": "joblib",
        "tqdm": "tqdm",
        "ipykernel": "ipykernel",
        "nbformat": "nbformat",
        "ipywidgets": "ipywidgets",
    }

    for package_name, module_name in dependencies.items():
        importlib.import_module(module_name)
        print(f"{package_name:<20} {version(package_name)}")

    subprocess.run(
        [sys.executable, "-m", "pip", "check"],
        check=True,
    )

    print("Dependencies: PASS")


def check_package() -> None:
    """Verify the editable AzLingua installation."""

    print("\n[3/6] AzLingua package")

    import azlingua

    expected_path = (
        PROJECT_ROOT / "src" / "azlingua" / "__init__.py"
    ).resolve()

    actual_path = Path(azlingua.__file__).resolve()

    if actual_path != expected_path:
        raise RuntimeError("Incorrect AzLingua package location.")

    if azlingua.__version__ != version("azlingua"):
        raise RuntimeError("Package version mismatch.")

    print(f"Package version: {azlingua.__version__}")
    print(f"Package location: {actual_path}")
    print("Package installation: PASS")


def check_unicode() -> None:
    """Verify Azerbaijani Unicode support."""

    print("\n[4/6] Azerbaijani Unicode")

    characters = "əƏıİöÖüÜğĞçÇşŞ"

    encoded = characters.encode("utf-8")
    decoded = encoded.decode("utf-8")
    normalized = unicodedata.normalize("NFC", decoded)

    if normalized != characters:
        raise RuntimeError("Unicode verification failed.")

    print(f"Verified characters: {len(characters)}")
    print("Unicode support: PASS")


def check_reproducibility() -> None:
    """Verify Python and NumPy reproducibility."""

    print("\n[5/6] Reproducibility")

    import numpy as np

    from azlingua.utils.seed import RANDOM_SEED, set_seed

    set_seed()
    python_first = random.random()
    numpy_first = np.random.rand(10)

    set_seed()
    python_second = random.random()
    numpy_second = np.random.rand(10)

    if python_first != python_second:
        raise RuntimeError("Python reproducibility failed.")

    if not np.array_equal(numpy_first, numpy_second):
        raise RuntimeError("NumPy reproducibility failed.")

    print(f"Random seed: {RANDOM_SEED}")
    print("Reproducibility: PASS")


def check_vectorization() -> None:
    """Verify basic Azerbaijani TF-IDF vectorization."""

    print("\n[6/6] NLP vectorization")

    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer

    documents = [
        "Məhsul çox yaxşıdır.",
        "Xidmət zəifdir.",
        "Sifariş çatdırıldı.",
    ]

    vectorizer = TfidfVectorizer(
        lowercase=False,
        ngram_range=(1, 2),
    )

    matrix = vectorizer.fit_transform(documents)
    features = vectorizer.get_feature_names_out()

    if matrix.shape[0] != len(documents):
        raise RuntimeError("Unexpected document count.")

    if "Məhsul" not in features:
        raise RuntimeError("Azerbaijani token verification failed.")

    if not np.isfinite(matrix.data).all():
        raise RuntimeError("Invalid TF-IDF values detected.")

    print(f"Documents: {matrix.shape[0]}")
    print(f"Features: {matrix.shape[1]}")
    print("TF-IDF vectorization: PASS")


def main() -> int:
    """Run all environment verification checks."""

    print("=" * 55)
    print("AzLingua - Development Environment Audit")
    print("=" * 55)

    checks = [
        check_python,
        check_dependencies,
        check_package,
        check_unicode,
        check_reproducibility,
        check_vectorization,
    ]

    try:
        for check in checks:
            check()

    except Exception as error:
        print(f"\nFAILED: {type(error).__name__}: {error}")
        return 1

    print("\n" + "=" * 55)
    print("All 6 environment checks passed.")
    print("AzLingua is ready for data collection.")
    print("=" * 55)

    return 0


if __name__ == "__main__":
    sys.exit(main())