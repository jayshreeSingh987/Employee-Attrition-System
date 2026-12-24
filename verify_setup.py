"""
Employee Attrition Analysis and Prediction System
Development Environment Verification
"""

import sys
import importlib
from importlib.metadata import version


# Required packages and their Python import names
REQUIRED_PACKAGES = {
    "pandas": "pandas",
    "numpy": "numpy",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "plotly": "plotly",
    "scikit-learn": "sklearn",
    "streamlit": "streamlit",
    "joblib": "joblib",
    "openpyxl": "openpyxl",
    "reportlab": "reportlab",
    "jupyter": "jupyter_core",
    "ipykernel": "ipykernel",
    "pytest": "pytest",
}


def verify_environment():
    """Check Python and required library installations."""

    print("=" * 60)
    print("EMPLOYEE ATTRITION SYSTEM")
    print("Environment Verification")
    print("=" * 60)

    print(f"\nPython Version: {sys.version.split()[0]}")
    print(f"Python Location: {sys.executable}")

    virtual_env = sys.prefix != sys.base_prefix

    if virtual_env:
        print("Virtual Environment: ACTIVE")
    else:
        print("Virtual Environment: INACTIVE")

    print("\nChecking required libraries...\n")

    successful = 0
    failed = []

    for package_name, import_name in REQUIRED_PACKAGES.items():
        try:
            importlib.import_module(import_name)
            package_version = version(package_name)

            print(f"[PASS] {package_name:<20} {package_version}")
            successful += 1

        except Exception as error:
            print(f"[FAIL] {package_name:<20} {error}")
            failed.append(package_name)

    print("\n" + "=" * 60)
    print("VERIFICATION SUMMARY")
    print("=" * 60)

    print(f"Total Libraries : {len(REQUIRED_PACKAGES)}")
    print(f"Successful      : {successful}")
    print(f"Failed          : {len(failed)}")

    if not failed and virtual_env:
        print("\nEnvironment verification successful!")
        print("Ready for project development.")
        return True

    if failed:
        print("\nLibraries requiring attention:")

        for package in failed:
            print(f"- {package}")

    if not virtual_env:
        print("\nPlease activate your virtual environment.")

    return False


if __name__ == "__main__":
    sys.exit(0 if verify_environment() else 1)