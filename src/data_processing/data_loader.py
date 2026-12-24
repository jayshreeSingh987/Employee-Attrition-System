"""Load and preview the employee attrition dataset."""

from pathlib import Path

import pandas as pd


# Start from this file so the loader works from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "employee_attrition.csv"


def load_data(file_path: Path = DATA_PATH) -> pd.DataFrame:
    """Read a CSV without modifying the original file."""
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    try:
        data = pd.read_csv(file_path, encoding="utf-8-sig")
    except pd.errors.EmptyDataError as error:
        raise ValueError("Dataset contains no employee records.") from error

    if data.empty:
        raise ValueError("Dataset contains no employee records.")

    return data


def display_dataset_overview(data: pd.DataFrame) -> None:
    """Show sample rows, dimensions, column names and data types."""
    print("=" * 60)
    print("EMPLOYEE ATTRITION DATASET OVERVIEW")
    print("=" * 60)
    print("\nFirst 5 records:")
    print(data.head())

    print("\nDataset dimensions:")
    print(f"Total rows: {data.shape[0]}")
    print(f"Total columns: {data.shape[1]}")

    print("\nColumn names:")
    for number, column in enumerate(data.columns, start=1):
        print(f"{number}. {column}")

    print("\nDataset information:")
    data.info()


# Run the preview only when this script is started directly.
if __name__ == "__main__":
    try:
        employee_data = load_data()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Error: {error}") from error

    print("Dataset loaded successfully!\n")
    display_dataset_overview(employee_data)
