"""Data loading and automatic UCI dataset download utilities."""

from __future__ import annotations

import gzip
import shutil
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
DEFAULT_DATASET_PATH = DATASET_DIR / "Metro_Interstate_Traffic_Volume.csv"

UCI_DATASET_PAGE_URL = (
    "https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume"
)
UCI_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/492/"
    "metro+interstate+traffic+volume.zip"
)
UCI_CSV_GZ_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00492/"
    "Metro_Interstate_Traffic_Volume.csv.gz"
)

EXPECTED_COLUMNS = [
    "holiday",
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "weather_main",
    "weather_description",
    "date_time",
    "traffic_volume",
]


def get_manual_download_instructions(target_path: Path = DEFAULT_DATASET_PATH) -> str:
    """Return clear instructions for manually placing the UCI dataset CSV."""
    return (
        "Automatic dataset download failed.\n"
        "Please download the 'Metro Interstate Traffic Volume' dataset manually:\n"
        f"1. Visit: {UCI_DATASET_PAGE_URL}\n"
        "2. Download the archive and extract 'Metro_Interstate_Traffic_Volume.csv'.\n"
        f"3. Place the CSV file at: {target_path}"
    )


def _extract_gz_to_csv(gz_path: Path, csv_path: Path) -> None:
    """Decompress a .csv.gz archive into a .csv file."""
    with gzip.open(gz_path, "rb") as f_in, open(csv_path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)


def download_dataset(target_path: Path = DEFAULT_DATASET_PATH, timeout: int = 30) -> Path:
    """Download and extract the UCI Metro Interstate Traffic Volume CSV.

    Tries the official UCI zip endpoint first, then falls back to the .csv.gz mirror.
    Raises RuntimeError with manual instructions if downloading fails.
    """
    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    temp_zip = target_path.parent / "_uci_download.zip"
    temp_gz = target_path.parent / "Metro_Interstate_Traffic_Volume.csv.gz"

    try:
        urllib.request.urlretrieve(UCI_ZIP_URL, temp_zip)
        with zipfile.ZipFile(temp_zip, "r") as zf:
            zf.extractall(target_path.parent)
        if temp_gz.exists() and not target_path.exists():
            _extract_gz_to_csv(temp_gz, target_path)
    except (urllib.error.URLError, zipfile.BadZipFile, OSError) as zip_err:
        try:
            urllib.request.urlretrieve(UCI_CSV_GZ_URL, temp_gz)
            _extract_gz_to_csv(temp_gz, target_path)
        except (urllib.error.URLError, OSError) as gz_err:
            raise RuntimeError(
                f"{get_manual_download_instructions(target_path)}\n"
                f"Details: zip error={zip_err}; gz error={gz_err}"
            ) from gz_err
    finally:
        if temp_zip.exists():
            temp_zip.unlink(missing_ok=True)
        if temp_gz.exists():
            temp_gz.unlink(missing_ok=True)

    if not target_path.exists():
        raise RuntimeError(get_manual_download_instructions(target_path))

    return target_path


def validate_dataset_columns(df: pd.DataFrame) -> None:
    """Validate that the loaded DataFrame contains all expected UCI columns."""
    if df.empty:
        raise ValueError("Loaded dataset is empty.")
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Dataset is missing expected columns: {missing_cols}. "
            f"Found columns: {df.columns.tolist()}"
        )


def load_raw_dataset(
    dataset_path: Path | str = DEFAULT_DATASET_PATH,
    auto_download: bool = True,
) -> pd.DataFrame:
    """Load the raw Metro Interstate Traffic Volume CSV into a DataFrame."""
    path = Path(dataset_path)
    if not path.exists():
        if auto_download:
            download_dataset(path)
        else:
            raise FileNotFoundError(
                f"Dataset not found at {path}.\n{get_manual_download_instructions(path)}"
            )

    df = pd.read_csv(path)
    validate_dataset_columns(df)
    return df
