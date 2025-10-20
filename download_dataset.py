#!/usr/bin/env python
"""
NASA Battery Dataset Downloader
Downloads and extracts the Randomized Battery Usage Dataset
"""
import os
import sys
import urllib.request
import zipfile
from pathlib import Path


# Dataset information
DATASET_URL = "https://phm-datasets.s3.amazonaws.com/NASA/11.+Randomized+Battery+Usage+Data+Set.zip"
DATASET_FILENAME = "NASA_Battery_Dataset.zip"

# Project structure
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT.parent / "data"  # ../data relative to project root
TF_DIR = PROJECT_ROOT / "TF"


def download_file(url, dest_path, show_progress=True):
    """
    Download file from URL with progress bar

    Args:
        url: URL to download from
        dest_path: Destination file path
        show_progress: Show download progress
    """
    def reporthook(count, block_size, total_size):
        if not show_progress or total_size <= 0:
            return

        downloaded = count * block_size
        percent = min(int(downloaded * 100 / total_size), 100)
        mb_downloaded = downloaded / (1024 * 1024)
        mb_total = total_size / (1024 * 1024)

        bar_length = 50
        filled_length = int(bar_length * percent / 100)
        bar = '█' * filled_length + '-' * (bar_length - filled_length)

        sys.stdout.write(f'\r  [{bar}] {percent}% ({mb_downloaded:.1f}/{mb_total:.1f} MB)')
        sys.stdout.flush()

    print(f"Downloading from: {url}")
    print(f"Saving to: {dest_path}")

    try:
        urllib.request.urlretrieve(url, dest_path, reporthook if show_progress else None)
        if show_progress:
            print()  # New line after progress bar
        print("✓ Download complete")
        return True
    except Exception as e:
        print(f"\n✗ Download failed: {e}")
        return False


def extract_zip(zip_path, extract_to):
    """
    Extract ZIP file

    Args:
        zip_path: Path to ZIP file
        extract_to: Directory to extract to
    """
    print(f"\nExtracting to: {extract_to}")

    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            # Get total size for progress
            total_size = sum(info.file_size for info in zip_ref.filelist)
            extracted_size = 0

            for i, member in enumerate(zip_ref.filelist):
                zip_ref.extract(member, extract_to)
                extracted_size += member.file_size

                percent = int(extracted_size * 100 / total_size)
                bar_length = 50
                filled_length = int(bar_length * percent / 100)
                bar = '█' * filled_length + '-' * (bar_length - filled_length)

                sys.stdout.write(f'\r  [{bar}] {percent}% ({i+1}/{len(zip_ref.filelist)} files)')
                sys.stdout.flush()

        print()  # New line
        print("✓ Extraction complete")
        return True
    except Exception as e:
        print(f"\n✗ Extraction failed: {e}")
        return False


def verify_dataset_structure(data_dir):
    """
    Verify that the dataset has the expected structure

    Args:
        data_dir: Data directory path
    """
    print("\nVerifying dataset structure...")

    # Expected directories (from battery_data.py)
    expected_patterns = [
        "Battery_Uniform_Distribution_Variable_Charge_Room_Temp_DataSet_2Post",
        "Battery_Uniform_Distribution_Discharge_Room_Temp_DataSet_2Post",
        "Battery_Uniform_Distribution_Charge_Discharge_DataSet_2Post"
    ]

    found_dirs = []
    for pattern in expected_patterns:
        matching_dirs = list(data_dir.glob(f"**/{pattern}"))
        if matching_dirs:
            found_dirs.append(pattern)
            print(f"  ✓ Found: {pattern}")
        else:
            print(f"  ✗ Missing: {pattern}")

    # Check for .mat files
    mat_files = list(data_dir.glob("**/*.mat"))
    print(f"\n  Found {len(mat_files)} .mat files")

    if len(found_dirs) == len(expected_patterns) and len(mat_files) > 0:
        print("\n✓ Dataset structure looks good!")
        return True
    else:
        print("\n⚠ Dataset structure may be incomplete")
        return False


def download_nasa_battery_dataset(force=False):
    """
    Download and extract NASA Battery Dataset

    Args:
        force: Force re-download even if dataset exists
    """
    print("=" * 80)
    print("NASA BATTERY DATASET DOWNLOADER")
    print("=" * 80 + "\n")

    # Create data directory
    print(f"Data directory: {DATA_DIR}")
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    zip_path = DATA_DIR / DATASET_FILENAME

    # Check if dataset already exists
    if zip_path.exists() and not force:
        print(f"✓ Dataset ZIP already exists: {zip_path}")
        user_input = input("  Re-download? (y/N): ").strip().lower()
        if user_input != 'y':
            print("  Skipping download")
        else:
            force = True

    # Download dataset
    if not zip_path.exists() or force:
        print("\n" + "-" * 80)
        print("STEP 1: DOWNLOADING DATASET")
        print("-" * 80 + "\n")

        if not download_file(DATASET_URL, zip_path):
            print("\n✗ Failed to download dataset")
            return False

    # Extract dataset
    print("\n" + "-" * 80)
    print("STEP 2: EXTRACTING DATASET")
    print("-" * 80 + "\n")

    if not extract_zip(zip_path, DATA_DIR):
        print("\n✗ Failed to extract dataset")
        return False

    # Verify structure
    print("\n" + "-" * 80)
    print("STEP 3: VERIFYING DATASET")
    print("-" * 80 + "\n")

    verify_dataset_structure(DATA_DIR)

    # Cleanup option
    print("\n" + "-" * 80)
    zip_size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"ZIP file size: {zip_size_mb:.1f} MB")
    user_input = input("Delete ZIP file to save space? (y/N): ").strip().lower()
    if user_input == 'y':
        zip_path.unlink()
        print(f"✓ Deleted: {zip_path}")
    else:
        print(f"  Kept ZIP file: {zip_path}")

    print("\n" + "=" * 80)
    print("✓ DATASET DOWNLOAD COMPLETE")
    print("=" * 80 + "\n")

    print(f"Dataset location: {DATA_DIR}")
    print("\nNext steps:")
    print("  1. Prepare data:  python run_pipeline.py --scenario data")
    print("  2. Quick test:    python run_pipeline.py --scenario quick")
    print("  3. Full pipeline: python run_pipeline.py --scenario full")

    return True


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Download NASA Battery Dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Download dataset
  python download_dataset.py

  # Force re-download
  python download_dataset.py --force

  # Check if dataset exists
  python download_dataset.py --check-only
        """
    )

    parser.add_argument("--force", "-f", action="store_true",
                       help="Force re-download even if dataset exists")
    parser.add_argument("--check-only", action="store_true",
                       help="Only check if dataset exists, don't download")

    args = parser.parse_args()

    if args.check_only:
        print("Checking dataset availability...")
        if DATA_DIR.exists():
            print(f"✓ Data directory exists: {DATA_DIR}")
            verify_dataset_structure(DATA_DIR)
        else:
            print(f"✗ Data directory not found: {DATA_DIR}")
            print("  Run: python download_dataset.py")
        sys.exit(0)

    success = download_nasa_battery_dataset(force=args.force)
    sys.exit(0 if success else 1)
