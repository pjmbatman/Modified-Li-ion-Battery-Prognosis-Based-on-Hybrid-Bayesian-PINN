"""
Data Preparation Pipeline
Prepares battery data from NASA dataset
"""
import os
import sys
from pathlib import Path

# Add TF directory to path
TF_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'TF')
sys.path.insert(0, TF_DIR)

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT.parent / "data"


def check_dataset_exists():
    """Check if NASA battery dataset exists"""
    if not DATA_DIR.exists():
        return False

    # Check for expected directories
    expected_patterns = [
        "Battery_Uniform_Distribution_Variable_Charge_Room_Temp_DataSet_2Post",
        "Battery_Uniform_Distribution_Discharge_Room_Temp_DataSet_2Post",
        "Battery_Uniform_Distribution_Charge_Discharge_DataSet_2Post"
    ]

    for pattern in expected_patterns:
        if not list(DATA_DIR.glob(f"**/{pattern}")):
            return False

    # Check for .mat files
    mat_files = list(DATA_DIR.glob("**/*.mat"))
    if len(mat_files) == 0:
        return False

    return True


def download_dataset_if_needed(auto_download=False):
    """
    Check and download dataset if needed

    Args:
        auto_download: If True, download without asking
    """
    if check_dataset_exists():
        print(f"✓ Dataset found at: {DATA_DIR}")
        return True

    print(f"\n⚠ Dataset not found at: {DATA_DIR}")

    if not auto_download:
        user_input = input("\nDownload dataset now? (y/N): ").strip().lower()
        if user_input != 'y':
            print("\n✗ Dataset required for data preparation")
            print("  Download manually with: python download_dataset.py")
            return False

    # Import and run download script
    print("\nStarting dataset download...")
    sys.path.insert(0, str(PROJECT_ROOT))

    try:
        import download_dataset
        success = download_dataset.download_nasa_battery_dataset(force=False)
        return success
    except Exception as e:
        print(f"\n✗ Download failed: {e}")
        print("  Try manually: python download_dataset.py")
        return False


def prepare_reference_discharge_data():
    """Prepare reference discharge data"""
    print("=" * 80)
    print("STEP 1: Preparing Reference Discharge Data")
    print("=" * 80)

    os.chdir(TF_DIR)

    import save_input_data_ref_discharge
    print("✓ Reference discharge data saved to ./training/input_data_refer_disc_batt_1to8.npy")


def prepare_random_walk_data():
    """Prepare random walk discharge data"""
    print("=" * 80)
    print("STEP 2: Preparing Random Walk Discharge Data")
    print("=" * 80)

    os.chdir(TF_DIR)

    import save_input_data_rw_discharge
    print("✓ Random walk data saved")


def prepare_power_hour_data():
    """Prepare power-hour discharge data"""
    print("=" * 80)
    print("STEP 3: Preparing Power-Hour Discharge Data")
    print("=" * 80)

    os.chdir(TF_DIR)

    import save_input_data_power_hour_discharge
    print("✓ Power-hour data saved")


def run_data_preparation(include_optional=False, auto_download=False):
    """
    Run full data preparation pipeline

    Args:
        include_optional: If True, also prepare random walk and power-hour data
        auto_download: If True, automatically download dataset if missing
    """
    print("\n" + "=" * 80)
    print("DATA PREPARATION PIPELINE")
    print("=" * 80 + "\n")

    try:
        # Check and download dataset if needed
        if not download_dataset_if_needed(auto_download=auto_download):
            print("\n✗ Cannot proceed without dataset")
            return False

        print()
        prepare_reference_discharge_data()

        if include_optional:
            prepare_random_walk_data()
            prepare_power_hour_data()

        print("\n" + "=" * 80)
        print("✓ DATA PREPARATION COMPLETE")
        print("=" * 80 + "\n")

        return True

    except Exception as e:
        print(f"\n✗ ERROR in data preparation: {e}")
        raise


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare battery dataset")
    parser.add_argument("--all", action="store_true",
                       help="Prepare all data variants (RW, power-hour)")
    parser.add_argument("--auto-download", action="store_true",
                       help="Automatically download dataset if missing")

    args = parser.parse_args()

    run_data_preparation(include_optional=args.all, auto_download=args.auto_download)
