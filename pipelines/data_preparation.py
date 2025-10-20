"""
Data Preparation Pipeline
Prepares battery data from NASA dataset
"""
import os
import sys

# Add TF directory to path
TF_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'TF')
sys.path.insert(0, TF_DIR)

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


def run_data_preparation(include_optional=False):
    """
    Run full data preparation pipeline

    Args:
        include_optional: If True, also prepare random walk and power-hour data
    """
    print("\n" + "=" * 80)
    print("DATA PREPARATION PIPELINE")
    print("=" * 80 + "\n")

    try:
        prepare_reference_discharge_data()

        if include_optional:
            prepare_random_walk_data()
            prepare_power_hour_data()

        print("\n" + "=" * 80)
        print("✓ DATA PREPARATION COMPLETE")
        print("=" * 80 + "\n")

    except Exception as e:
        print(f"\n✗ ERROR in data preparation: {e}")
        raise


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare battery dataset")
    parser.add_argument("--all", action="store_true",
                       help="Prepare all data variants (RW, power-hour)")

    args = parser.parse_args()

    run_data_preparation(include_optional=args.all)
