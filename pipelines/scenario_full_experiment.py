"""
Scenario 6: Full Experimental Pipeline
Complete end-to-end pipeline reproducing paper results
"""
import os
import sys

# Add TF directory to path
TF_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'TF')
sys.path.insert(0, TF_DIR)

from .data_preparation import run_data_preparation
from .scenario_basic import run_basic_scenario
from .scenario_random_walk import run_random_walk_scenario
from .scenario_aged_data import run_aged_data_scenario
from .scenario_kfold import run_kfold_scenario
from .scenario_aging_bayesian import run_aging_bayesian_scenario


def run_full_experiment(skip_data_prep=False, skip_basic=False,
                       skip_rw=False, skip_aged=False,
                       skip_kfold=False, skip_aging=False):
    """
    Run complete experimental pipeline

    Args:
        skip_data_prep: Skip data preparation
        skip_basic: Skip basic MLP scenario
        skip_rw: Skip random walk scenario
        skip_aged: Skip aged data scenario
        skip_kfold: Skip k-fold scenario
        skip_aging: Skip Bayesian aging scenario
    """
    print("\n" + "=" * 80)
    print("FULL EXPERIMENTAL PIPELINE")
    print("Reproducing: Li-ion Battery Prognosis Based on Hybrid Bayesian PINN")
    print("=" * 80 + "\n")

    try:
        # Phase 1: Data Preparation
        if not skip_data_prep:
            print("\n" + "-" * 80)
            print("PHASE 1: DATA PREPARATION")
            print("-" * 80 + "\n")
            run_data_preparation(include_optional=True)

        # Phase 2: Basic MLP Training
        if not skip_basic:
            print("\n" + "-" * 80)
            print("PHASE 2: BASIC MLP MODEL")
            print("-" * 80 + "\n")
            run_basic_scenario(skip_training=False)

        # Phase 3: Random Walk Discharge
        if not skip_rw:
            print("\n" + "-" * 80)
            print("PHASE 3: RANDOM WALK DISCHARGE")
            print("-" * 80 + "\n")
            # Train for batteries 1-8
            for battery_num in range(1, 9):
                print(f"\n--- Battery {battery_num} ---")
                run_random_walk_scenario(battery_num=battery_num, skip_training=False)

        # Phase 4: Aged Data
        if not skip_aged:
            print("\n" + "-" * 80)
            print("PHASE 4: AGED BATTERY DATA")
            print("-" * 80 + "\n")
            run_aged_data_scenario(skip_training=False)

        # Phase 5: K-Fold Cross Validation
        if not skip_kfold:
            print("\n" + "-" * 80)
            print("PHASE 5: K-FOLD CROSS VALIDATION")
            print("-" * 80 + "\n")
            run_kfold_scenario(num_folds=6, skip_training=False)

        # Phase 6: Bayesian Aging Model
        if not skip_aging:
            print("\n" + "-" * 80)
            print("PHASE 6: BAYESIAN AGING MODEL")
            print("-" * 80 + "\n")
            run_aging_bayesian_scenario(num_batteries=8, skip_training=False)

        print("\n" + "=" * 80)
        print("✓ FULL EXPERIMENTAL PIPELINE COMPLETE")
        print("=" * 80 + "\n")

        print("Results saved to TF/training/ directory")
        print("Review plots and metrics for paper reproduction")

    except Exception as e:
        print(f"\n✗ ERROR in full experiment: {e}")
        raise


def run_quick_experiment():
    """
    Run quick experiment with minimal configuration
    Good for testing the pipeline
    """
    print("\n" + "=" * 80)
    print("QUICK EXPERIMENTAL PIPELINE (for testing)")
    print("=" * 80 + "\n")

    try:
        # Only run basic scenario
        run_basic_scenario(skip_training=False)

        print("\n" + "=" * 80)
        print("✓ QUICK EXPERIMENT COMPLETE")
        print("=" * 80 + "\n")

    except Exception as e:
        print(f"\n✗ ERROR in quick experiment: {e}")
        raise


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run full experimental pipeline or quick test"
    )
    parser.add_argument("--quick", action="store_true",
                       help="Run quick test (basic scenario only)")
    parser.add_argument("--skip-data-prep", action="store_true",
                       help="Skip data preparation step")
    parser.add_argument("--skip-basic", action="store_true",
                       help="Skip basic MLP scenario")
    parser.add_argument("--skip-rw", action="store_true",
                       help="Skip random walk scenario")
    parser.add_argument("--skip-aged", action="store_true",
                       help="Skip aged data scenario")
    parser.add_argument("--skip-kfold", action="store_true",
                       help="Skip k-fold scenario")
    parser.add_argument("--skip-aging", action="store_true",
                       help="Skip Bayesian aging scenario")

    args = parser.parse_args()

    if args.quick:
        run_quick_experiment()
    else:
        run_full_experiment(
            skip_data_prep=args.skip_data_prep,
            skip_basic=args.skip_basic,
            skip_rw=args.skip_rw,
            skip_aged=args.skip_aged,
            skip_kfold=args.skip_kfold,
            skip_aging=args.skip_aging
        )
