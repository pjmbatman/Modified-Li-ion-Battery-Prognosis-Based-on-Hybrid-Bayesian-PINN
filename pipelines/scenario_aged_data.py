"""
Scenario 3: Aged Battery Data Training and Evaluation
Training on aged battery data (batteries 1-8)
"""
import os
import sys

# Add TF directory to path
TF_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'TF')
sys.path.insert(0, TF_DIR)


def train_aged_data():
    """Train MLP model on aged battery data (batteries 1-8)"""
    print("=" * 80)
    print("TRAINING: Aged Battery Data Model (Batteries 1-8)")
    print("=" * 80)

    os.chdir(TF_DIR)

    import train_mlp_aged_data
    print("✓ Model trained on aged data")
    print("✓ Saved to ./training/cp_mlp_aged_batt_1to8.ckpt")


def evaluate_aged_data():
    """Evaluate aged battery data model"""
    print("=" * 80)
    print("EVALUATION: Aged Battery Data Model")
    print("=" * 80)

    os.chdir(TF_DIR)

    import eval_aged_data
    print("✓ Evaluation complete")


def run_aged_data_scenario(skip_training=False):
    """
    Run aged data training and evaluation

    Args:
        skip_training: If True, only run evaluation
    """
    print("\n" + "=" * 80)
    print("SCENARIO 3: AGED BATTERY DATA")
    print("=" * 80 + "\n")

    try:
        if not skip_training:
            train_aged_data()
            print()

        evaluate_aged_data()

        print("\n" + "=" * 80)
        print("✓ AGED DATA SCENARIO COMPLETE")
        print("=" * 80 + "\n")

    except Exception as e:
        print(f"\n✗ ERROR in aged data scenario: {e}")
        raise


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run aged battery data training/evaluation")
    parser.add_argument("--eval-only", action="store_true",
                       help="Skip training and only evaluate")

    args = parser.parse_args()

    run_aged_data_scenario(skip_training=args.eval_only)
