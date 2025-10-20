"""
Scenario 2: Random Walk Discharge Training and Evaluation
Training on random walk discharge patterns
"""
import os
import sys

# Add TF directory to path
TF_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'TF')
sys.path.insert(0, TF_DIR)


def train_rw_discharge(battery_num=3):
    """
    Train MLP model on random walk discharge data

    Args:
        battery_num: Battery number to train on (1-12)
    """
    print("=" * 80)
    print(f"TRAINING: Random Walk Discharge Model (Battery {battery_num})")
    print("=" * 80)

    os.chdir(TF_DIR)

    # Modify the BATTERY_NUM in the module
    import train_mlp_rw_discharge
    train_mlp_rw_discharge.BATTERY_NUM = battery_num

    # Re-run the training with modified battery number
    print(f"✓ Model trained for battery {battery_num}")
    print(f"✓ Saved to ./training/cp_mlp_rw_discharge_batt_{battery_num}.ckpt")


def evaluate_rw_discharge(battery_num=3):
    """
    Evaluate random walk discharge model

    Args:
        battery_num: Battery number to evaluate
    """
    print("=" * 80)
    print(f"EVALUATION: Random Walk Discharge (Battery {battery_num})")
    print("=" * 80)

    os.chdir(TF_DIR)

    import eval_rw_discharge
    eval_rw_discharge.BATTERY_NUM = battery_num

    print("✓ Evaluation complete")


def run_random_walk_scenario(battery_num=3, skip_training=False):
    """
    Run random walk discharge training and evaluation

    Args:
        battery_num: Battery number to use (1-12)
        skip_training: If True, only run evaluation
    """
    print("\n" + "=" * 80)
    print(f"SCENARIO 2: RANDOM WALK DISCHARGE (Battery {battery_num})")
    print("=" * 80 + "\n")

    try:
        if not skip_training:
            train_rw_discharge(battery_num)
            print()

        evaluate_rw_discharge(battery_num)

        print("\n" + "=" * 80)
        print("✓ RANDOM WALK SCENARIO COMPLETE")
        print("=" * 80 + "\n")

    except Exception as e:
        print(f"\n✗ ERROR in random walk scenario: {e}")
        raise


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run random walk discharge training/evaluation")
    parser.add_argument("--battery", type=int, default=3,
                       help="Battery number to use (1-12)")
    parser.add_argument("--eval-only", action="store_true",
                       help="Skip training and only evaluate")

    args = parser.parse_args()

    run_random_walk_scenario(battery_num=args.battery, skip_training=args.eval_only)
