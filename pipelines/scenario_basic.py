"""
Scenario 1: Basic MLP Training and Evaluation
Simple workflow for training and evaluating the basic MLP model
"""
import os
import sys

# Add TF directory to path
TF_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'TF')
sys.path.insert(0, TF_DIR)


def train_basic_mlp():
    """Train basic MLP model on reference discharge data"""
    print("=" * 80)
    print("TRAINING: Basic MLP Model")
    print("=" * 80)

    os.chdir(TF_DIR)

    # Import and run training
    import train_mlp
    print("✓ Model trained and saved to ./training/cp_mlp.ckpt")


def evaluate_basic_mlp():
    """Evaluate trained MLP model"""
    print("=" * 80)
    print("EVALUATION: Basic MLP Model")
    print("=" * 80)

    os.chdir(TF_DIR)

    # Import and run evaluation
    import eval
    print("✓ Evaluation complete")


def run_basic_scenario(skip_training=False):
    """
    Run basic training and evaluation scenario

    Args:
        skip_training: If True, only run evaluation on existing model
    """
    print("\n" + "=" * 80)
    print("SCENARIO 1: BASIC MLP TRAINING & EVALUATION")
    print("=" * 80 + "\n")

    try:
        if not skip_training:
            train_basic_mlp()
            print()

        evaluate_basic_mlp()

        print("\n" + "=" * 80)
        print("✓ BASIC SCENARIO COMPLETE")
        print("=" * 80 + "\n")

    except Exception as e:
        print(f"\n✗ ERROR in basic scenario: {e}")
        raise


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run basic MLP training and evaluation")
    parser.add_argument("--eval-only", action="store_true",
                       help="Skip training and only evaluate existing model")

    args = parser.parse_args()

    run_basic_scenario(skip_training=args.eval_only)
