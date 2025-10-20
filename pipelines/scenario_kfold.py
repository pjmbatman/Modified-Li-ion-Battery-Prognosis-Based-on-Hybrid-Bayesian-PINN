"""
Scenario 4: K-Fold Cross Validation
Training and evaluation with k-fold cross validation
"""
import os
import sys

# Add TF directory to path
TF_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'TF')
sys.path.insert(0, TF_DIR)


def train_kfold(num_folds=6):
    """
    Train MLP model with k-fold cross validation

    Args:
        num_folds: Number of folds for cross validation
    """
    print("=" * 80)
    print(f"TRAINING: K-Fold Cross Validation ({num_folds} folds)")
    print("=" * 80)

    os.chdir(TF_DIR)

    import train_k_fold
    print(f"✓ K-fold training complete ({num_folds} folds)")
    print("✓ Models saved to ./training/cp_mlp_kfold_*.ckpt")


def evaluate_kfold():
    """Evaluate k-fold cross validation results"""
    print("=" * 80)
    print("EVALUATION: K-Fold Cross Validation")
    print("=" * 80)

    os.chdir(TF_DIR)

    import eval_k_fold
    print("✓ K-fold evaluation complete")


def run_kfold_scenario(num_folds=6, skip_training=False):
    """
    Run k-fold cross validation scenario

    Args:
        num_folds: Number of folds
        skip_training: If True, only run evaluation
    """
    print("\n" + "=" * 80)
    print(f"SCENARIO 4: K-FOLD CROSS VALIDATION ({num_folds} folds)")
    print("=" * 80 + "\n")

    try:
        if not skip_training:
            train_kfold(num_folds)
            print()

        evaluate_kfold()

        print("\n" + "=" * 80)
        print("✓ K-FOLD SCENARIO COMPLETE")
        print("=" * 80 + "\n")

    except Exception as e:
        print(f"\n✗ ERROR in k-fold scenario: {e}")
        raise


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run k-fold cross validation")
    parser.add_argument("--folds", type=int, default=6,
                       help="Number of folds for cross validation")
    parser.add_argument("--eval-only", action="store_true",
                       help="Skip training and only evaluate")

    args = parser.parse_args()

    run_kfold_scenario(num_folds=args.folds, skip_training=args.eval_only)
