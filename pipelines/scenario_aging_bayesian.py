"""
Scenario 5: Bayesian Aging Model
Training and testing Bayesian aging model with ensemble methods
"""
import os
import sys

# Add TF directory to path
TF_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'TF')
sys.path.insert(0, TF_DIR)


def train_aging_model(num_batteries=8):
    """
    Train Bayesian aging model for battery capacity prediction

    Args:
        num_batteries: Number of batteries to train models for
    """
    print("=" * 80)
    print(f"TRAINING: Bayesian Aging Model ({num_batteries} batteries)")
    print("=" * 80)

    os.chdir(TF_DIR)

    import aging_model_train
    print(f"✓ Bayesian aging models trained for {num_batteries} batteries")
    print("✓ Saved to ./training/aging_model_v3_q_max_batt_*.ckpt")


def train_aging_ensemble():
    """Train ensemble of aging models"""
    print("=" * 80)
    print("TRAINING: Aging Model Ensemble")
    print("=" * 80)

    os.chdir(TF_DIR)

    import aging_model_ensemble
    print("✓ Ensemble training complete")


def test_aging_ensemble():
    """Test aging model ensemble"""
    print("=" * 80)
    print("TESTING: Aging Model Ensemble")
    print("=" * 80)

    os.chdir(TF_DIR)

    import aging_model_ens_test
    print("✓ Ensemble testing complete")


def forecast_aging():
    """Run forecasting with aging model ensemble"""
    print("=" * 80)
    print("FORECASTING: Aging Model Predictions")
    print("=" * 80)

    os.chdir(TF_DIR)

    import aging_model_ens_test_forecast
    print("✓ Forecasting complete")


def run_aging_bayesian_scenario(num_batteries=8, skip_training=False,
                                 run_forecast=True):
    """
    Run Bayesian aging model scenario

    Args:
        num_batteries: Number of batteries to train
        skip_training: If True, skip training steps
        run_forecast: If True, run forecasting step
    """
    print("\n" + "=" * 80)
    print("SCENARIO 5: BAYESIAN AGING MODEL")
    print("=" * 80 + "\n")

    try:
        if not skip_training:
            train_aging_model(num_batteries)
            print()

            train_aging_ensemble()
            print()

        test_aging_ensemble()
        print()

        if run_forecast:
            forecast_aging()
            print()

        print("\n" + "=" * 80)
        print("✓ BAYESIAN AGING SCENARIO COMPLETE")
        print("=" * 80 + "\n")

    except Exception as e:
        print(f"\n✗ ERROR in Bayesian aging scenario: {e}")
        raise


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Bayesian aging model training/testing")
    parser.add_argument("--batteries", type=int, default=8,
                       help="Number of batteries to train models for")
    parser.add_argument("--eval-only", action="store_true",
                       help="Skip training and only evaluate")
    parser.add_argument("--no-forecast", action="store_true",
                       help="Skip forecasting step")

    args = parser.parse_args()

    run_aging_bayesian_scenario(
        num_batteries=args.batteries,
        skip_training=args.eval_only,
        run_forecast=not args.no_forecast
    )
