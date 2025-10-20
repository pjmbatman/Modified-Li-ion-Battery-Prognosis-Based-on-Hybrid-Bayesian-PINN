#!/usr/bin/env python
"""
Battery Prognosis Pipeline Runner
Main entry point for all experimental scenarios

Usage:
    python run_pipeline.py --scenario basic
    python run_pipeline.py --scenario full --quick
    python run_pipeline.py --list
"""
import sys
import argparse
from pathlib import Path

# Add pipelines to path
PIPELINES_DIR = Path(__file__).parent / "pipelines"
sys.path.insert(0, str(PIPELINES_DIR.parent))

from pipelines import data_preparation
from pipelines import scenario_basic
from pipelines import scenario_random_walk
from pipelines import scenario_aged_data
from pipelines import scenario_kfold
from pipelines import scenario_aging_bayesian
from pipelines import scenario_full_experiment


SCENARIOS = {
    "data": {
        "name": "Data Preparation",
        "description": "Prepare battery dataset from NASA repository",
        "function": data_preparation.run_data_preparation
    },
    "basic": {
        "name": "Basic MLP Training",
        "description": "Train and evaluate basic MLP model on reference discharge",
        "function": scenario_basic.run_basic_scenario
    },
    "random-walk": {
        "name": "Random Walk Discharge",
        "description": "Train and evaluate on random walk discharge patterns",
        "function": scenario_random_walk.run_random_walk_scenario
    },
    "aged": {
        "name": "Aged Battery Data",
        "description": "Train and evaluate on aged battery data (batteries 1-8)",
        "function": scenario_aged_data.run_aged_data_scenario
    },
    "kfold": {
        "name": "K-Fold Cross Validation",
        "description": "Train and evaluate with k-fold cross validation",
        "function": scenario_kfold.run_kfold_scenario
    },
    "aging": {
        "name": "Bayesian Aging Model",
        "description": "Train and test Bayesian aging model with ensemble",
        "function": scenario_aging_bayesian.run_aging_bayesian_scenario
    },
    "full": {
        "name": "Full Experimental Pipeline",
        "description": "Run complete end-to-end pipeline (all scenarios)",
        "function": scenario_full_experiment.run_full_experiment
    },
    "quick": {
        "name": "Quick Test",
        "description": "Quick pipeline test (basic scenario only)",
        "function": scenario_full_experiment.run_quick_experiment
    }
}


def list_scenarios():
    """List all available scenarios"""
    print("\n" + "=" * 80)
    print("AVAILABLE SCENARIOS")
    print("=" * 80 + "\n")

    for key, info in SCENARIOS.items():
        print(f"  {key:15} - {info['name']}")
        print(f"                  {info['description']}")
        print()

    print("=" * 80)
    print("\nUsage examples:")
    print("  python run_pipeline.py --scenario basic")
    print("  python run_pipeline.py --scenario random-walk --battery 3")
    print("  python run_pipeline.py --scenario kfold --folds 6")
    print("  python run_pipeline.py --scenario full --skip-kfold")
    print("  python run_pipeline.py --scenario quick")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Battery Prognosis Pipeline Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # List all scenarios
  python run_pipeline.py --list

  # Run basic training and evaluation
  python run_pipeline.py --scenario basic

  # Evaluate only (skip training)
  python run_pipeline.py --scenario basic --eval-only

  # Random walk with specific battery
  python run_pipeline.py --scenario random-walk --battery 3

  # K-fold with custom folds
  python run_pipeline.py --scenario kfold --folds 10

  # Full pipeline (skip some phases)
  python run_pipeline.py --scenario full --skip-kfold --skip-aging

  # Quick test
  python run_pipeline.py --scenario quick
        """
    )

    parser.add_argument("--list", "-l", action="store_true",
                       help="List all available scenarios")
    parser.add_argument("--scenario", "-s", type=str,
                       choices=list(SCENARIOS.keys()),
                       help="Scenario to run")

    # Common arguments
    parser.add_argument("--eval-only", action="store_true",
                       help="Skip training and only evaluate (for applicable scenarios)")

    # Data preparation arguments
    parser.add_argument("--all-data", action="store_true",
                       help="[data] Prepare all data variants")
    parser.add_argument("--auto-download", action="store_true",
                       help="[data] Automatically download dataset if missing")

    # Random walk arguments
    parser.add_argument("--battery", type=int, default=3,
                       help="[random-walk] Battery number (1-12)")

    # K-fold arguments
    parser.add_argument("--folds", type=int, default=6,
                       help="[kfold] Number of folds")

    # Aging model arguments
    parser.add_argument("--batteries", type=int, default=8,
                       help="[aging] Number of batteries to train")
    parser.add_argument("--no-forecast", action="store_true",
                       help="[aging] Skip forecasting step")

    # Full experiment arguments
    parser.add_argument("--skip-data-prep", action="store_true",
                       help="[full] Skip data preparation")
    parser.add_argument("--skip-basic", action="store_true",
                       help="[full] Skip basic scenario")
    parser.add_argument("--skip-rw", action="store_true",
                       help="[full] Skip random walk scenario")
    parser.add_argument("--skip-aged", action="store_true",
                       help="[full] Skip aged data scenario")
    parser.add_argument("--skip-kfold", action="store_true",
                       help="[full] Skip k-fold scenario")
    parser.add_argument("--skip-aging", action="store_true",
                       help="[full] Skip aging scenario")

    args = parser.parse_args()

    # List scenarios and exit
    if args.list:
        list_scenarios()
        return

    # Check if scenario is provided
    if not args.scenario:
        parser.print_help()
        print("\nError: --scenario is required (or use --list to see options)")
        sys.exit(1)

    # Get scenario info
    scenario = SCENARIOS[args.scenario]

    print("\n" + "=" * 80)
    print(f"RUNNING SCENARIO: {scenario['name']}")
    print(f"Description: {scenario['description']}")
    print("=" * 80 + "\n")

    try:
        # Route to appropriate scenario with arguments
        if args.scenario == "data":
            scenario["function"](
                include_optional=args.all_data,
                auto_download=args.auto_download
            )

        elif args.scenario == "basic":
            scenario["function"](skip_training=args.eval_only)

        elif args.scenario == "random-walk":
            scenario["function"](
                battery_num=args.battery,
                skip_training=args.eval_only
            )

        elif args.scenario == "aged":
            scenario["function"](skip_training=args.eval_only)

        elif args.scenario == "kfold":
            scenario["function"](
                num_folds=args.folds,
                skip_training=args.eval_only
            )

        elif args.scenario == "aging":
            scenario["function"](
                num_batteries=args.batteries,
                skip_training=args.eval_only,
                run_forecast=not args.no_forecast
            )

        elif args.scenario == "full":
            scenario["function"](
                skip_data_prep=args.skip_data_prep,
                skip_basic=args.skip_basic,
                skip_rw=args.skip_rw,
                skip_aged=args.skip_aged,
                skip_kfold=args.skip_kfold,
                skip_aging=args.skip_aging
            )

        elif args.scenario == "quick":
            scenario["function"]()

        print("\n" + "=" * 80)
        print(f"✓ SCENARIO '{scenario['name']}' COMPLETED SUCCESSFULLY")
        print("=" * 80 + "\n")

    except KeyboardInterrupt:
        print("\n\n✗ Pipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n✗ Pipeline failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
