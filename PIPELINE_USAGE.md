# Battery Prognosis Pipeline Usage Guide

This guide explains how to use the newly created pipeline system for the Li-ion Battery Prognosis project.

## Overview

The pipeline system organizes the original scattered scripts into clear, executable scenarios with CLI arguments. No more manual editing of Python files!

## Quick Start

### 1. List Available Scenarios
```bash
python run_pipeline.py --list
```

### 2. Run Quick Test (Recommended First Step)
```bash
python run_pipeline.py --scenario quick
```

### 3. Run a Specific Scenario
```bash
# Basic MLP training and evaluation
python run_pipeline.py --scenario basic
```

---

## Available Scenarios

### 📊 **Scenario: data** - Data Preparation
Prepares battery dataset from NASA repository.

```bash
# Basic data preparation
python run_pipeline.py --scenario data

# Prepare all data variants (including RW and power-hour)
python run_pipeline.py --scenario data --all-data
```

**Output:** `TF/training/input_data_*.npy`

---

### 🔧 **Scenario: basic** - Basic MLP Training
Train and evaluate basic MLP model on reference discharge data.

```bash
# Full training + evaluation
python run_pipeline.py --scenario basic

# Evaluation only (skip training)
python run_pipeline.py --scenario basic --eval-only
```

**Output:** `TF/training/cp_mlp.ckpt`

---

### 🔄 **Scenario: random-walk** - Random Walk Discharge
Train on random walk discharge patterns for specific battery.

```bash
# Train and evaluate battery #3 (default)
python run_pipeline.py --scenario random-walk

# Train specific battery
python run_pipeline.py --scenario random-walk --battery 5

# Evaluate only
python run_pipeline.py --scenario random-walk --battery 3 --eval-only
```

**Output:** `TF/training/cp_mlp_rw_discharge_batt_{N}.ckpt`

---

### ⚡ **Scenario: aged** - Aged Battery Data
Train on aged battery data (batteries 1-8).

```bash
# Full training + evaluation
python run_pipeline.py --scenario aged

# Evaluation only
python run_pipeline.py --scenario aged --eval-only
```

**Output:** `TF/training/cp_mlp_aged_batt_1to8.ckpt`

---

### 📈 **Scenario: kfold** - K-Fold Cross Validation
Train with k-fold cross validation.

```bash
# Default 6 folds
python run_pipeline.py --scenario kfold

# Custom number of folds
python run_pipeline.py --scenario kfold --folds 10

# Evaluation only
python run_pipeline.py --scenario kfold --eval-only
```

**Output:** `TF/training/cp_mlp_kfold_{k}.ckpt`

---

### 🧪 **Scenario: aging** - Bayesian Aging Model
Train Bayesian aging model with ensemble methods.

```bash
# Full training + testing + forecasting
python run_pipeline.py --scenario aging

# Skip forecasting
python run_pipeline.py --scenario aging --no-forecast

# Evaluation only (skip training)
python run_pipeline.py --scenario aging --eval-only

# Custom number of batteries
python run_pipeline.py --scenario aging --batteries 12
```

**Output:** `TF/training/aging_model_v3_q_max_batt_{i}.ckpt`

---

### 🚀 **Scenario: full** - Full Experimental Pipeline
Run complete end-to-end pipeline (all scenarios).

```bash
# Run everything
python run_pipeline.py --scenario full

# Skip specific phases
python run_pipeline.py --scenario full --skip-kfold --skip-aging

# Skip data preparation (if already prepared)
python run_pipeline.py --scenario full --skip-data-prep
```

**Available skip options:**
- `--skip-data-prep` - Skip data preparation
- `--skip-basic` - Skip basic MLP
- `--skip-rw` - Skip random walk
- `--skip-aged` - Skip aged data
- `--skip-kfold` - Skip k-fold
- `--skip-aging` - Skip Bayesian aging

---

### ⚡ **Scenario: quick** - Quick Test
Quick pipeline test (basic scenario only) - good for testing setup.

```bash
python run_pipeline.py --scenario quick
```

---

## Typical Workflows

### First Time Setup
```bash
# 1. Prepare data
python run_pipeline.py --scenario data --all-data

# 2. Run quick test to verify setup
python run_pipeline.py --scenario quick

# 3. Run full experiment (may take hours/days!)
python run_pipeline.py --scenario full
```

### Reproduce Paper Results
```bash
# Run complete pipeline
python run_pipeline.py --scenario full
```

### Experiment with Single Battery
```bash
# Train on battery #5
python run_pipeline.py --scenario random-walk --battery 5

# Evaluate different battery
python run_pipeline.py --scenario random-walk --battery 7 --eval-only
```

### Quick Experiments (Skip Long Training)
```bash
# Only run evaluations on pre-trained models
python run_pipeline.py --scenario basic --eval-only
python run_pipeline.py --scenario aged --eval-only
python run_pipeline.py --scenario aging --eval-only
```

---

## Project Structure

```
Li-ion-Battery-Prognosis-Based-on-Hybrid-Bayesian-PINN/
│
├── run_pipeline.py              # Main entry point (USE THIS!)
├── PIPELINE_USAGE.md           # This guide
│
├── pipelines/                   # Pipeline modules
│   ├── __init__.py
│   ├── data_preparation.py
│   ├── scenario_basic.py
│   ├── scenario_random_walk.py
│   ├── scenario_aged_data.py
│   ├── scenario_kfold.py
│   ├── scenario_aging_bayesian.py
│   └── scenario_full_experiment.py
│
├── TF/                          # Original scripts (still work independently)
│   ├── train_mlp.py
│   ├── eval.py
│   ├── model.py
│   └── ...
│
├── BatteryModels.py
├── BatteryParameters.py
└── README.md                    # Original project README
```

---

## Common Arguments

### For All Training Scenarios
- `--eval-only` - Skip training and only run evaluation

### For Random Walk Scenario
- `--battery N` - Battery number (1-12), default: 3

### For K-Fold Scenario
- `--folds N` - Number of folds, default: 6

### For Aging Scenario
- `--batteries N` - Number of batteries, default: 8
- `--no-forecast` - Skip forecasting step

### For Full Experiment
- `--skip-data-prep` - Skip data preparation
- `--skip-basic` - Skip basic scenario
- `--skip-rw` - Skip random walk
- `--skip-aged` - Skip aged data
- `--skip-kfold` - Skip k-fold
- `--skip-aging` - Skip aging model

---

## Output Locations

All outputs are saved to:
```
TF/training/
├── cp_mlp.ckpt                           # Basic model
├── cp_mlp_rw_discharge_batt_*.ckpt       # RW discharge models
├── cp_mlp_aged_batt_1to8.ckpt           # Aged data model
├── cp_mlp_kfold_*.ckpt                  # K-fold models
├── aging_model_v3_q_max_batt_*.ckpt     # Aging models
├── input_data_*.npy                      # Preprocessed data
└── history_*.npy                         # Training histories
```

---

## Troubleshooting

### Missing Data Error
```
Error: No such file or directory: '../../data/'
```
**Solution:** Download NASA Battery Dataset and place in correct location
```bash
mkdir -p ../data
# Download and extract NASA dataset to ../data/
```

### Import Errors
```
ModuleNotFoundError: No module named 'X'
```
**Solution:** Install dependencies
```bash
pip install tensorflow tensorflow-probability numpy scipy matplotlib
```

### Checkpoint Not Found (Evaluation)
```
Error: Could not find checkpoint
```
**Solution:** Run training first or remove `--eval-only` flag
```bash
python run_pipeline.py --scenario basic  # Train first
python run_pipeline.py --scenario basic --eval-only  # Then evaluate
```

---

## Advantages Over Original Scripts

### Before (Original)
```bash
cd TF
# Edit train_mlp.py manually to change EPOCHS, BATTERY_NUM, etc.
python train_mlp.py
# Edit eval.py manually to change checkpoint path
python eval.py
```

### After (Pipeline)
```bash
# Everything from project root with CLI args!
python run_pipeline.py --scenario basic
python run_pipeline.py --scenario random-walk --battery 5
python run_pipeline.py --scenario full --skip-kfold
```

---

## Need Help?

```bash
# General help
python run_pipeline.py --help

# List all scenarios
python run_pipeline.py --list
```

---

## Credits

Original research code from:
**A Framework for Li-ion Battery Prognosis Based on Hybrid Bayesian Physics-Informed Neural Networks**
Nature Scientific Reports, 2023

Pipeline organization added for improved usability and reproducibility.
