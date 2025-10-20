# Li-ion Battery Prognosis Based on Hybrid Bayesian PINN

Research code for "A Framework for Li-ion Battery Prognosis Based on Hybrid Bayesian Physics-Informed Neural Networks"

Published in Nature Scientific Reports, 2023
Paper: https://www.nature.com/articles/s41598-023-33018-0

## Overview

This repository implements a hybrid physics-informed machine learning approach for Li-ion battery prognosis. The framework combines:

- Physics-based battery models implemented through RNN cells
- Multi-layer perceptrons for model-form uncertainty
- Variational Bayesian inference for battery-to-battery uncertainty
- Ensemble methods for fleet-wide data integration

## Quick Start

### 1. Installation

```bash
# Clone repository
git clone <repository-url>
cd Li-ion-Battery-Prognosis-Based-on-Hybrid-Bayesian-PINN

# Install dependencies
pip install -r requirements.txt
```

Required packages:
- Python 3.7+
- TensorFlow 2.4+
- TensorFlow Probability 0.12+
- NumPy, SciPy, Matplotlib
- scikit-learn, pandas, seaborn

### 2. Download Dataset

```bash
# Automatic download from NASA repository
python download_dataset.py
```

This downloads the NASA Randomized Battery Usage Dataset (~800MB) to `../data/`

Dataset source: https://phm-datasets.s3.amazonaws.com/NASA/11.+Randomized+Battery+Usage+Data+Set.zip

### 3. Run Experiments

```bash
# List all available scenarios
python run_pipeline.py --list

# Quick test (30 min - 2 hours depending on hardware)
python run_pipeline.py --scenario quick

# Full experimental pipeline (1-2 days)
python run_pipeline.py --scenario full
```

## Available Scenarios

### Data Preparation
```bash
# Prepare dataset (optional - training scripts can load .mat files directly)
python run_pipeline.py --scenario data
python run_pipeline.py --scenario data --auto-download  # with auto-download
```

### Training Scenarios

**Basic MLP Model**
```bash
python run_pipeline.py --scenario basic
python run_pipeline.py --scenario basic --eval-only  # evaluation only
```

**Random Walk Discharge**
```bash
python run_pipeline.py --scenario random-walk --battery 3
python run_pipeline.py --scenario random-walk --battery 5 --eval-only
```

**Aged Battery Data**
```bash
python run_pipeline.py --scenario aged
```

**K-Fold Cross Validation**
```bash
python run_pipeline.py --scenario kfold --folds 6
python run_pipeline.py --scenario kfold --folds 10
```

**Bayesian Aging Model**
```bash
python run_pipeline.py --scenario aging
python run_pipeline.py --scenario aging --batteries 12
python run_pipeline.py --scenario aging --eval-only --no-forecast
```

**Full Pipeline**
```bash
# Run all experiments
python run_pipeline.py --scenario full

# Skip specific phases
python run_pipeline.py --scenario full --skip-kfold --skip-aging
python run_pipeline.py --scenario full --skip-data-prep  # if data already prepared
```

## Command Line Arguments

### Common Options
```
--list                  List all available scenarios
--scenario <name>       Run specific scenario
--eval-only            Skip training, evaluate only
--help                 Show help message
```

### Scenario-Specific Options
```
# Data preparation
--all-data             Prepare all data variants
--auto-download        Automatically download dataset if missing

# Random walk
--battery N            Battery number (1-12), default: 3

# K-fold
--folds N              Number of folds, default: 6

# Aging model
--batteries N          Number of batteries, default: 8
--no-forecast          Skip forecasting step

# Full experiment
--skip-data-prep       Skip data preparation
--skip-basic           Skip basic scenario
--skip-rw              Skip random walk
--skip-aged            Skip aged data
--skip-kfold           Skip k-fold
--skip-aging           Skip aging model
```

## Project Structure

```
.
├── download_dataset.py         # Dataset downloader
├── run_pipeline.py             # Main pipeline runner (CLI)
├── requirements.txt            # Python dependencies
│
├── pipelines/                  # Pipeline modules
│   ├── data_preparation.py
│   ├── scenario_basic.py
│   ├── scenario_random_walk.py
│   ├── scenario_aged_data.py
│   ├── scenario_kfold.py
│   ├── scenario_aging_bayesian.py
│   └── scenario_full_experiment.py
│
├── TF/                         # TensorFlow training scripts
│   ├── train_mlp.py
│   ├── eval.py
│   ├── model.py
│   ├── battery_data.py
│   ├── BatteryRNNCell.py
│   ├── BatteryRNNCell_mlp.py
│   ├── aging_model_*.py
│   └── ... (other scripts)
│
├── BatteryModels.py            # Physics-based battery models
├── BatteryParameters.py        # Battery parameters
└── imports_all.py
```

## Output Locations

All outputs saved to `TF/training/`:

```
TF/training/
├── cp_mlp.ckpt                          # Basic model checkpoints
├── cp_mlp_rw_discharge_batt_*.ckpt      # Random walk models
├── cp_mlp_aged_batt_1to8.ckpt          # Aged data model
├── cp_mlp_kfold_*.ckpt                 # K-fold models
├── aging_model_v3_q_max_batt_*.ckpt    # Aging models
├── input_data_*.npy                     # Preprocessed data
└── history_*.npy                        # Training histories
```

## Usage Examples

### Reproduce Paper Results
```bash
python download_dataset.py
python run_pipeline.py --scenario full
```

### Train on Specific Battery
```bash
python download_dataset.py
python run_pipeline.py --scenario random-walk --battery 5
```

### Quick Evaluation of Pre-trained Models
```bash
python run_pipeline.py --scenario basic --eval-only
python run_pipeline.py --scenario aging --eval-only
```

### Custom K-Fold Experiment
```bash
python run_pipeline.py --scenario kfold --folds 10
```

## Original Scripts (Still Functional)

All original scripts in `TF/` directory remain functional:

```bash
cd TF
python train_mlp.py          # Train basic MLP
python eval.py               # Evaluate model
python aging_model_train.py  # Train aging model
```

Note: Original scripts require manual configuration by editing the files.

## Performance Notes

Estimated runtimes (vary by hardware):

| Task | CPU | GPU |
|------|-----|-----|
| Download | 5-10 min | 5-10 min |
| Data prep | 5-10 min | 5-10 min |
| Quick test | 1-2 hours | 20-30 min |
| Basic scenario | 4-6 hours | 1-2 hours |
| Full pipeline | 3-5 days | 1-2 days |

GPU (CUDA-enabled) strongly recommended for reasonable training times.

## Troubleshooting

### Dataset Issues
```bash
# Check if dataset exists
python download_dataset.py --check-only

# Re-download if corrupted
python download_dataset.py --force
```

### Import Errors
```bash
# Install all dependencies
pip install -r requirements.txt

# Check TensorFlow installation
python -c "import tensorflow as tf; print(tf.__version__)"

# Check GPU availability
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

### Memory Issues

For GPU memory errors, set environment variable:
```bash
export TF_FORCE_GPU_ALLOW_GROWTH=true
python run_pipeline.py --scenario <scenario>
```

Or add to Python script:
```python
import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
```

## Research Paper

**Title:** A Framework for Li-ion Battery Prognosis Based on Hybrid Bayesian Physics-Informed Neural Networks

**Authors:** Nascimento, Viana, Corbetta, Kulkarni

**Published:** Nature Scientific Reports, 2023

**Abstract:** Li-ion batteries are the main power source used in electric propulsion applications. Analytics-based monitoring and forecasting for metrics such as state of charge and state of health are critical to ensure high reliability levels. However, the complex electrochemistry that governs battery operation leads to computationally expensive physics-based models unsuitable for prognosis applications. We propose a hybrid physics-informed machine learning approach that simulates dynamical responses by directly implementing numerical integration of principle-based governing equations through recurrent neural networks. While reduced-order models describe part of the voltage discharge under constant or variable loading conditions, model-form uncertainty is captured through multi-layer perceptrons and battery-to-battery aleatory uncertainty is modeled through variational multi-layer perceptrons.

**Link:** https://www.nature.com/articles/s41598-023-33018-0

## Credits

**Original Research:**
- Dr. Renato Nascimento
- Prof. Felipe Viana, Probabilistic Mechanics Laboratory, University of Central Florida (UCF)
- Matteo Corbetta, NASA Ames Research Center
- Chetan Kulkarni, NASA Ames Research Center

**Affiliations:**
- University of Central Florida (UCF)
- KBR Inc., NASA Ames Research Center, California

**Funding:**
This work was supported by the System-Wide Safety (SWS) project under the Airspace Operations and Safety Program within the NASA Aeronautics Research Mission Directorate (ARMD).

**Pipeline System:**
Pipeline organization added for improved usability and reproducibility.

## Related Links

- Probabilistic Mechanics Laboratory: https://github.com/PML-UCF
- NASA Prognostics Data Repository: https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository
- Paper (Nature): https://www.nature.com/articles/s41598-023-33018-0

## License

See original repository for license information.

## Citation

If you use this code, please cite:

```bibtex
@article{nascimento2023framework,
  title={A Framework for Li-ion Battery Prognosis Based on Hybrid Bayesian Physics-Informed Neural Networks},
  author={Nascimento, Renato G. and Viana, Felipe A. C. and Corbetta, Matteo and Kulkarni, Chetan S.},
  journal={Scientific Reports},
  volume={13},
  year={2023},
  publisher={Nature Publishing Group}
}
```

## Contact

For questions about the research, refer to the original paper.
For issues with the pipeline system, open an issue in the repository.
