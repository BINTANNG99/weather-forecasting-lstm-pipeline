# Robust Weather Forecasting Pipeline

**Time-Series Feature Engineering and LSTM Forward Pass Simulation**

A reproducible Python notebook demonstrating weather time-series preprocessing, manually configured robust scaling, feature engineering, and a NumPy-based Long Short-Term Memory (LSTM) forward pass.

## Project Status

> **FINISHED: Core Logic Complete**

The preprocessing, feature engineering, scaling, sequence preparation, and LSTM forward-pass functions are implemented and runnable from a clean Python process. The project remains a complete pre-publication draft and has not yet undergone final notebook cleanup or formal publication review.

## Important Scope

This project is a numerical LSTM simulation, not a trained operational weather-forecasting system.

- The LSTM weights are initialized using a deterministic random seed.
- No model training, backpropagation, validation, or test-set evaluation is performed.
- The generated rainfall value verifies the numerical forward-pass pipeline; it should not be interpreted as a validated real-world forecast.
- Robust-scaling centers and scales are manually specified rather than estimated dynamically from a training dataset.

## Project Overview

The notebook processes a small embedded daily weather dataset covering 1–24 January 2012. It constructs a 14-timestep input sequence with 17 features and passes it through a manually implemented LSTM layer containing 128 hidden units.

The workflow is designed to make each LSTM calculation inspectable by exporting gate pre-activations, gate activations, cell states, hidden states, randomly initialized weights, and a prediction summary.

## Core Features

### Time-Series Preprocessing

- Parses daily dates and uses them as the DataFrame index.
- Maps compass directions to numeric categories.
- Removes incomplete rows created by lag and rolling-window operations.
- Selects a fixed sequence from 7–20 January 2012.
- Uses rainfall on 21 January 2012 as the next-step target.

### Feature Engineering

The notebook creates:

- one-day rainfall lag;
- two-day rainfall lag;
- seven-day rainfall rolling mean;
- daily temperature range;
- rainy-season indicator; and
- sine and cosine encodings for wind direction.

The final input matrix has:

```text
Timesteps: 14
Features: 17
Shape: (14, 17)
```

### Robust Scaling

Each feature is transformed using a predefined center and scale:

```text
x_scaled = (x - center) / scale
```

If a feature scale equals zero, the implementation falls back to centering without division.

### Manual LSTM Forward Pass

The LSTM simulation is implemented directly with NumPy and includes:

- forget gate;
- input gate;
- candidate cell state;
- output gate;
- cell-state update;
- hidden-state update; and
- final dense projection.

The network configuration is:

```text
Input dimension: 17
Hidden units:    128
Timesteps:       14
Random seed:     42
```

## Repository Structure

```text
robust-weather-forecasting-pipeline/
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
└── weather_forecasting.ipynb
```

The `test/` directory is not stored in the repository because the notebook creates it automatically during execution.

## Generated Outputs

Running the notebook creates:

```text
test/
├── X0_matrix_20120107_20120120.csv
└── lstm_forward_pass/
    ├── act_c.csv
    ├── act_f.csv
    ├── act_i.csv
    ├── act_o.csv
    ├── c_states.csv
    ├── h_states.csv
    ├── pre_c.csv
    ├── pre_f.csv
    ├── pre_i.csv
    ├── pre_o.csv
    ├── summary.csv
    └── weights.npz
```

These artifacts are intended for numerical inspection and forward-pass verification.

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd robust-weather-forecasting-pipeline
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Usage

Start Jupyter Notebook:

```bash
jupyter notebook weather_forecasting.ipynb
```

Use **Restart Kernel and Run All Cells** so that the feature matrix is generated before the forward-pass cell reads it.

## Verified Execution

Both notebook cells were executed sequentially from an empty working directory without runtime errors. The validation produced:

```text
Input matrix shape: (14, 17)
Scaled target:      0.861635
Sample weight:      2.723270
Scaled output:     -0.0438234739
Output in RR unit:  5.6032067648
```

All expected CSV and NPZ artifacts were generated successfully.

## Limitations

- The dataset contains only 24 embedded daily observations.
- The notebook does not train an LSTM model.
- Random weights are used only for deterministic numerical simulation.
- There is no train/validation/test split.
- Forecast accuracy is not measured with MAE, RMSE, MAPE, or another evaluation metric.
- Scaling parameters are hard-coded.
- Generated files are local verification artifacts and are excluded from Git.

## Recommended Next Steps

- Separate raw data loading from preprocessing.
- Estimate scaling parameters from training data only.
- Build sliding-window samples from a larger dataset.
- Add model training and backpropagation.
- Introduce chronological train, validation, and test splits.
- Compare predictions against baseline models.
- Evaluate forecasting performance with appropriate metrics.
- Add Markdown explanations and equations throughout the notebook.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
