# K-Nearest Neighbours (k-NN) — University Machine Learning Project

An object-oriented Python framework for experimenting with **K-Nearest Neighbours (k-NN)** classification pipelines, built as a university group project for **AM6020 / AM6007** at University College Cork (UCC).

Rather than keeping experiment code in a single monolithic script, the project separates model logic, pipeline stages, experiment execution, and result visualization into modular components.

---

## Overview & What Was Built

This project explores how k-NN behaves across different configurations, preprocessing steps, and evaluation workflows through a structured experimentation architecture:

* **Modular Experiment Pipeline:** Decouples dataset loading, preprocessing, model training, prediction, evaluation, and saving into interchangeable strategy components.
* **Custom k-NN Implementation:** Encapsulates classifier logic and distance/classification behavior cleanly inside dedicated model modules.
* **Configurable Experiment Runner:** Centralizes parameters and experiment definitions in a clean entry point (`main.py`) so runs can be configured without rewriting core logic.
* **Result Analysis & Visualization:** Separates post-run result handling and chart generation from core experiment execution.

---

## Project Structure

```text
K_Nearest_Neighbours_AM6007/
├── main.py                        # Entry point and experiment configuration
├── requirements.txt               # Python dependencies
├── .gitignore                     # Ignored files and cache directories
├── Experiments/
│   ├── ClassificationModels/      # k-NN classifier implementation
│   └── Strategies/                # Modular pipeline strategies
│       ├── DatasetLoaderStrategies/
│       ├── DataPreprocessorStrategies/
│       ├── TrainingModelsStrategies/
│       ├── PredictionStrategies/
│       ├── EvaluationStrategies/
│       └── SaveStrategies/
└── Analysis/
    └── PlotStrategies/            # Plotting and visualization logic
```



---

## Getting Started

### 1. Create a virtual environment & install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate        # On Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Run the entry point

```bash
python main.py
```

