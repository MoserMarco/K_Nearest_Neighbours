# K-Nearest Neighbours — AM6020 (Professor Review Branch)

This branch (`professor-review`) provides a guided walkthrough of the codebase, precomputed experiment results, and generated plots used in the report so that experiments do not need to be re-run from scratch just to inspect the outputs.

---

## 1. Environment Setup & Running the Program

The project is written in Python and manages dependencies via a virtual environment and `pip` with `requirements.txt`.

### Create and activate a virtual environment

From the project root directory:

```bash
python3 -m venv .venv
```

Activate the environment:

* **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  ```
* **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```

### Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Run the program

```bash
python main.py
```

> **Note for review:** Precomputed results and figures are already included in this branch so you can inspect them immediately. Check `main.py` before running if you want to toggle full experiment execution versus plot/summary generation.

---

## 2. Precomputed Results & Report Figures

To avoid long runtimes during grading, experiment outputs and plots referenced in the report are already available in the repository:

* **Results folder (CSV):** `Results/RawResults/` conatins raw results obtained by the experiments
* **Plots (PNG):** `Results/Graphs/`  contains the generated charts/figures corresponding to the analysis and report).

If you regenerate plots via `main.py`, output files are written to the corresponding results/graphs directory.

---

## 3. Main Folders & Contents

* **`Analysis/`**: Contains plotting and data management class, used for turning experimental outputs into visual charts.
* **`Experiments/`**: Houses the core experimentation framework:
  * `ClassificationModels/`:  k-NN and others classification model implementations.
  * `Strategies/` — modular strategy components across the pipeline, including:
    * `DatasetLoaderStrategies/`
    * `DataPreprocessorStrategies/`
    * `TrainingModelsStrategies/`
    * `PredictionStrategies/`
    * `EvaluationStrategies/`
    * `SaveStrategies/`
* **`Results/`**: Stores precomputed experiment results and generated figures used in the report.
* **Root files**: `main.py` (run all the experiments and plot the graph), `requirements.txt` (Python package dependencies), and `.gitignore`.

---

## 4. Key Files to Inspect for Evaluation

For a quick and thorough evaluation of the project, here are the most relevant files and folders to inspect:

1. **`main.py`** — Contains the experiment settings and parameters. The full experiment execution blocks are commented out and **not recommended to run as-is**, as they can take many hours; if you do want to run them, reduce the number of experiments (for example, to `10`).
2. **`Experiments/ClassificationModels/ClassificationModels.py`** Contains the class implementing the k-NN classifier.
3. `Results/Graphs/` Stores the generated plots, including additional charts beyond those selected for the final report.

### Optional Deeper Dive (Not Required)

If you want to go a bit deeper into the internal architecture, you can also look at:

* `Experiments/BaseExperiment.py` Defines the base `Experiment` class and its `run` method, showing every step of a single experiment (the core of the `Experiments` module).
* **`Analysis/`**:
  * `ExperimentDataManager.py` Loads experimental results stored in CSV files.
  * `PlotStrategies/` Shows how plots are constructed and rendered from the loaded data.
