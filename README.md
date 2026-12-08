# Keras Neural Network Experiments: Noise Floors, Baselines and a CNN Comparison

This project contains two small neural-network studies built with the **Keras API**. Each network is judged against a simple baseline and, where one is known, against the best achievable error.

- **Original:** the architectures come from MSc Deep Learning coursework (University of Strathclyde, 2026).
- **Added after assessment:** the baselines, repeated seeds, early stopping and the CNN.

## Results (test sets, mean ± SD over 3 seeds)

**1. Nonlinear regression.** The data are y = sin(x₁) + 0.5x₂² + 0.3x₃ + ε, with ε ~ N(0, 0.1²), over 5,000 points split 80/10/10.

| Model | Test RMSE | Test R² |
|---|---|---|
| Predict the training mean | 1.063 ± 0.008 | −0.003 |
| Linear regression | 0.645 ± 0.008 | 0.631 ± 0.006 |
| **MLP 64–32 (ReLU)** | **0.108 ± 0.005** | **0.990 ± 0.001** |
| *Irreducible noise (σ)* | *0.100* | — |

The network comes within about 8% of the noise floor. A linear model cannot capture the sine and quadratic terms.

**2. Fashion-MNIST** (10 clothing classes, 28×28 greyscale). Training uses 50,000 images, with a 10,000-image validation split and the 10,000-image test set.

| Model | Parameters | Test accuracy | Macro F1 |
|---|---|---|---|
| Majority class | — | 10.0% | — |
| Multinomial logistic regression (pixels) | 7.9k | 84.0% | 0.840 |
| MLP 256–128–64 (coursework architecture) | 243k | 87.3% ± 0.4 | 0.872 ± 0.004 |
| **CNN, 2 conv blocks + dropout** (extension) | 422k | **91.8% ± 0.1** | **0.917 ± 0.001** |

![Confusion matrices](results/figures/fmnist_confusion_matrices.png)

- **What the CNN fixes.** The CNN's gain is concentrated in the upper-body garments. Pullover F1 rises from 0.75 to 0.87 and coat from 0.78 to 0.87.
- **What stays hard.** Shirt remains the hardest class for both models (F1 0.65 and 0.74). It is mostly confused with T-shirt/top, pullover and coat, which look alike at 28×28.
- **Fully connected networks.** The MLP beats logistic regression by only about 3 points. Treating images as flat pixel vectors ignores spatial structure, which is what the CNN's convolutions exploit.
- **Comparison with the coursework run.** The submitted coursework reported 88.2% for the MLP from a single 30-epoch run. Here, early stopping on validation loss (best epoch restored) gives 87.3% ± 0.4 over three seeds. These are two different questions, kept apart:
  - **Overfitting.** The coursework run reached 95.5% training accuracy against about 88.8% validation accuracy, so it was overfitting. Early stopping limits that, but here it also stopped training at epochs 8–11, which may be slightly *earlier* than the accuracy-optimal point, because validation loss can rise while validation accuracy is still flat.
  - **Seed variation.** The ±0.4 point spread across seeds shows how much a single run can move. The 0.9-point gap to the coursework result is about 2.4 seed standard deviations, and it mixes the effects of seed, stopping rule and training length, so neither figure is "the" true accuracy. A fair summary is "about 87–88% for this MLP".

![Learning curves](results/figures/fmnist_learning_curves.png)

## Method

- **Keras models.**
  - Regression: Dense(64, ReLU) → Dense(32, ReLU) → Dense(1).
  - Classifier: Dense(256) → Dense(128) → Dense(64) → softmax.
  - CNN: Conv(32) → pool → Conv(64) → pool → dropout(0.3) → Dense(128) → dropout(0.3) → softmax.
- **Training.** Adam (learning rate 10⁻³). Early stopping on validation loss with the best weights restored: patience 15 for regression and 4 for classification.
- **Seeds and data.** `keras.utils.set_random_seed`, with seeds 1–3. The Fashion-MNIST validation split is fixed, using seed 2025.
- **Baselines.** These come from scikit-learn: `LinearRegression` for regression and `LogisticRegression` (lbfgs, 500 iterations, with a convergence warning) for classification.

## Repository structure

```text
keras-neural-network-experiments/
├── README.md
├── requirements.txt
├── scripts/run_experiments.py      all experiments, tables and figures (add --quick for a smoke test)
├── tests/test_data.py              data-generator checks (run by GitHub Actions)
├── results/tables/                 per-seed results, summaries, per-class F1
├── results/figures/                learning curves, confusion matrices
└── original/coursework_notebook.ipynb   the coursework notebook (outputs from the original run)
```

## Reproducing

```bash
pip install -r requirements.txt
pytest -q tests                              # 3 fast checks of the data generator (no TensorFlow needed)
python scripts/run_experiments.py --quick    # smoke test: 2 seeds, few epochs, 5,000 training images
python scripts/run_experiments.py            # full run, about 30 min on a 2-core CPU
```

The reported run used Python 3.13 with TensorFlow 2.22.0, scikit-learn 1.9.1, NumPy 2.5.3, pandas 3.0.5 and matplotlib 3.11.2. A `--quick` run writes to the same `results/` folder, so do not commit its output.

**Execution status (8 Dec 2026).** The full script ran end-to-end with TensorFlow 2.22 on CPU, and every number above comes from that run (`results/tables/`). Exact values can vary slightly across hardware and TensorFlow versions.

## Authorship and AI assistance

- **Original coursework** (`original/`): my own MSc submission, prepared under the module's rules on AI use. Only the file paths and the personal random seed were changed for this repository.
- **Post-assessment extension** (everything outside `original/`): the code, the re-analysis and this README were developed after assessment with **substantial assistance from Claude (Anthropic)**, working under my direction. I chose what to investigate, reviewed the code and outputs, and checked the reported numbers against the saved results, but I did not write all of this code independently.

## Data

Fashion-MNIST is © Zalando SE and released under the MIT licence; it is downloaded through `keras.datasets`. The regression data are synthetic.

**Author:** Dharani Sree Gandra, MSc Statistics and Data Science, University of Strathclyde.
