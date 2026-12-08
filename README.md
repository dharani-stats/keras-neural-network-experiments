# Neural Networks in Keras: Nonlinear Regression and Fashion-MNIST

This project uses two small, carefully evaluated neural-network studies to show the fundamentals: architecture choice, training diagnostics, and honest evaluation against a known noise floor. It was MSc coursework for Deep Learning at the University of Strathclyde (2026), written in Python with TensorFlow/Keras.

## Results

| Task | Set-up | Test result |
|---|---|---|
| **Nonlinear regression** | 5,000 synthetic points, y = sin(x₁) + 0.5x₂² + 0.3x₃ + ε, with ε ~ N(0, 0.1). Shallow network built by subclassing `keras.Model`. 80/10/10 split. | RMSE 0.107 against a theoretical noise floor of 0.1; R² 0.990 |
| **Image classification** | Fashion-MNIST (10 clothing classes, 28×28 greyscale). Fully connected network with a 10,000-image validation split. | Accuracy 88.2% |

The error analysis found that the most frequent confusions were:

- shirt → T-shirt/top (118 errors)
- shirt → pullover (111)
- pullover → coat (110)

These visually similar classes are the expected limit of a fully connected network, which ignores spatial structure. A convolutional network would be the natural next step.

## Repository structure

```text
notebooks/regression_and_fashion_mnist.ipynb   full analysis with outputs from the original run
requirements.txt
```

## Reproducing

```bash
pip install -r requirements.txt
jupyter notebook notebooks/regression_and_fashion_mnist.ipynb
```

Fashion-MNIST downloads automatically through `keras.datasets`.

**Verification status.** The notebook has been reviewed but not re-run. Outputs are from the original run, which used a module-issued seed, so results with the default `SEED` will differ slightly.

**Author:** Dharani Sree Gandra, MSc Statistics and Data Science, University of Strathclyde.
