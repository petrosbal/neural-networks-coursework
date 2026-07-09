# Neural Networks Coursework

Semester team assignments for a Neural Networks course at the University of Macedonia:
1. Comparison of DNN and CNN networks on image classification (with a transfer-learning study)
2. Evaluation of recurrent architectures on a time-series energy disaggregation problem.

I was responsible for the design, implementation, and validation of the code.

## 1. DNN/CNN Architectures and Transfer Learning

Two notebooks on image classification.

The first compares a plain dense network against a convolutional one on MNIST,
both under stratified K-fold cross-validation, reporting per-fold accuracy,
precision, recall, and F1 for each model. The best model of each type is saved
to disk and reused by the second notebook.

The second asks whether transfer learning helps on Fashion-MNIST. It reuses the
DNN and CNN trained on MNIST in the first notebook and, for each, contrasts
training from scratch against a two-phase transfer: freeze all but the final
layer and retrain it, then unfreeze the whole network and fine-tune. The four
setups (each model, scratch versus transfer) are compared with a nonparametric
significance test.

### Results

On MNIST the CNN beat the DNN on every fold, 99.10% versus 97.93% mean test
accuracy. On Fashion-MNIST, training from scratch won and transfer from MNIST hurt:

| Technique | Mean test accuracy | Mean test F1 |
|-----------|:------------------:|:------------:|
| CNN from scratch | 91.28% | 0.9127 |
| DNN from scratch | 88.92% | 0.8889 |
| CNN transfer | 69.62% | 0.6948 |
| DNN transfer | 63.98% | 0.6288 |

A Kruskal-Wallis test (H = 21.61, p < 0.0001) with Holm-corrected pairwise
comparisons found all four techniques significantly different. The MNIST digit features (curves and edges on
a blank background) do not transfer to clothing shapes, so the pretrained
models stall well below scratch training.

Notebooks:
[ComparingBasicNNArchitectures.ipynb](01-cnn-and-transfer-learning/ComparingBasicNNArchitectures.ipynb),
[EvaluatingTransferLearningUsability.ipynb](01-cnn-and-transfer-learning/EvaluatingTransferLearningUsability.ipynb)

## 2. Recurrent Architectures for Time Series NILM

Energy disaggregation on a coffee-machine load trace: given a window of the
aggregate power signal, predict the appliance's own contribution over that
window. This is the sequence-to-sequence core of a non-intrusive load
monitoring (NILM) task, and the signal is sparse, mostly off with short bursts
of activity.

SimpleRNN, LSTM, and GRU models are built from one shared builder so they differ
only in the recurrent cell, trained with Adam and MSE under early stopping after
a hyperparameter search. They are compared on per-sequence error, loss curves,
and example reconstructions, with the ranking confirmed by a nonparametric
significance test.

Data lives in `coffeedata/` as comma-separated windows, with two scalar files
holding the maxima used to de-normalize the signals.

### Results

GRU was the best of the three architectures, leading on every error metric. The
first three columns are the best model's test-set errors; the last is the mean
RMSE over 10 independent runs.

| Architecture | RMSE (W) | MAE (W) | Max error (W) | Mean RMSE, 10 runs (W) |
|--------------|:--------:|:-------:|:-------------:|:----------------------:|
| GRU | 44.29 | 32.80 | 115.88 | 44.56 |
| RNN | 48.92 | 36.10 | 131.33 | 52.26 |
| LSTM | 49.99 | 37.45 | 127.42 | 51.07 |

A Friedman test (chi-square = 16.80, p = 0.0002) with Holm-corrected pairwise
Wilcoxon tests found GRU significantly better than both RNN and LSTM (p about
0.006 each), while RNN and LSTM were statistically indistinguishable. GRU was
also the most stable across the 10 runs. All models track the
appliance's on/off timing but underestimate its power peaks, and errors on ON
windows are roughly five times those on OFF windows, reflecting the dataset's
heavy OFF sparsity.

Notebook: [ComparingBasicRNNArchitectures.ipynb](02-rnn-time-series/ComparingBasicRNNArchitectures.ipynb)

## Running

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

The MNIST and Fashion-MNIST datasets download automatically through Keras; the
time-series data is included under `coffeedata/`. 

Random seeds are fixed across NumPy and TensorFlow, but results still vary
slightly between runs: I trained the models on a GPU, where cuDNN's RNN kernels
are non-deterministic.

Each project folder holds the graded report as `report.pdf`.

## License

GNU General Public License v3.0. See [LICENSE](LICENSE).
