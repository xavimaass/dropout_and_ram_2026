# dropout_and_ram_2026

This repository implements the code for reproducing the experimental results for the paper "Dropout and Random Gradient Masking Are Asymptotically Equivalent in Large ResNets".

The repository is set up using [`uv`](https://docs.astral.sh/uv/). To run this code, you can install all required dependencies by simply running
```bash
uv sync
```

MNIST is downloaded through torchvision and cached in `datasets/mnist/MNIST/raw/`;
it does not require the OpenML API. The loader combines the original training and
test sets before applying the experiment's digit filter, seeded subsample, and
80/20 split, preserving the previous data preparation.

For a machine without internet access, first populate the cache on a connected
machine:

```bash
uv run python -c "from src.utils import make_dataset_mnist; make_dataset_mnist(N=1000, digits=[4, 7])"
```

Then copy `datasets/mnist/` to the same location in the other machine's checkout.
Subsequent runs reuse the cached files without downloading them again.

The folder `src` contains the source code for the ResNet implementation. 
The code for reproducing the result is organized in the following jupyter notebooks:
- `mnist_config.py`, `cifar10_config.py`, and `cifar100_config.py` contain the parameters for the MNIST, CIFAR-10, and CIFAR-100 experiments.
- `main.py` runs the baseline, Dropout, and RaM training dynamics and saves the results. Select the task with `--dataset mnist`, `--dataset cifar10`, or `--dataset cifar100` (default: MNIST), and select sizes with `--shape L M`. The mask distribution is set at the top of the file.
- `plots_from_multi_runs.ipynb` contains the code for creating a dataframe of "results" from the saved checkpoints of a training run.
- `plots_from_multi_runs_load.ipynb` contains the code for loading the "results" dataframe and producing the "convergence rate" plots displayed in the article.
- `plot_params_single_run.ipynb` and `plot_test_loss_single_run.ipynb` contain the code for loading a training checkpoint directly and producing (respectively) the plots for: the parameters at the end of training or the test_loss throughout training for the different variants.

## Comparing CIFAR-10 and CIFAR-100

CIFAR-100 uses the 100 fine labels, with 50,000 training and 10,000 test
images ([dataset description](https://www.cs.toronto.edu/~kriz/cifar.html)).
Both CIFAR loaders preserve those official splits, standardize channels using
the full training split's statistics, and flatten images to 3072 inputs.
CIFAR-100 is cached under `datasets/cifar100/`. Set `N` in its configuration
to subsample training data, or `classes` to select fine labels; the output
dimension follows the selected classes.

Run matching short experiments, for example:

```bash
uv run python main.py --dataset cifar10 --optimizer muon --shape 4 8 --steps 50 --repetitions 1
uv run python main.py --dataset cifar100 --optimizer muon --shape 4 8 --steps 50 --repetitions 1
```

The CIFAR configurations share hidden dimension `D=50`, initialization and
sampling seeds, batch size, keep rate, and default training length. Results
are saved separately under `data/cifar10/` and `data/cifar100/`. For every
optimizer, both configurations use `lr_out = 0.1*d_out`, so the configured output learning rate is
1.0 for CIFAR-10 and 10.0 for full CIFAR-100. Set it explicitly in the
configurations if the comparison requires identical output learning rates.
All optimizers default to `lr = config.tau` and preserve `config.lr_in` and
`config.lr_out`. Passing `--lr` overrides only the residual learning rate.
For full CIFAR-100, the defaults are `lr=0.4`, `lr_in=0.4/3072`, and
`lr_out=10.0`. SGD multiplies embedding rates by `D` when applying raw
gradients; Adam and Muon apply the configured rates directly to their
optimizer directions.

In the plotting notebooks, select `DATASET = "cifar100"`. In
`plot_test_loss_single_run.ipynb`, also match `optimizer`, `L, M`, and the
`run_*` overrides to the saved run. For the example above, use
`optimizer = "muon"`, `L, M = 4, 8`, and `run_repetitions = 1`; the other
overrides can stay `None`. The loss plot autoscales for the selected task.
Raw cross-entropy has a different reference level across datasets: uniform
predictions give `log(10) ≈ 2.303` and `log(100) ≈ 4.605`. Compare
Dropout–RaM gaps within each dataset, or use `loss / log(d_out)` when
comparing loss relative to that reference across datasets.

## Comparing Dropout and RaM with Adam or Muon

Run the same five updates on the MNIST 4-vs-7 task at two depths and widths. Each dropout/RaM pair shares its initialization, minibatches, and per-step masks.

```bash
uv run python main.py --optimizer adam --lr 0.01 --shape 4 8 --shape 16 32 --steps 5 --repetitions 1
uv run python main.py --optimizer muon --lr 0.01 --shape 4 8 --shape 16 32 --steps 5 --repetitions 1
```

Each run prints the final parameter gap ΔZ for each mask variant. It takes the maximum over units and layers of the Euclidean distance between paired `(U, V)` vectors, then averages over repetitions. Use `--keep-rate 1` for a control in which all three trajectories should agree up to rounding. For a size sweep, repeat `--shape L M` while holding the learning rate, keep rate, and number of updates fixed. The driver saves parameters and loss histories under `data/<dataset>/<mask_distribution>/adam/` or `muon/`. The `gd` checkpoint key denotes the unmasked baseline for the selected optimizer.

**Update convention.** Dropout differentiates the masked forward pass. RaM differentiates the clean forward pass and applies the same unit mask to the corresponding rows of both residual gradients. Both optimizers multiply residual gradients by `L*M` (the model has α = 1) before updating their state. The outer learning rate acts directly on the resulting direction. A unit with a zero current gradient can still move through its accumulated history.

- **Adam** uses bias-corrected first and second moments, with defaults `beta1=0.9`, `beta2=0.999`, and `eps=1e-8`. The second moment squares the masked gradient.
- **ParticleMuon** uses EMA momentum (`beta=0.95`), Nesterov, and five quintic Newton–Schulz iterations. Each layer's `U` and `V` gets a separate transform. For momentum input `A`, the initial iterate is `A / (||A||_F + eps*sqrt(M))` and the output is `sqrt(M)*X_final`, with `eps=1e-7`.

MNIST freezes the input and output embeddings through `lr_in=lr_out=0`.
Adam and Muon transform raw embedding gradients, then apply the dataset's
configured `lr_in` and `lr_out`. Muon uses a width multiplier of one on those
matrices. All optimizers use `config.tau` unless `--lr` is provided; there is
no separate adaptive learning-rate default. To plot an older run with a
different learning rate, set `run_lr` to that run's value in the loss notebook.
SGD remains the default optimizer for reproducing the paper.

In Python, pass `optimizer=Adam(...)` or `optimizer=ParticleMuon(...)` from `src.jax_resnet.optimizers` to the MSE or cross-entropy training scans. For a custom loop, initialize `state = optimizer.init(params)` once and carry the returned state through each call to `src.jax_resnet.training.optimizer_step`. The masked adaptive scans default to `full_unit_dropout`, with one scalar per unit shared across coordinates and examples. The experiment driver also tests width-shared and depth-shared unit masks and uses the dataset configuration for the tracked last particle.
