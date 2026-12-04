# ECS 170 Classification Project

## Setup and run in VS Code

Select this Python interpreter in VS Code:

```text
/home/ssharsh/.venvs/ecs170/bin/python
```

Install the plotting dependency once:

```bash
/home/ssharsh/.venvs/ecs170/bin/python -m pip install matplotlib
```

Place `train.csv` and `test.csv` beside `train_mlp.py`, then run from the
integrated terminal:

```bash
/home/ssharsh/.venvs/ecs170/bin/python train_mlp.py
```

By default, CSVs are treated as having no header and the first column (position
`0`) is the class label, consistent with the supplied inspection script. If
your files have a header, add `--header present`. If the label is in another
column, pass its zero-based position with `--target-column N`. For example:

```bash
/home/ssharsh/.venvs/ecs170/bin/python train_mlp.py --target-column 4 --header present
```

The program uses the instructor-provided train/test partition as-is. It fits
missing-value handling, scaling, categorical encoding, and label encoding from
the training data only. The test set is reserved for final evaluation.

## Stage 2: MLP model and experiments

All models are fully connected multilayer perceptrons. Linear layers use
PyTorch's default parameter initialization, ReLU is applied after each hidden
layer, and the output layer produces one logit per class (no softmax is needed
with cross-entropy loss).

| Experiment | Hidden layers | Optimizer | Learning rate | Loss |
|---|---|---|---:|---|
| baseline | 64, 32 units | Adam | 0.001 | Cross-entropy |
| deeper_adamw | 128, 64, 32 units | AdamW | 0.001 | Cross-entropy |
| deeper_weighted | 128, 64, 32 units | AdamW | 0.0005 | Inverse-frequency weighted cross-entropy |

The default run trains for 100 epochs with a batch size of 64. You can change
the epoch count, batch size, and random seed with `--epochs`, `--batch-size`,
and `--seed`. CUDA is used automatically if available; otherwise training
runs on CPU.

## Outputs and report

After a successful run:

- `model_architecture.png` illustrates the baseline and deeper MLP layouts.
- `training_loss.png` plots training loss by epoch for each experiment.
- `results.csv` and `results.json` contain held-out test metrics.

Accuracy and weighted/macro Precision, Recall, and F1 are reported. Weighted
averages account for class frequency; macro averages weight each class equally.
Use the actual generated outputs to complete the report's dataset description,
performance table, convergence discussion, and ablation-study comparison.

The CSV files were not present in the project folder when this scaffold was
prepared, so no dataset-specific results are included yet.

## Stage 3: CNN image classification

Install dependencies with `python -m pip install -r requirements.txt`. The
instructor-provided pickle files `MNIST`, `ORL`, and `CIFAR` can be used
directly by placing them in one directory:

```text
stage_3_data/
  MNIST
  ORL
  CIFAR
```

The loaders read the supplied train/test records and labels from those files.
They also support MNIST IDX files and ORL/CIFAR image folders. For the folder
format, use `mnist/` with the standard IDX files, `orl/train/<person>/` and
`orl/test/<person>/`, and `cifar/train/<class>/` and `cifar/test/<class>/`.
ORL also accepts unsplit subject folders and makes a deterministic 80/20 split.
ORL and CIFAR image folders support PNG, JPEG, BMP, PGM, PPM, and TIFF files.

Run all datasets or select one to iterate quickly:

```bash
python scripts/train_cnn.py --data-dir /path/to/stage_3_data
python scripts/train_cnn.py --dataset mnist --data-dir /path/to/stage_3_data
python scripts/train_cnn.py --dataset cifar --experiment deeper_adamw --data-dir /path/to/stage_3_data
python scripts/train_cnn.py --dataset orl --data-dir /path/to/stage_3_data
```

To compare controlled one-setting-at-a-time ablations (depth, kernel,
stride, padding, pooling, hidden width, and loss) across all datasets:

```bash
python scripts/train_cnn.py --dataset all --data-dir /path/to/stage_3_data --output-dir results/cnn/controlled_ablations --epochs 3 --max-train-examples 1000 --experiment ablations
```

The default run uses 30 epochs, batch size 64, a fixed seed, and CUDA when
available. CIFAR-10 training normalizes each channel using training-set
statistics and applies random horizontal flips. Three shared configurations
compare a two-block 3x3 baseline, a deeper three-block model, and a two-block
5x5 model with weighted cross-entropy. Each dataset gets its own
`results/cnn/<dataset>/metrics/results.csv` and
`results.json`. CNN runs also generate a training-loss plot in
`results/cnn/<dataset>/plots/`. ORL input images are converted to one
grayscale channel before training. All three datasets are classified with
CNNs. ORL also runs a spatial-augmented CNN configuration: batch normalization,
a retained 4x4 feature map, per-image standardization, mild affine/lighting
augmentation, and a 60-epoch schedule. Use `--experiment` to select one CNN
configuration, `ablations` to run controlled single-setting comparisons,
`shared` to train the three common configurations, or `all` (the default) to
train all applicable configurations. Controlled ablation results and curves
are saved under `results/cnn/controlled_ablations/`. `--max-train-examples`
selects a deterministic stratified subset of the training split for quicker
experiments; it does not change the held-out test split.
Metrics are held-out test accuracy and weighted/macro Precision, Recall, and
F1. The JSON also records the class names and split sizes. The weighted-loss
experiment changes its optimizer, learning rate, kernel, and loss together, so
it is a combined comparison rather than an isolated loss ablation.

Generate the report-ready architecture diagram for the best-performing CNN
configuration with:

```bash
python scripts/plot_cnn_architecture.py
```

This saves `model_architecture.png` and an editable vector `model_architecture.svg`
under `results/cnn/plots/`.

For the supplied files in this repository's sibling `project stage 3/`
directory, pass that directory as `--data-dir`. Training outputs are generated
under `results/cnn/`; use the metrics CSVs and loss plots to fill in
`REPORT_TEMPLATE_CNN.md`.

## Stage 4: Text classification and generation

The Stage 4 training script uses the instructor's IMDb review ZIP directly
(no extraction is required) and the jokes CSV included in that ZIP. For example:

```bash
python scripts/train_text.py \
  --classification-source /path/to/stage_4_data.zip \
  --generation-source /path/to/stage_4_data.zip
```

The script trains bidirectional RNN, LSTM, and GRU sentiment classifiers and
word-level RNN, LSTM, and GRU joke generators. By default, classifiers train
for 4 epochs and generators for 80 epochs. Outputs include held-out
classification metrics, token-overlap generation scores, learning curves,
generated examples, and model weights under `results/stage4/`. See
`REPORT_TEMPLATE_STAGE4.md` for the report-ready results and methodology.

To clean and use a pretrained GloVe archive, pass it with `--embedding-source`.
The script streams the compressed archive without extracting the full
multi-gigabyte text file, keeps finite vectors of the requested width for
tokens in the two training vocabularies, and writes the filtered vectors and
coverage/cleaning statistics alongside the results. Pretrained rows are
fine-tuned during training; words without a vector keep their random
initialization. For the 50d archive (set `--embedding-dim` to match the
selected archive):

```bash
python scripts/train_text.py \
  --classification-source /path/to/stage_4_data.zip \
  --generation-source /path/to/stage_4_data.zip \
  --embedding-source /path/to/glove.2024.wikigiga.50d.zip \
  --embedding-dim 50 \
  --output-dir results/stage4/glove50d
```

Keeping this run in a separate output directory preserves the random-
initialization baseline for comparison.

The same procedure was used for the 100d, 200d, and 300d archives, writing
each experiment to its own `results/stage4/glove<dimension>d/` directory.

## Stage 5: Graph convolutional node classification

The instructor-provided Cora, Citeseer, and Pubmed files are in
`stage_5_data/stage_5_data/`. Train a standalone two-layer GCN and evaluate
all three datasets with:

```bash
/home/ssharsh/.venvs/ecs170/bin/python scripts/train_gcn.py --dataset all
```

For ablation_gcn.py, use:
```bash
py scripts/ablation_gcn.py --dataset all --data-dir stage_5_data
```

Use `--dataset cora`, `--dataset citeseer`, or `--dataset pubmed` for a
single run. The script writes model weights, learning curves, and metrics
under `results/stage5/`. The report template is in
`REPORT_TEMPLATE_STAGE5.md`.


