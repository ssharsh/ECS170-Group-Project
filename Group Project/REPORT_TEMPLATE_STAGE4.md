# Stage 4: Text Classification and Generation

## 4.1 Dataset inspection

The instructor-provided IMDb dataset contains 50,000 movie reviews: 25,000
training and 25,000 test examples, balanced between negative and positive
sentiment. Reviews are plain-text files arranged by split and label. Initial
inspection showed informal prose, punctuation, and HTML line-break tags.

The generation dataset is a CSV containing 1,622 short jokes, with an ID and
joke text for each row. Examples include a bartender/jumper-cables joke and
short question-and-answer jokes. The provided classification ZIP contains
the complete dataset; the separately extracted folder may be incomplete.

## 4.2 Model and preprocessing

Text was lowercased and tokenized into words, numbers, and punctuation, with
HTML tags removed. The classification vocabulary was built from training
reviews only; rare words were omitted and unseen words mapped to an unknown
token. Review sequences were limited to 400 tokens, retaining tokens from
both the beginning and end of longer reviews.

The randomly initialized baseline sentiment classifiers use a 64-dimensional
embedding and a bidirectional recurrent layer with 64 hidden units in each direction,
dropout, and a two-class output layer. The recurrent cell was varied among
vanilla RNN, LSTM, and GRU. Each classifier used Adam (learning rate 0.001),
cross-entropy loss, a batch size of 128, and the same random seed and epoch
count. The instructor-provided test split was used only for evaluation.

The randomly initialized baseline joke generators use word-level next-token
prediction, a 64-dimensional embedding, a recurrent layer with 128 hidden
units, and a vocabulary built from the joke corpus. RNN, LSTM, and GRU variants used Adam (learning rate
0.002), cross-entropy loss, a batch size of 64, and the same seed. At
generation time, the model was given three words from an observed joke and
sampled up to 40 further tokens.

## 4.3 Text classification results

The models were trained for four epochs. The learning-curve figure shows
training loss and held-out test accuracy by epoch.

![Text classification learning curves](./results/stage4/plots/classification_learning_curves.png)

| Model | Accuracy | Weighted precision | Weighted recall | Weighted F1 | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNN | 62.57% | 62.58% | 62.57% | 62.56% | 62.58% | 62.57% | 62.56% |
| LSTM | 76.14% | 76.72% | 76.14% | 76.01% | 76.72% | 76.14% | 76.01% |
| GRU | **76.75%** | **77.29%** | **76.75%** | **76.64%** | **77.29%** | **76.75%** | **76.64%** |

The GRU had the strongest final held-out accuracy and F1 among these
four-epoch runs. The vanilla RNN's test accuracy peaked at epoch 3 and then
dropped at epoch 4, while its training loss continued to decline.

## 4.4 Text generation results

Each generator trained for 80 epochs on all 1,622 jokes. To assess generated
text, three prompts were selected from the corpus. For each prompt, the
generated continuation was compared with continuations in training jokes
sharing the same first three tokens. The reported token-overlap precision,
recall, and F1 use the best matching reference for each prompt and are
averaged across prompts. Exact continuation matches are also counted. This
measures similarity to the training corpus, not generalization to held-out
jokes.

![Text generation learning curves](./results/stage4/plots/generation_learning_curves.png)

| Model | Mean continuation precision | Mean continuation recall | Mean continuation F1 | Exact matches / 3 |
|---|---:|---:|---:|---:|
| RNN | **65.91%** | **62.96%** | **64.36%** | 1 |
| LSTM | 66.20% | 58.70% | 61.63% | 0 |
| GRU | 3.33% | 10.85% | 5.08% | 0 |

The RNN obtained the highest mean continuation F1, but one of its three
outputs exactly matched a training continuation, indicating memorization.
The GRU outputs were repetitive and had little overlap with the references.
Because only three prompts were evaluated and the score uses the best match
among all training jokes sharing each prompt, these scores are a small
qualitative comparison rather than a reliable held-out generation measure.

Generated samples and their closest training-set comparisons are in
[`generated_examples.txt`](./results/stage4/generated_examples.txt).

## 4.5 Recurrent-unit comparison

The RNN, LSTM, and GRU used the same embedding sizes, hidden dimensions,
optimizer, batch sizes, seed, data, and training schedule within each task;
only the recurrent unit changed. The GRU was the best classification variant
in this run based on held-out accuracy (76.75%) and weighted F1 (76.64%),
narrowly ahead of the LSTM.
The vanilla RNN had the highest measured generation continuation F1 (64.36%),
but its exact match among three prompts indicates that this score partly
reflects memorization. These comparisons are specific to the stated training
schedules and the small, training-corpus-based generation evaluation.

## 4.6 Pretrained GloVe experiment

The four supplied GloVe archives provide 50-, 100-, 200-, and 300-dimensional
vectors. Each archive was streamed from its ZIP without extracting the
multi-gigabyte text file. For each dimensionality, rows were filtered to the
union of the classification and generation training vocabularies; malformed
rows and non-finite matched vectors were discarded, duplicate matched tokens
were ignored, and retained tokens were lowercased to match preprocessing.
Each cleaned subset contains 30,587 vectors; 3,533 malformed rows were
skipped and no matched tokens were duplicated. Coverage was 29,795 of 29,998
classification tokens (99.32%) and 4,493 of 4,690 generation tokens (95.80%)
for each archive. The pretrained embedding rows were fine-tuned during
training; unmatched words retained random initialization. The classification
vocabulary used training reviews only, and the generation vocabulary used
the joke corpus.

The classifier architecture and schedule were otherwise unchanged; embedding
width was set to each archive's dimension. Each cell below shows test
accuracy / weighted F1. The random baseline uses a 64-dimensional learned
embedding.

| Embedding | RNN | LSTM | GRU |
|---|---:|---:|---:|
| Random 64d | 62.57% / 62.56% | 76.14% / 76.01% | 76.75% / 76.64% |
| GloVe 50d | 69.42% / 67.14% | 86.52% / 86.52% | 89.35% / 89.35% |
| GloVe 100d | 77.75% / 77.22% | 85.87% / 85.76% | **89.63% / 89.63%** |
| GloVe 200d | 79.60% / 79.49% | **87.08% / 87.04%** | 88.94% / 88.92% |
| GloVe 300d | **80.91% / 80.83%** | 86.29% / 86.19% | 89.17% / 89.15% |

![GloVe text classification learning curves](./results/stage4/glove50d/plots/classification_learning_curves.png)

![GloVe 100d text classification learning curves](./results/stage4/glove100d/plots/classification_learning_curves.png)

![GloVe 200d text classification learning curves](./results/stage4/glove200d/plots/classification_learning_curves.png)

![GloVe 300d text classification learning curves](./results/stage4/glove300d/plots/classification_learning_curves.png)

The GloVe-initialized 100d GRU gave the best classification accuracy and
weighted F1 (89.63%) in these four-epoch runs. The 300d RNN had the highest
RNN accuracy (80.91%), but each recurrent type favored a different
dimensionality. These are comparisons of single runs, not evidence that a
particular dimensionality is generally superior.

For generation, the same four embedding sizes were used. Each model trained
for 80 epochs and was scored against training jokes sharing each prompt.
Cells show mean continuation F1 / exact matches among the three prompts:

| Embedding | RNN | LSTM | GRU |
|---|---:|---:|---:|
| Random 64d | 64.36% / 1 | 61.63% / 0 | 5.08% / 0 |
| GloVe 50d | 56.75% / 1 | 55.46% / 0 | 3.91% / 0 |
| GloVe 100d | 33.33% / 0 | 47.56% / 0 | 3.95% / 0 |
| GloVe 200d | 36.38% / 0 | 36.54% / 0 | **15.14% / 0** |
| GloVe 300d | **57.78% / 1** | 41.93% / 0 | 3.90% / 0 |

![GloVe joke generation learning curves](./results/stage4/glove50d/plots/generation_learning_curves.png)

![GloVe 100d joke generation learning curves](./results/stage4/glove100d/plots/generation_learning_curves.png)

![GloVe 200d joke generation learning curves](./results/stage4/glove200d/plots/generation_learning_curves.png)

![GloVe 300d joke generation learning curves](./results/stage4/glove300d/plots/generation_learning_curves.png)

No GloVe size consistently improved the three-prompt continuation scores over
the random baseline. The RNN exactly reproduced matching training
continuations with the 50d and 300d embeddings. The 200d GRU had its best
generation score among the tested GRU runs, but its output remained weaker
than the RNN/LSTM. This evaluation uses only three prompts and best-match
references from the training corpus, so it is qualitative rather than a
measure of held-out generation performance. Generated examples are saved
separately for [50d](./results/stage4/glove50d/generated_examples.txt),
[100d](./results/stage4/glove100d/generated_examples.txt),
[200d](./results/stage4/glove200d/generated_examples.txt), and
[300d](./results/stage4/glove300d/generated_examples.txt).

### Reproducibility and outputs

Run `scripts/train_text.py` with the instructor's Stage 4 ZIP as both the
classification and generation source. It writes metrics to
`results/stage4/metrics/`, learning curves to `results/stage4/plots/`, model
weights to `results/stage4/models/`, and generated samples to
`results/stage4/generated_examples.txt`. The pretrained embedding runs are
stored separately under `results/stage4/glove50d/`, `glove100d/`, `glove200d/`,
and `glove300d/`.
