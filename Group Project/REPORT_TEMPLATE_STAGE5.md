# Stage 5: Graph Convolutional Node Classification

## 1. Task Description

This project performs semi-supervised node classification on the Cora,
Citeseer, and Pubmed citation networks. Each node is a publication represented
by a sparse bag-of-words feature vector. Directed citation relationships are
treated as undirected graph edges, and the task is to predict each node's
research topic.

Each dataset is stored as a `node` file and a `link` file. The `node` file
contains a node ID, sparse binary bag-of-words feature columns, and the node
class label. The `link` file contains citation pairs represented by source and
destination node IDs. The loader maps the IDs to consecutive node indices,
adds the reverse direction to make the citation graph undirected, and adds
self-loops before symmetric normalization.

## 2. GCN Model

The model has two graph convolution layers:

1. `GCNConv(X, A) -> ReLU -> Dropout`
2. `GCNConv(H, A) -> class logits`

The adjacency matrix is symmetrically normalized with a self-loop:
`D^-1/2 (A + I) D^-1/2`. Training uses Adam, cross-entropy loss, and the
instructor-supplied train/validation/test index ranges.

## 3. Dataset and Experimental Results

| Dataset | Nodes | Features | Classes | Train | Validation | Test | Accuracy | Weighted F1 | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cora | 2708 | 1433 | 7 | 140 | 300 | 1000 | 0.820 | 0.8195 | 0.7999 |
| Citeseer | 3312 | 3703 | 6 | 120 | 300 | 1000 | 0.670 | 0.6290 | 0.4899 |
| Pubmed | 19717 | 500 | 3 | 60 | 300 | 1000 | 0.782 | 0.7829 | 0.7777 |

The learning curves and results for each dataset are shown below.

### Cora

![Cora GCN learning curves](results/stage5/cora/plots/learning_curves.png)

Cora ran for 50 epochs and achieved the best validation accuracy of 81.67%.
The test accuracy was 82.0%, with weighted F1 of 81.95% and macro F1 of
79.99%. Cora produced the strongest macro-level result among the three
datasets, despite being trained with 140 labeled nodes.

### Citeseer

![Citeseer GCN learning curves](results/stage5/citeseer/plots/learning_curves.png)

Citeseer ran for 97 epochs and achieved the best validation accuracy of
45.33%. Its test accuracy was 67.0%, weighted F1 was 62.90%, and macro F1 was
48.99%. The lower macro F1 indicates that performance was uneven across
classes. In particular, the per-class F1 scores ranged from 15.15% to 80.61%.
This dataset had 120 labeled training nodes and the highest feature dimension,
with 3703 features, so sparse class evidence and the small training set likely
made classification more difficult.

### Pubmed

![Pubmed GCN learning curves](results/stage5/pubmed/plots/learning_curves.png)

Pubmed ran for 84 epochs and achieved the best validation accuracy of 78.33%.
The test accuracy was 78.2%, with weighted F1 of 78.29% and macro F1 of
77.77%. Although Pubmed is substantially larger than Cora and Citeseer,
containing 19717 nodes, it has only 500 features and three classes. It was
also trained with only 60 labeled nodes, yet its test performance remained
close to Cora.

## 4. Discussion

The loss and accuracy curves show that the model learned useful graph
representations, although the datasets converged at different rates and with
different levels of stability. Cora reached its best validation model after 50
epochs, Citeseer after 97 epochs, and Pubmed after 84 epochs. Early stopping
was triggered when validation accuracy did not improve for 25 epochs.

Cora produced the highest test accuracy at 82.0%, followed by Pubmed at
78.2% and Citeseer at 67.0%. Cora also had the strongest macro F1, which
suggests more balanced class predictions than Citeseer. Pubmed's three-class
formulation and lower feature dimension did not prevent strong performance,
and it performed better than Citeseer overall. Citeseer had the smallest
training set relative to its feature dimension and the largest number of
per-class performance differences, resulting in the weakest macro F1.

Overall, test performance was influenced by more than graph size alone:
class count, feature dimension, graph structure, and the number of labeled
training nodes all affect how effectively the two GCN convolution layers
propagate and aggregate node information. The common training configuration
used 16 hidden units, dropout of 0.5, learning rate of 0.01, weight decay of
5e-4, and seed 42.
