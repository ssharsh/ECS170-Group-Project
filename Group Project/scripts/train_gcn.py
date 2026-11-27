import argparse
import csv
import json
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))
from Dataset_Loader_Node_Classification import Dataset_Loader


class GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, features, adjacency):
        support = torch.mm(features, self.weight)
        return torch.spmm(adjacency, support)


class GCN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, dropout):
        super().__init__()
        self.conv1 = GraphConvolution(input_dim, hidden_dim)
        self.conv2 = GraphConvolution(hidden_dim, output_dim)
        self.dropout = dropout

    def forward(self, features, adjacency):
        embeddings = F.relu(self.conv1(features, adjacency))
        embeddings = F.dropout(embeddings, p=self.dropout, training=self.training)
        logits = self.conv2(embeddings, adjacency)
        return logits, embeddings


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def accuracy(logits, labels, indices):
    predictions = logits[indices].argmax(dim=1)
    return accuracy_score(labels[indices].cpu().numpy(), predictions.cpu().numpy())


def train_dataset(dataset_name, data_dir, output_dir, epochs, hidden_dim,
                  dropout, learning_rate, weight_decay, seed, patience):
    set_seed(seed)
    loader = Dataset_Loader(
        seed=seed,
        dName=dataset_name,
        dDescription="Citation network",
        dataset_source_folder_path=str(data_dir / dataset_name),
    )
    loaded = loader.load()
    graph = loaded["graph"]
    splits = loaded["train_test_val"]

    features = graph["X"]
    labels = graph["y"]
    adjacency = graph["utility"]["A"]
    idx_train = splits["idx_train"]
    idx_val = splits["idx_val"]
    idx_test = splits["idx_test"]
    num_classes = int(labels.max().item()) + 1

    model = GCN(features.shape[1], hidden_dim, num_classes, dropout)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    criterion = nn.CrossEntropyLoss()

    history = []
    best_val_accuracy = -1.0
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits, _ = model(features, adjacency)
        loss = criterion(logits[idx_train], labels[idx_train])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits, _ = model(features, adjacency)
            train_loss = criterion(logits[idx_train], labels[idx_train]).item()
            val_loss = criterion(logits[idx_val], labels[idx_val]).item()
            train_acc = accuracy(logits, labels, idx_train)
            val_acc = accuracy(logits, labels, idx_val)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_accuracy": train_acc,
            "val_accuracy": val_acc,
        })

        if val_acc > best_val_accuracy:
            best_val_accuracy = val_acc
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits, embeddings = model(features, adjacency)
        test_predictions = logits[idx_test].argmax(dim=1).cpu().numpy()
        test_labels = labels[idx_test].cpu().numpy()

    precision, recall, f1, _ = precision_recall_fscore_support(
        test_labels, test_predictions, average=None, zero_division=0
    )
    weighted = precision_recall_fscore_support(
        test_labels, test_predictions, average="weighted", zero_division=0
    )
    macro = precision_recall_fscore_support(
        test_labels, test_predictions, average="macro", zero_division=0
    )
    metrics = {
        "accuracy": float(accuracy_score(test_labels, test_predictions)),
        "weighted_precision": float(weighted[0]),
        "weighted_recall": float(weighted[1]),
        "weighted_f1": float(weighted[2]),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "per_class_precision": precision.tolist(),
        "per_class_recall": recall.tolist(),
        "per_class_f1": f1.tolist(),
    }

    dataset_output = output_dir / dataset_name
    (dataset_output / "models").mkdir(parents=True, exist_ok=True)
    (dataset_output / "metrics").mkdir(parents=True, exist_ok=True)
    (dataset_output / "plots").mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), dataset_output / "models" / "gcn.pt")

    with (dataset_output / "metrics" / "learning_curves.json").open("w") as f:
        json.dump(history, f, indent=2)

    result = {
        "dataset": dataset_name,
        "seed": seed,
        "epochs_run": len(history),
        "nodes": features.shape[0],
        "features": features.shape[1],
        "classes": num_classes,
        "train_nodes": len(idx_train),
        "validation_nodes": len(idx_val),
        "test_nodes": len(idx_test),
        "hidden_dim": hidden_dim,
        "dropout": dropout,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "best_validation_accuracy": best_val_accuracy,
        "test_metrics": metrics,
    }
    with (dataset_output / "metrics" / "results.json").open("w") as f:
        json.dump(result, f, indent=2)

    epochs_used = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs_used, [row["train_loss"] for row in history],
                 label="Training")
    axes[0].plot(epochs_used, [row["val_loss"] for row in history],
                 label="Validation")
    axes[0].set_title("Cross-entropy loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs_used, [row["train_accuracy"] for row in history],
                 label="Training")
    axes[1].plot(epochs_used, [row["val_accuracy"] for row in history],
                 label="Validation")
    axes[1].set_title("Node classification accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.suptitle(f"{dataset_name.upper()} GCN learning curves")
    fig.tight_layout()
    fig.savefig(dataset_output / "plots" / "learning_curves.png", dpi=180)
    plt.close(fig)

    print(
        f"{dataset_name}: test accuracy={metrics['accuracy']:.4f}, "
        f"macro F1={metrics['macro_f1']:.4f}, "
        f"epochs={len(history)}"
    )
    return result


def main():
    parser = argparse.ArgumentParser(description="Train a GCN on a citation network")
    parser.add_argument("--dataset", choices=["cora", "citeseer", "pubmed", "all"],
                        default="all")
    parser.add_argument("--data-dir", type=Path,
                        default=PROJECT_DIR / "stage_5_data" / "stage_5_data")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_DIR / "results" / "stage5")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=25)
    args = parser.parse_args()

    datasets = ["cora", "citeseer", "pubmed"] if args.dataset == "all" else [args.dataset]
    results = []
    for dataset_name in datasets:
        results.append(train_dataset(
            dataset_name, args.data_dir, args.output_dir, args.epochs,
            args.hidden_dim, args.dropout, args.learning_rate, args.weight_decay,
            args.seed, args.patience,
        ))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "summary.json").open("w") as f:
        json.dump(results, f, indent=2)

    csv_path = args.output_dir / "results.csv"
    fieldnames = [
        "dataset", "nodes", "features", "classes", "train_nodes",
        "validation_nodes", "test_nodes", "accuracy", "weighted_precision",
        "weighted_recall", "weighted_f1", "macro_precision", "macro_recall",
        "macro_f1", "epochs_run",
    ]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            row = {
                key: result[key]
                for key in ("dataset", "nodes", "features", "classes",
                            "train_nodes", "validation_nodes", "test_nodes",
                            "epochs_run")
            }
            for key in (
                "accuracy", "weighted_precision", "weighted_recall",
                "weighted_f1", "macro_precision", "macro_recall", "macro_f1",
            ):
                row[key] = result["test_metrics"][key]
            writer.writerow(row)

    print(f"Results written to {args.output_dir}")


if __name__ == "__main__":
    main()
