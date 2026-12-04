import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))
from Dataset_Loader_Node_Classification import Dataset_Loader

BASE = dict(hid=16, layers=2, p=0.5, wd=5e-4)
GRID = {
    "layers": [1, 2, 3, 4],
    "hid": [8, 16, 32, 64, 128],
    "p": [0.0, 0.3, 0.5, 0.7],
    "wd": [0.0, 5e-4, 5e-3],
}


class GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, features, adjacency):
        support = torch.mm(features, self.weight)
        return torch.spmm(adjacency, support)


class GCN(nn.Module):
    """Same as train_gcn.py for num_layers=2: conv -> relu -> dropout -> conv."""

    def __init__(self, input_dim, hidden_dim, output_dim, dropout, num_layers=2):
        super().__init__()
        dims = [input_dim] + [hidden_dim] * (num_layers - 1) + [output_dim]
        self.layers = nn.ModuleList(
            GraphConvolution(dims[i], dims[i + 1]) for i in range(num_layers)
        )
        self.dropout = dropout

    def forward(self, features, adjacency):
        h = features
        for i, layer in enumerate(self.layers):
            h = layer(h, adjacency)
            if i < len(self.layers) - 1:
                h = F.relu(h)
                h = F.dropout(h, p=self.dropout, training=self.training)
        return h


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_data(dataset, data_dir, seed, split):
    loaded = Dataset_Loader(
        seed=seed,
        dName=dataset,
        dDescription="Citation network",
        dataset_source_folder_path=str(data_dir / dataset),
        split=split,
    ).load()
    graph, s = loaded["graph"], loaded["train_test_val"]
    return dict(x=graph["X"], y=graph["y"], adj=graph["utility"]["A"],
                tr=s["idx_train"], va=s["idx_val"], te=s["idx_test"])


def train_one(d, hid, layers, p, wd, seed, epochs, patience, lr=0.01):
    set_seed(seed)
    x, y, adj = d["x"], d["y"], d["adj"]
    tr, va, te = d["tr"], d["va"], d["te"]
    model = GCN(x.shape[1], hid, int(y.max().item()) + 1, p, layers)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    best_val, best_test, best_f1, best_epoch, bad = -1.0, 0.0, 0.0, 0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(x, adj)[tr], y[tr])
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            pred = model(x, adj).argmax(dim=1)
        val_acc = accuracy_score(y[va].numpy(), pred[va].numpy())
        if val_acc > best_val:      # same rule as train_gcn.py (strict >)
            yt, pt = y[te].numpy(), pred[te].numpy()
            best_val = val_acc
            best_test = accuracy_score(yt, pt)
            best_f1 = f1_score(yt, pt, average="macro", zero_division=0)
            best_epoch, bad = epoch, 0
        else:
            bad += 1
        if bad >= patience:
            break
    return best_val, best_test, best_f1, epoch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["cora", "citeseer", "pubmed", "all"],
                    default="all")
    ap.add_argument("--split", choices=["fixed", "random"], default="fixed")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--data-dir", type=Path,
                    default=PROJECT_DIR / "stage_5_data" / "stage_5_data")
    ap.add_argument("--output-dir", type=Path,
                    default=PROJECT_DIR / "results" / "stage5" / "ablation")
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    names = ["cora", "citeseer", "pubmed"] if args.dataset == "all" else [args.dataset]
    seeds = list(range(args.seeds))
    for name in names:
        data_cache = {}

        def get_data(seed):
            key = 0 if args.split == "fixed" else seed
            if key not in data_cache:
                data_cache[key] = load_data(name, args.data_dir, key, args.split)
            return data_cache[key]

        run_cache, rows = {}, []
        for factor, values in GRID.items():
            for v in values:
                cfg = {**BASE, factor: v}
                key = (cfg["hid"], cfg["layers"], cfg["p"], cfg["wd"])
                if key not in run_cache:   # baseline config is reused, not rerun
                    run_cache[key] = np.array([
                        train_one(get_data(s), cfg["hid"], cfg["layers"],
                                  cfg["p"], cfg["wd"], s, args.epochs,
                                  args.patience)
                        for s in seeds
                    ])
                r = run_cache[key]
                row = dict(
                    dataset=name, split=args.split, factor=factor, value=v,
                    val_mean=r[:, 0].mean(),
                    test_mean=r[:, 1].mean(), test_std=r[:, 1].std(),
                    macro_f1_mean=r[:, 2].mean(), macro_f1_std=r[:, 2].std(),
                    epochs_mean=r[:, 3].mean(),
                    is_baseline=(v == BASE[factor]),
                )
                rows.append(row)
                print(f"{name:9s} {factor:6s}={v!s:7s} val {row['val_mean']:.3f}  "
                      f"test {row['test_mean']:.3f}+-{row['test_std']:.3f}  "
                      f"F1 {row['macro_f1_mean']:.3f}  "
                      f"epochs {row['epochs_mean']:.0f}", flush=True)

        stem = args.output_dir / f"ablation_{name}_{args.split}"
        with open(f"{stem}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        with open(f"{stem}.json", "w") as f:
            json.dump(rows, f, indent=1)
        print(f"Saved {stem}.csv\n")


if __name__ == "__main__":
    main()
