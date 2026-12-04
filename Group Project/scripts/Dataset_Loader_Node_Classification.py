"""Re-created Dataset_Loader for train_gcn.py (Cora / CiteSeer / PubMed).

Interface expected by train_gcn.py:
    loader = Dataset_Loader(seed=..., dName="cora", dDescription="...",
                            dataset_source_folder_path="<dir>/cora")
    loaded = loader.load()
    loaded["graph"]["X"]                 FloatTensor  [N, F]  (raw features by default)
    loaded["graph"]["y"]                 LongTensor   [N]
    loaded["graph"]["utility"]["A"]      sparse FloatTensor [N, N]  D^-1 (A+I)
    loaded["train_test_val"]["idx_train" | "idx_val" | "idx_test"]  LongTensor

The folder must contain two tab-separated files named `node` and `link`
(node: id, features..., label ; link: id, id).

split="fixed" (default) uses contiguous index blocks in node-file order and
reproduces the sizes in the baseline results (140/300/1000, 120/300/1000,
60/300/1000). split="random" draws 20 train nodes per class and a random
300 val / 1000 test, using `seed`.
"""
import numpy as np
import scipy.sparse as sp

FIXED_SPLITS = {   # (train, val, test) index ranges
    "cora":     (range(0, 140), range(1200, 1500), range(200, 1200)),
    "citeseer": (range(0, 120), range(1200, 1500), range(200, 1200)),
    "pubmed":   (range(0, 60),  range(6000, 6300), range(6300, 7300)),
}


def row_normalize(m):
    m = sp.csr_matrix(m)
    s = np.asarray(m.sum(1)).flatten()
    inv = np.zeros_like(s, dtype=np.float64)
    inv[s != 0] = 1.0 / s[s != 0]
    return sp.diags(inv).dot(m)


class Dataset_Loader:
    def __init__(self, seed=None, dName=None, dDescription=None,
                 dataset_source_folder_path=None, split="fixed",
                 normalize_features=False, adj_norm="row"):
        self.seed = seed
        self.dataset_name = dName
        self.dataset_description = dDescription
        self.dataset_source_folder_path = dataset_source_folder_path
        self.split = split
        self.normalize_features = normalize_features   # False matches baseline
        self.adj_norm = adj_norm                       # "row" or "sym"

    # ---- pure numpy/scipy part (no torch) --------------------------------
    def build(self):
        folder = self.dataset_source_folder_path
        ids, feats, labs = [], [], []
        with open(f"{folder}/node") as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                ids.append(p[0]); feats.append(p[1:-1]); labs.append(p[-1])
        X = sp.csr_matrix(np.asarray(feats, dtype=np.float32))
        classes = sorted(set(labs))                      # sorted class order
        y = np.array([classes.index(l) for l in labs], dtype=np.int64)
        idx_map = {n: i for i, n in enumerate(ids)}
        rows, cols = [], []
        with open(f"{folder}/link") as f:
            for line in f:
                a, b = line.rstrip("\n").split("\t")
                if a != b:
                    rows.append(idx_map[a]); cols.append(idx_map[b])
        n = len(ids)
        A = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
        A = ((A + A.T) > 0).astype(np.float64)           # symmetric, binary
        A = A + sp.eye(n)
        if self.adj_norm == "sym":                       # D^-1/2 (A+I) D^-1/2
            d = np.asarray(A.sum(1)).ravel() ** -0.5
            A = sp.diags(d) @ A @ sp.diags(d)
        else:                                            # D^-1 (A + I)
            A = row_normalize(A)
        if self.normalize_features:
            X = row_normalize(X)
        return X, y, A, self._split(y)

    def _split(self, y):
        if self.split == "fixed":
            tr, va, te = (np.array(r) for r in FIXED_SPLITS[self.dataset_name])
            return tr, va, te
        rng = np.random.RandomState(self.seed)
        tr = np.concatenate([rng.permutation(np.where(y == c)[0])[:20]
                             for c in np.unique(y)])
        rest = rng.permutation(np.setdiff1d(np.arange(len(y)), tr))
        return tr, rest[:300], rest[300:1300]

    # ---- torch conversion ---------------------------------------------------
    def load(self):
        import torch
        X, y, A, (tr, va, te) = self.build()
        A = A.tocoo()
        A_t = torch.sparse_coo_tensor(
            torch.LongTensor(np.vstack([A.row, A.col])),
            torch.FloatTensor(A.data), torch.Size(A.shape)).coalesce()
        graph = {"X": torch.FloatTensor(X.toarray()),
                 "y": torch.LongTensor(y),
                 "utility": {"A": A_t}}
        splits = {"idx_train": torch.LongTensor(tr),
                  "idx_val": torch.LongTensor(va),
                  "idx_test": torch.LongTensor(te)}
        return {"graph": graph, "train_test_val": splits}
