#!/usr/bin/env python3
"""Train RNN-family models for the Stage 4 text classification/generation tasks."""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset


PAD = "<pad>"
UNK = "<unk>"
BOS = "<bos>"
EOS = "<eos>"
TOKEN_PATTERN = re.compile(r"[a-z0-9]+|[^\w\s]", re.IGNORECASE)
MODEL_TYPES = ("RNN", "LSTM", "GRU")
CLASS_MAX_LENGTH = 400
GENERATION_MAX_LENGTH = 80


def tokenize(text: str) -> list[str]:
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    return TOKEN_PATTERN.findall(text.lower())


def make_vocab(documents: list[list[str]], max_size: int, min_frequency: int = 1) -> dict[str, int]:
    counts = Counter(token for document in documents for token in document)
    vocab = {PAD: 0, UNK: 1}
    for token, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        if count < min_frequency or len(vocab) >= max_size:
            continue
        if token not in vocab:
            vocab[token] = len(vocab)
    return vocab


def encode(tokens: list[str], vocab: dict[str, int], limit: int | None = None) -> list[int]:
    values = [vocab.get(token, vocab[UNK]) for token in tokens]
    if limit is not None and len(values) > limit:
        half = limit // 2
        values = values[:half] + values[-(limit - half):]
    return values or [vocab[UNK]]


def load_classification_data(source: Path) -> dict[str, list[tuple[str, int]]]:
    data: dict[str, list[tuple[str, int]]] = {"train": [], "test": []}
    if source.is_file() and source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as archive:
            for name in archive.namelist():
                parts = PurePosixPath(name.replace("\\", "/")).parts
                if "__MACOSX" in parts or "text_classification" not in parts:
                    continue
                index = parts.index("text_classification")
                if len(parts) <= index + 3 or parts[-1].lower().endswith(".txt") is False:
                    continue
                split, label = parts[index + 1:index + 3]
                if split not in data or label not in ("neg", "pos"):
                    continue
                text = archive.read(name).decode("utf-8", errors="replace")
                data[split].append((text, int(label == "pos")))
    else:
        base = source / "text_classification" if (source / "text_classification").is_dir() else source
        for split in data:
            for label, target in (("neg", 0), ("pos", 1)):
                for path in sorted((base / split / label).glob("*.txt")):
                    data[split].append((path.read_text(encoding="utf-8", errors="replace"), target))
    for split in data:
        data[split].sort(key=lambda row: (row[1], row[0][:80]))
    if not data["train"] or not data["test"]:
        raise FileNotFoundError(
            "Expected text_classification/{train,test}/{neg,pos} data in the folder or ZIP."
        )
    return data


def load_jokes(source: Path) -> list[str]:
    if source.is_dir():
        candidates = [source / "text_generation" / "data", source / "data"]
        path = next((candidate for candidate in candidates if candidate.is_file()), None)
    elif source.is_file() and source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as archive:
            candidates = [
                name for name in archive.namelist()
                if PurePosixPath(name.replace("\\", "/")).name.lower() == "data"
                and "text_generation" in PurePosixPath(name.replace("\\", "/")).parts
                and "__MACOSX" not in PurePosixPath(name.replace("\\", "/")).parts
            ]
            if len(candidates) != 1:
                raise ValueError(
                    f"Expected one text_generation/data CSV in {source}, found {len(candidates)}."
                )
            with archive.open(candidates[0]) as raw:
                jokes = _read_jokes_csv(io.TextIOWrapper(raw, encoding="utf-8-sig"))
        if not jokes:
            raise ValueError(f"No joke text found in {source}")
        return jokes
    else:
        path = source
    if path is None or not path.is_file():
        raise FileNotFoundError("Could not find the text_generation/data CSV file.")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        jokes = _read_jokes_csv(stream)
    if not jokes:
        raise ValueError(f"No joke text found in {path}")
    return jokes


def _read_jokes_csv(stream) -> list[str]:
    return [
        row["Joke"].strip()
        for row in csv.DictReader(stream)
        if row.get("Joke", "").strip()
    ]


def build_classification_vocab(train_rows) -> dict[str, int]:
    return make_vocab([tokenize(text) for text, _ in train_rows], max_size=30000, min_frequency=2)


def build_generation_vocab(jokes: list[str]) -> dict[str, int]:
    tokens = [tokenize(joke)[:GENERATION_MAX_LENGTH] for joke in jokes]
    vocab = make_vocab(tokens, max_size=12000)
    vocab[BOS] = len(vocab)
    vocab[EOS] = len(vocab)
    return vocab


def clean_embedding_archive(
    source: Path,
    vocabulary_tokens: set[str],
    dimension: int,
    destination: Path,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    with zipfile.ZipFile(source) as archive:
        candidates = [
            item for item in archive.infolist()
            if not item.is_dir() and item.filename.lower().endswith(".txt")
            and "__MACOSX" not in PurePosixPath(item.filename).parts
        ]
        if len(candidates) != 1:
            raise ValueError(f"Expected one vector text file in {source}, found {len(candidates)}.")

        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".tmp")
        vectors: dict[str, np.ndarray] = {}
        stats = {"matched_vectors": 0, "malformed_rows": 0, "duplicate_tokens": 0}
        try:
            with archive.open(candidates[0]) as raw, \
                    io.TextIOWrapper(raw, encoding="utf-8", errors="replace") as stream, \
                    temporary.open("w", encoding="utf-8", newline="\n") as cleaned:
                for line in stream:
                    fields = line.split()
                    if len(fields) != dimension + 1:
                        stats["malformed_rows"] += 1
                        continue
                    token = fields[0].lower()
                    if token not in vocabulary_tokens:
                        continue
                    if token in vectors:
                        stats["duplicate_tokens"] += 1
                        continue
                    try:
                        vector = np.asarray(fields[1:], dtype=np.float32)
                    except ValueError:
                        stats["malformed_rows"] += 1
                        continue
                    if not np.isfinite(vector).all():
                        stats["malformed_rows"] += 1
                        continue
                    vectors[token] = vector
                    cleaned.write(token)
                    cleaned.write(" ")
                    cleaned.write(" ".join(f"{value:.8g}" for value in vector))
                    cleaned.write("\n")
                    stats["matched_vectors"] += 1
            temporary.replace(destination)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    return vectors, stats


def embedding_coverage(vocab: dict[str, int], vectors: dict[str, np.ndarray]) -> dict[str, float | int]:
    words = set(vocab) - {PAD, UNK, BOS, EOS}
    matched = sum(token in vectors for token in words)
    return {
        "vocabulary_words": len(words),
        "matched_words": matched,
        "coverage": matched / len(words) if words else 0.0,
    }


def initialize_embedding(
    embedding: nn.Embedding,
    vocab: dict[str, int],
    vectors: dict[str, np.ndarray] | None,
):
    with torch.no_grad():
        if vectors is not None:
            for token, index in vocab.items():
                vector = vectors.get(token)
                if vector is not None:
                    embedding.weight[index].copy_(torch.from_numpy(vector))
        embedding.weight[0].zero_()


class ClassificationDataset(Dataset):
    def __init__(self, examples: list[tuple[str, int]], vocab: dict[str, int]):
        self.examples = [
            (torch.tensor(encode(tokenize(text), vocab, CLASS_MAX_LENGTH), dtype=torch.long), label)
            for text, label in examples
        ]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int):
        return self.examples[index]


def classification_collate(batch):
    sequences, labels = zip(*batch)
    lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
    return pad_sequence(sequences, batch_first=True, padding_value=0), lengths, torch.tensor(labels)


class TextClassifier(nn.Module):
    def __init__(
        self,
        model_type: str,
        vocab_size: int,
        embedding_dim: int = 64,
        vocab: dict[str, int] | None = None,
        embedding_vectors: dict[str, np.ndarray] | None = None,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        if vocab is not None:
            initialize_embedding(self.embedding, vocab, embedding_vectors)
        recurrent = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}[model_type]
        self.recurrent = recurrent(embedding_dim, 64, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.35)
        self.output = nn.Linear(128, 2)

    def forward(self, tokens, lengths):
        embedded = self.dropout(self.embedding(tokens))
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, state = self.recurrent(packed)
        hidden = state[0] if isinstance(state, tuple) else state
        features = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.output(self.dropout(features))


def classification_metrics(targets: list[int], predictions: list[int]) -> dict[str, float]:
    scores = []
    supports = []
    for label in (0, 1):
        tp = sum(actual == label and predicted == label for actual, predicted in zip(targets, predictions))
        fp = sum(actual != label and predicted == label for actual, predicted in zip(targets, predictions))
        fn = sum(actual == label and predicted != label for actual, predicted in zip(targets, predictions))
        support = sum(actual == label for actual in targets)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        scores.append((precision, recall, f1))
        supports.append(support)
    total = sum(supports)
    weighted = [
        sum(scores[i][metric] * supports[i] for i in range(2)) / total
        for metric in range(3)
    ]
    return {
        "accuracy": sum(a == p for a, p in zip(targets, predictions)) / len(targets),
        "precision_weighted": weighted[0],
        "recall_weighted": weighted[1],
        "f1_weighted": weighted[2],
        "precision_macro": sum(score[0] for score in scores) / 2,
        "recall_macro": sum(score[1] for score in scores) / 2,
        "f1_macro": sum(score[2] for score in scores) / 2,
    }


def evaluate_classifier(model, loader, device, loss_function):
    model.eval()
    targets: list[int] = []
    predictions: list[int] = []
    losses = []
    with torch.no_grad():
        for tokens, lengths, labels in loader:
            tokens, labels = tokens.to(device), labels.to(device)
            logits = model(tokens, lengths)
            losses.append(loss_function(logits, labels).item())
            targets.extend(labels.cpu().tolist())
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
    return float(np.mean(losses)), classification_metrics(targets, predictions)


def train_classifiers(
    train_rows,
    test_rows,
    output: Path,
    epochs: int,
    batch_size: int,
    seed: int,
    device,
    vocab: dict[str, int] | None = None,
    embedding_vectors: dict[str, np.ndarray] | None = None,
    embedding_dim: int = 64,
):
    train_tokens = [tokenize(text) for text, _ in train_rows]
    if vocab is None:
        vocab = make_vocab(train_tokens, max_size=30000, min_frequency=2)
    train_set = ClassificationDataset(train_rows, vocab)
    test_set = ClassificationDataset(test_rows, vocab)
    test_loader = DataLoader(test_set, batch_size=batch_size * 2, shuffle=False, collate_fn=classification_collate)
    results = []
    curves: dict[str, dict[str, list[float]]] = {}
    models_dir = output / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    for model_type in MODEL_TYPES:
        set_seed(seed)
        generator = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(
            train_set, batch_size=batch_size, shuffle=True, generator=generator, collate_fn=classification_collate
        )
        model = TextClassifier(
            model_type, len(vocab), embedding_dim, vocab, embedding_vectors
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_function = nn.CrossEntropyLoss()
        history = {"train_loss": [], "test_loss": [], "test_accuracy": []}
        print(f"Training {model_type} classifier: {len(train_set)} train, {len(test_set)} test, "
              f"vocabulary {len(vocab)}", flush=True)
        for epoch in range(epochs):
            model.train()
            batch_losses = []
            for tokens, lengths, labels in train_loader:
                tokens, labels = tokens.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_function(model(tokens, lengths), labels)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                batch_losses.append(loss.item())
            test_loss, metrics = evaluate_classifier(model, test_loader, device, loss_function)
            history["train_loss"].append(float(np.mean(batch_losses)))
            history["test_loss"].append(test_loss)
            history["test_accuracy"].append(metrics["accuracy"])
            print(f"  epoch {epoch + 1}/{epochs}: train_loss={history['train_loss'][-1]:.4f}, "
                  f"test_accuracy={metrics['accuracy']:.4f}", flush=True)

        results.append({"model": model_type, "epochs": epochs, **metrics})
        curves[model_type] = history
        torch.save(
            {
                "model_type": model_type,
                "vocab": vocab,
                "embedding_dim": embedding_dim,
                "state_dict": model.cpu().state_dict(),
            },
            models_dir / f"classifier_{model_type.lower()}.pt",
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return results, curves, len(vocab)


class JokeDataset(Dataset):
    def __init__(self, jokes: list[str], vocab: dict[str, int]):
        self.examples = []
        for joke in jokes:
            tokens = tokenize(joke)[:GENERATION_MAX_LENGTH]
            sequence = [vocab[BOS]] + [vocab.get(token, vocab[UNK]) for token in tokens] + [vocab[EOS]]
            if len(sequence) >= 2:
                self.examples.append(torch.tensor(sequence, dtype=torch.long))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        sequence = self.examples[index]
        return sequence[:-1], sequence[1:]


def generation_collate(batch):
    inputs, targets = zip(*batch)
    lengths = torch.tensor([len(sequence) for sequence in inputs], dtype=torch.long)
    return (
        pad_sequence(inputs, batch_first=True, padding_value=0),
        pad_sequence(targets, batch_first=True, padding_value=0),
        lengths,
    )


class TextGenerator(nn.Module):
    def __init__(
        self,
        model_type: str,
        vocab_size: int,
        embedding_dim: int = 64,
        vocab: dict[str, int] | None = None,
        embedding_vectors: dict[str, np.ndarray] | None = None,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        if vocab is not None:
            initialize_embedding(self.embedding, vocab, embedding_vectors)
        recurrent = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}[model_type]
        self.recurrent = recurrent(embedding_dim, 128, batch_first=True)
        self.output = nn.Linear(128, vocab_size)

    def forward(self, tokens, lengths):
        embedded = self.embedding(tokens)
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_output, _ = self.recurrent(packed)
        output, _ = pad_packed_sequence(packed_output, batch_first=True, total_length=tokens.shape[1])
        return self.output(output)

    def step(self, token, state=None):
        embedded = self.embedding(token)
        output, state = self.recurrent(embedded, state)
        return self.output(output[:, -1]), state


def detokenize(tokens: list[str]) -> str:
    text = ""
    no_space_before = {".", ",", "!", "?", ":", ";", ")", "]", "}", "%"}
    no_space_after = {"(", "[", "{", '"'}
    for token in tokens:
        if not text or token in no_space_before or text[-1] in no_space_after:
            text += token
        else:
            text += " " + token
    return text


def generate_text(model, prompt: str, vocab: dict[str, int], device, seed: int, max_new_tokens: int = 40):
    prompt_tokens = tokenize(prompt)
    if len(prompt_tokens) != 3:
        raise ValueError(f"Generation prompts must contain exactly three words: {prompt!r}")
    ids = torch.tensor([[vocab.get(token, vocab[UNK]) for token in prompt_tokens]], device=device)
    model.eval()
    with torch.no_grad():
        logits = None
        state = None
        for token in ids[0]:
            logits, state = model.step(token.view(1, 1), state)
        generated = []
        rng = torch.Generator(device=device).manual_seed(seed)
        for _ in range(max_new_tokens):
            logits = logits.squeeze(0) / 0.8
            values, indices = torch.topk(logits, k=min(5, logits.numel()))
            probabilities = torch.softmax(values, dim=0)
            selected = indices[torch.multinomial(probabilities, 1, generator=rng)].item()
            if selected == vocab[EOS] or selected == vocab[PAD]:
                break
            generated.append(selected)
            logits, state = model.step(torch.tensor([[selected]], device=device), state)
    inverse_vocab = {index: token for token, index in vocab.items()}
    return detokenize(prompt_tokens + [inverse_vocab[index] for index in generated])


def overlap_scores(candidate: list[str], reference: list[str]) -> tuple[float, float, float]:
    candidate_counts, reference_counts = Counter(candidate), Counter(reference)
    overlap = sum((candidate_counts & reference_counts).values())
    precision = overlap / sum(candidate_counts.values()) if candidate_counts else 0.0
    recall = overlap / sum(reference_counts.values()) if reference_counts else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def evaluate_generation(model, vocab, jokes, prompts, device, seed):
    records = []
    for index, prompt in enumerate(prompts):
        generated = generate_text(model, prompt, vocab, device, seed + index)
        prompt_tokens = tokenize(prompt)
        continuation = tokenize(generated)[len(prompt_tokens):]
        references = [
            tokenize(joke)[len(prompt_tokens):]
            for joke in jokes
            if tokenize(joke)[:len(prompt_tokens)] == prompt_tokens
        ]
        if not references:
            raise ValueError(f"No dataset example starts with prompt {prompt!r}")
        best = max((overlap_scores(continuation, reference) for reference in references), key=lambda x: x[2])
        exact = any(continuation == reference for reference in references)
        records.append({
            "prompt": prompt,
            "generated": generated,
            "matching_training_references": len(references),
            "continuation_precision": best[0],
            "continuation_recall": best[1],
            "continuation_f1": best[2],
            "exact_continuation_match": exact,
        })
    return records


def train_generators(
    jokes,
    output: Path,
    epochs: int,
    batch_size: int,
    seed: int,
    device,
    vocab: dict[str, int] | None = None,
    embedding_vectors: dict[str, np.ndarray] | None = None,
    embedding_dim: int = 64,
):
    joke_tokens = [tokenize(joke)[:GENERATION_MAX_LENGTH] for joke in jokes]
    if vocab is None:
        vocab = make_vocab(joke_tokens, max_size=12000)
        vocab[BOS] = len(vocab)
        vocab[EOS] = len(vocab)
    dataset = JokeDataset(jokes, vocab)
    prompts = ["what did the", "why did the", "what do you"]
    models_dir = output / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    results = []
    curves: dict[str, list[float]] = {}
    examples = {}
    loss_function = nn.CrossEntropyLoss(ignore_index=vocab[PAD])

    for model_type in MODEL_TYPES:
        set_seed(seed)
        generator = torch.Generator().manual_seed(seed)
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=True, generator=generator, collate_fn=generation_collate
        )
        model = TextGenerator(
            model_type, len(vocab), embedding_dim, vocab, embedding_vectors
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
        losses = []
        print(f"Training {model_type} joke generator: {len(dataset)} jokes, vocabulary {len(vocab)}", flush=True)
        for epoch in range(epochs):
            model.train()
            batch_losses = []
            for inputs, targets, lengths in loader:
                inputs, targets = inputs.to(device), targets.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(inputs, lengths)
                loss = loss_function(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                batch_losses.append(loss.item())
            epoch_loss = float(np.mean(batch_losses))
            losses.append(epoch_loss)
            if epoch == 0 or (epoch + 1) % 20 == 0 or epoch + 1 == epochs:
                print(f"  epoch {epoch + 1}/{epochs}: train_loss={epoch_loss:.4f}", flush=True)

        generated = evaluate_generation(model, vocab, jokes, prompts, device, seed + 100)
        mean_scores = {
            key: float(np.mean([row[key] for row in generated]))
            for key in ("continuation_precision", "continuation_recall", "continuation_f1")
        }
        results.append({
            "model": model_type,
            "epochs": epochs,
            **mean_scores,
            "exact_continuation_matches": sum(row["exact_continuation_match"] for row in generated),
            "evaluated_prompts": len(generated),
        })
        curves[model_type] = losses
        examples[model_type] = generated
        torch.save(
            {
                "model_type": model_type,
                "vocab": vocab,
                "embedding_dim": embedding_dim,
                "state_dict": model.cpu().state_dict(),
            },
            models_dir / f"generator_{model_type.lower()}.pt",
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return results, curves, examples, len(vocab)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_classification_plot(curves, path: Path):
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, history in curves.items():
        axes[0].plot(range(1, len(history["train_loss"]) + 1), history["train_loss"], marker="o", label=name)
        axes[1].plot(range(1, len(history["test_accuracy"]) + 1), history["test_accuracy"], marker="o", label=name)
    axes[0].set(title="Training loss", xlabel="Epoch", ylabel="Cross-entropy loss")
    axes[1].set(title="Test accuracy", xlabel="Epoch", ylabel="Accuracy")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def save_generation_plot(curves, path: Path):
    figure, axis = plt.subplots(figsize=(8, 4.5))
    for name, losses in curves.items():
        axis.plot(range(1, len(losses) + 1), losses, label=name)
    axis.set(title="Joke generation training loss", xlabel="Epoch", ylabel="Token cross-entropy loss")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classification-source", type=Path, required=True,
                        help="Stage 4 ZIP or extracted text_classification folder")
    parser.add_argument("--generation-source", type=Path, required=True,
                        help="Jokes CSV, Stage 4 ZIP, or directory containing text_generation/data")
    parser.add_argument("--embedding-source", type=Path,
                        help="Optional ZIP containing pretrained word vectors")
    parser.add_argument("--embedding-dim", type=int, default=50,
                        help="Vector width in the embedding archive (default: 50)")
    parser.add_argument("--output-dir", type=Path, default=Path("results/stage4"))
    parser.add_argument("--classification-epochs", type=int, default=4)
    parser.add_argument("--generation-epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--generation-batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.classification_epochs < 1 or args.generation_epochs < 1:
        parser.error("epoch counts must be positive")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = args.output_dir
    plots = output / "plots"
    metrics_dir = output / "metrics"
    plots.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}", flush=True)

    classification = load_classification_data(args.classification_source)
    jokes = load_jokes(args.generation_source)
    class_counts = {
        split: {label: sum(target == index for _, target in rows)
                for index, label in enumerate(("negative", "positive"))}
        for split, rows in classification.items()
    }
    class_vocab = None
    generation_vocab = None
    embedding_vectors = None
    embedding_info = None
    embedding_dim = 64
    if args.embedding_source is not None:
        if args.embedding_dim < 1:
            parser.error("--embedding-dim must be positive")
        class_vocab = build_classification_vocab(classification["train"])
        generation_vocab = build_generation_vocab(jokes)
        vocabulary_tokens = (
            set(class_vocab) | set(generation_vocab)
        ) - {PAD, UNK, BOS, EOS}
        embedding_dim = args.embedding_dim
        embedding_vectors, cleaning_stats = clean_embedding_archive(
            args.embedding_source,
            vocabulary_tokens,
            embedding_dim,
            output / "embeddings" / f"glove_{embedding_dim}d_cleaned.txt",
        )
        embedding_info = {
            "source": args.embedding_source.name,
            "dimensions": embedding_dim,
            "trainable": True,
            "cleaning": cleaning_stats,
            "classification_coverage": embedding_coverage(class_vocab, embedding_vectors),
            "generation_coverage": embedding_coverage(generation_vocab, embedding_vectors),
        }
        print(
            f"Cleaned {cleaning_stats['matched_vectors']} matching {embedding_dim}d vectors "
            f"({cleaning_stats['malformed_rows']} malformed rows); "
            f"classification coverage={embedding_info['classification_coverage']['coverage']:.1%}, "
            f"generation coverage={embedding_info['generation_coverage']['coverage']:.1%}",
            flush=True,
        )
    class_results, class_curves, class_vocab_size = train_classifiers(
        classification["train"], classification["test"], output,
        args.classification_epochs, args.batch_size, args.seed, device,
        vocab=class_vocab,
        embedding_vectors=embedding_vectors,
        embedding_dim=embedding_dim,
    )
    class_summary = {
        "dataset": "IMDb movie review sentiment",
        "train_examples": len(classification["train"]),
        "test_examples": len(classification["test"]),
        "class_counts": class_counts,
        "vocabulary_size": class_vocab_size,
        "max_sequence_length": CLASS_MAX_LENGTH,
        "seed": args.seed,
        "results": class_results,
    }
    if embedding_info is not None:
        class_summary["pretrained_embeddings"] = {
            "source": embedding_info["source"],
            "dimensions": embedding_dim,
            "trainable": True,
            "coverage": embedding_info["classification_coverage"],
            "cleaning": embedding_info["cleaning"],
        }
    (metrics_dir / "classification.json").write_text(json.dumps(class_summary, indent=2), encoding="utf-8")
    write_csv(metrics_dir / "classification.csv", class_results)
    (metrics_dir / "classification_curves.json").write_text(json.dumps(class_curves, indent=2), encoding="utf-8")
    save_classification_plot(class_curves, plots / "classification_learning_curves.png")

    generation_results, generation_curves, examples, generation_vocab_size = train_generators(
        jokes, output, args.generation_epochs, args.generation_batch_size, args.seed, device,
        vocab=generation_vocab,
        embedding_vectors=embedding_vectors,
        embedding_dim=embedding_dim,
    )
    generation_summary = {
        "dataset": "instructor-provided joke generation corpus",
        "training_examples": len(jokes),
        "vocabulary_size": generation_vocab_size,
        "seed": args.seed,
        "evaluation": "For each three-word prompt, compare generated continuation to all training jokes with that exact token prefix; report the best token-overlap scores, averaged over prompts.",
        "results": generation_results,
        "examples": examples,
    }
    if embedding_info is not None:
        generation_summary["pretrained_embeddings"] = {
            "source": embedding_info["source"],
            "dimensions": embedding_dim,
            "trainable": True,
            "coverage": embedding_info["generation_coverage"],
            "cleaning": embedding_info["cleaning"],
        }
    (metrics_dir / "generation.json").write_text(json.dumps(generation_summary, indent=2), encoding="utf-8")
    write_csv(metrics_dir / "generation.csv", generation_results)
    (metrics_dir / "generation_curves.json").write_text(json.dumps(generation_curves, indent=2), encoding="utf-8")
    save_generation_plot(generation_curves, plots / "generation_learning_curves.png")
    with (output / "generated_examples.txt").open("w", encoding="utf-8") as stream:
        for model_type, records in examples.items():
            stream.write(f"{model_type}\n")
            for record in records:
                stream.write(f"Prompt: {record['prompt']}\n")
                stream.write(f"Generated: {record['generated']}\n")
                stream.write(
                    "Best matching training continuation: "
                    f"P={record['continuation_precision']:.4f}, "
                    f"R={record['continuation_recall']:.4f}, "
                    f"F1={record['continuation_f1']:.4f}, "
                    f"exact={record['exact_continuation_match']}\n\n"
                )
    print(f"Results, plots, and weights saved to {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
