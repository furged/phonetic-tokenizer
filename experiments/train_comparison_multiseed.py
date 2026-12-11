import csv
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer

from model.nanogpt import GPT, GPTConfig


# ============================================================
# CONFIGURATION
# ============================================================

SEED = int(os.getenv("SEED", "42"))
RUN_TAG = os.getenv("RUN_TAG", "100k_final_epitran")

DATA = Path("data/processed")
RESULTS = Path("results")

TOKENIZER_DIR = RESULTS / "tokenizers"
CHECKPOINT_DIR = RESULTS / "checkpoints"
LOG_DIR = RESULTS / "logs"
METRICS_DIR = RESULTS / "metrics"

# Original frozen Roman splits are the common source corpus.
REPRESENTATIONS = {
    "roman": {
        "train": DATA / "split_train_100k.txt",
        "test": DATA / "split_test_100k.txt",
    },
    "devanagari": {
        "train": DATA / "split_train_100k_devanagari_final.txt",
        "test": DATA / "split_test_100k_devanagari_final.txt",
    },
    "phonetic": {
        "train": DATA / "split_train_100k_phonetic_final.txt",
        "test": DATA / "split_test_100k_phonetic_final.txt",
    },
}

ROMAN_TEST = DATA / "split_test_100k.txt"

VOCAB_SIZE = 2000
MAX_SEQ_LENGTH = 256
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 3e-4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# TOKENIZER
# ============================================================

def train_tokenizer(train_path, save_path):
    tokenizer = Tokenizer(BPE(unk_token="<UNK>"))

    trainer = BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=["<PAD>", "<UNK>", "<BOS>", "<EOS>"],
    )

    tokenizer.train([str(train_path)], trainer)
    tokenizer.save(str(save_path))

    print(f"Tokenizer saved: {save_path}")
    print(f"Vocabulary size: {tokenizer.get_vocab_size()}")

    return tokenizer


# ============================================================
# DATASET
# ============================================================

def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\r\n") for line in f]


def make_windows(lines, tokenizer):
    pad_id = tokenizer.token_to_id("<PAD>")

    if pad_id is None:
        raise ValueError("Tokenizer does not contain <PAD>.")

    windows = []

    for sentence in lines:
        ids = tokenizer.encode(sentence).ids

        # Keep windows within individual sentences.
        for start in range(0, len(ids) - 1, MAX_SEQ_LENGTH):
            chunk = ids[start:start + MAX_SEQ_LENGTH + 1]

            if len(chunk) < 2:
                continue

            x = chunk[:-1]
            y = chunk[1:]

            x = x + [pad_id] * (MAX_SEQ_LENGTH - len(x))
            y = y + [-100] * (MAX_SEQ_LENGTH - len(y))

            windows.append((x, y))

    return windows


class WindowDataset(Dataset):
    def __init__(self, windows):
        self.windows = windows

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        x, y = self.windows[index]
        return (
            torch.tensor(x, dtype=torch.long),
            torch.tensor(y, dtype=torch.long),
        )


# ============================================================
# MODEL
# ============================================================

def create_model(vocab_size):
    config = GPTConfig()

    config.vocab_size = vocab_size
    config.max_seq_length = MAX_SEQ_LENGTH
    config.n_layers = 4
    config.n_heads = 4
    config.n_embed = 128
    config.dropout = 0.1
    config.learning_rate = LEARNING_RATE
    config.batch_size = BATCH_SIZE
    config.num_epochs = EPOCHS
    config.device = DEVICE

    model = GPT(config).to(DEVICE)
    return model, config


# ============================================================
# EVALUATION
# ============================================================

@torch.no_grad()
def evaluate(model, tokenizer, test_lines, original_roman_lines):
    model.eval()

    total_loss_nats = 0.0
    total_tokens = 0

    for sentence in test_lines:
        ids = tokenizer.encode(sentence).ids

        # Non-overlapping windows; no padding is added during evaluation.
        for start in range(0, len(ids) - 1, MAX_SEQ_LENGTH):
            chunk = ids[start:start + MAX_SEQ_LENGTH + 1]

            if len(chunk) < 2:
                continue

            x = torch.tensor(
                [chunk[:-1]], dtype=torch.long, device=DEVICE
            )
            y = torch.tensor(
                chunk[1:], dtype=torch.long, device=DEVICE
            )

            logits, _ = model(x)

            loss_nats = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y,
                reduction="sum",
            )

            total_loss_nats += loss_nats.item()
            total_tokens += y.numel()

    # Identical original Roman validation-character denominator for all models.
    original_chars = sum(len(line) for line in original_roman_lines)

    if original_chars == 0 or total_tokens == 0:
        raise ValueError(
            "Validation has zero original characters or zero scored tokens."
        )

    total_bits = total_loss_nats / math.log(2)
    bits_per_token = total_bits / total_tokens
    bits_per_original_char = total_bits / original_chars

    model.train()

    return (
        bits_per_token,
        bits_per_original_char,
        total_loss_nats,
        total_tokens,
        original_chars,
    )


# ============================================================
# TRAINING
# ============================================================

def train_representation(name, paths, roman_test_lines):
    print("\n" + "=" * 60)
    print(f"TRAINING: {name.upper()}")
    print("=" * 60)

    set_seed(SEED)

    tokenizer_path = TOKENIZER_DIR / f"tokenizer_{name}_{RUN_TAG}.json"
    checkpoint_path = CHECKPOINT_DIR / f"ckpt_{name}_{RUN_TAG}.pt"
    log_path = LOG_DIR / f"train_{name}_{RUN_TAG}.log"
    batch_csv_path = METRICS_DIR / f"batch_loss_{name}_{RUN_TAG}.csv"
    epoch_csv_path = METRICS_DIR / f"epoch_metrics_{name}_{RUN_TAG}.csv"

    train_lines = read_lines(paths["train"])
    test_lines = read_lines(paths["test"])

    if len(train_lines) != 90000:
        raise ValueError(
            f"{name}: expected 90000 training lines, found {len(train_lines)}."
        )

    if len(test_lines) != len(roman_test_lines):
        raise ValueError(
            f"{name}: test lines do not align with Roman test lines."
        )

    tokenizer = train_tokenizer(paths["train"], tokenizer_path)
    train_windows = make_windows(train_lines, tokenizer)

    if not train_windows:
        raise ValueError(f"{name}: no training windows generated.")

    dataset = WindowDataset(train_windows)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    model, config = create_model(tokenizer.get_vocab_size())
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print(f"Device: {DEVICE}")
    print(f"Training sentences: {len(train_lines)}")
    print(f"Training windows: {len(train_windows)}")
    print(f"Test sentences: {len(test_lines)}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    epoch_rows = []
    global_step = 0

    with open(log_path, "w", encoding="utf-8") as log, \
         open(batch_csv_path, "w", newline="", encoding="utf-8") as batch_file:

        batch_writer = csv.DictWriter(
            batch_file,
            fieldnames=[
                "representation", "epoch", "batch", "global_step", "loss"
            ],
        )
        batch_writer.writeheader()

        log.write(f"Representation: {name}\n")
        log.write(f"Run: {RUN_TAG}\n")
        log.write(f"Seed: {SEED}\n")
        log.write(f"Device: {DEVICE}\n")
        log.write(f"Training sentences: {len(train_lines)}\n")
        log.write(f"Test sentences: {len(test_lines)}\n")
        log.write(f"Training windows: {len(train_windows)}\n")
        log.write(f"Vocabulary: {tokenizer.get_vocab_size()}\n")

        for epoch in range(EPOCHS):
            model.train()
            epoch_loss = 0.0
            batches = 0

            for batch_idx, (x, y) in enumerate(loader, start=1):
                x = x.to(DEVICE, non_blocking=True)
                y = y.to(DEVICE, non_blocking=True)

                _, loss = model(x, y)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                global_step += 1
                loss_value = loss.item()
                epoch_loss += loss_value
                batches += 1

                batch_writer.writerow({
                    "representation": name,
                    "epoch": epoch + 1,
                    "batch": batch_idx,
                    "global_step": global_step,
                    "loss": loss_value,
                })
                batch_file.flush()

                if batch_idx % 100 == 0:
                    message = (
                        f"{name} | Epoch {epoch + 1}/{EPOCHS} "
                        f"| Batch {batch_idx}/{len(loader)} "
                        f"| Loss: {loss_value:.6f}"
                    )
                    print(message)
                    log.write(message + "\n")
                    log.flush()

            average_loss = epoch_loss / max(batches, 1)

            row = {
                "representation": name,
                "epoch": epoch + 1,
                "train_loss": average_loss,
                "bits_per_token": "",
                "bits_per_original_char": "",
                "test_cross_entropy_nats": "",
                "test_tokens_scored": "",
                "original_roman_test_characters": "",
            }
            epoch_rows.append(row)

            with open(
                epoch_csv_path, "w", newline="", encoding="utf-8"
            ) as f:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                writer.writeheader()
                writer.writerows(epoch_rows)

            message = (
                f"{name} | Epoch {epoch + 1}/{EPOCHS} "
                f"| Average train loss: {average_loss:.6f}"
            )
            print(message)
            log.write(message + "\n")
            log.flush()

        (
            bits_per_token,
            bits_per_original_char,
            total_loss_nats,
            total_tokens,
            original_chars,
        ) = evaluate(model, tokenizer, test_lines, roman_test_lines)

        epoch_rows[-1].update({
            "bits_per_token": bits_per_token,
            "bits_per_original_char": bits_per_original_char,
            "test_cross_entropy_nats": total_loss_nats,
            "test_tokens_scored": total_tokens,
            "original_roman_test_characters": original_chars,
        })

        with open(
            epoch_csv_path, "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(
                f, fieldnames=list(epoch_rows[0].keys())
            )
            writer.writeheader()
            writer.writerows(epoch_rows)

        metadata = {
            "representation": name,
            "run_tag": RUN_TAG,
            "seed": SEED,
            "vocab_size": tokenizer.get_vocab_size(),
            "max_seq_length": MAX_SEQ_LENGTH,
            "n_layers": 4,
            "n_heads": 4,
            "n_embed": 128,
            "dropout": 0.1,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "epochs": EPOCHS,
            "train_path": str(paths["train"]),
            "test_path": str(paths["test"]),
            "metric_denominators": {
                "bits_per_token": "representation-specific validation tokens",
                "bits_per_original_char": "original Roman validation characters",
            },
            "original_roman_test_characters": original_chars,
            "test_tokens_scored": total_tokens,
            "test_cross_entropy_nats": total_loss_nats,
            "bits_per_token": bits_per_token,
            "bits_per_original_char": bits_per_original_char,
        }

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "metadata": metadata,
            },
            checkpoint_path,
        )

        log.write(f"\nFinal bits per token: {bits_per_token:.6f}\n")
        log.write(
            "Final bits per original character: "
            f"{bits_per_original_char:.6f}\n"
        )
        log.write(f"Original Roman characters: {original_chars}\n")
        log.write(f"Test tokens scored: {total_tokens}\n")
        log.write("Training completed.\n")

    print(f"\n{name.upper()} bits/token: {bits_per_token:.6f}")
    print(
        f"{name.upper()} bits/original character: "
        f"{bits_per_original_char:.6f}"
    )
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Batch metrics: {batch_csv_path}")
    print(f"Epoch metrics: {epoch_csv_path}")
    print(f"Log: {log_path}")

    del model, optimizer, loader, dataset

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return metadata


# ============================================================
# MAIN
# ============================================================

def main():
    for folder in [
        TOKENIZER_DIR, CHECKPOINT_DIR, LOG_DIR, METRICS_DIR
    ]:
        folder.mkdir(parents=True, exist_ok=True)

    required_paths = [ROMAN_TEST]
    for paths in REPRESENTATIONS.values():
        required_paths.extend([paths["train"], paths["test"]])

    missing = [str(path) for path in required_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required corpus files:\n" + "\n".join(missing)
        )

    roman_test_lines = read_lines(ROMAN_TEST)

    for name, paths in REPRESENTATIONS.items():
        test_lines = read_lines(paths["test"])
        if len(test_lines) != len(roman_test_lines):
            raise ValueError(
                f"{name}: {len(test_lines)} test lines, "
                f"but Roman has {len(roman_test_lines)}."
            )

    results = []

    for name, paths in REPRESENTATIONS.items():
        result = train_representation(name, paths, roman_test_lines)
        results.append(result)

        summary_json = RESULTS / f"comparison_{RUN_TAG}.json"
        with open(summary_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        summary_csv = RESULTS / f"comparison_{RUN_TAG}.csv"
        fields = [
            "representation",
            "bits_per_token",
            "bits_per_original_char",
            "test_cross_entropy_nats",
            "test_tokens_scored",
            "original_roman_test_characters",
            "vocab_size",
            "epochs",
            "seed",
        ]

        with open(
            summary_csv, "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for item in results:
                writer.writerow({
                    key: item.get(key, "") for key in fields
                })

    print("\n" + "=" * 60)
    print("COMPARISON COMPLETE")
    print("=" * 60)

    for result in results:
        print(
            f"{result['representation']:12s} "
            f"Bits/token: {result['bits_per_token']:.6f} | "
            f"Bits/original char: "
            f"{result['bits_per_original_char']:.6f}"
        )

    print(f"\nResults saved in: {RESULTS}")


if __name__ == "__main__":
    main()
