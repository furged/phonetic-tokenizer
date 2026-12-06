
"""Training script for nanoGPT with phonetic or BPE tokenizers.
Logs train/validation loss, epoch time, checkpoints and BPC.
Resumable training.
"""

import sys
import math
import random
import csv
import time

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torch.utils.data import Dataset, DataLoader
from pathlib import Path

sys.path.insert(0, '.')

from model.nanogpt import GPT, GPTConfig
from tokenizer.phonetic_g2p import (
    build_phonetic_bpe, PhoneticBPE, PhoneticTokenizer
)
from baselines.bpe_tokenizer import BPETokenizer


SEED = 42
TEST_FRAC = 0.1
VAL_FRAC = 0.1

FULL_PATH = 'data/processed/train_100k.txt'
TRAIN_PATH = 'data/processed/split_train_100k.txt'
TEST_PATH = 'data/processed/split_test_100k.txt'

ACTUAL_TRAIN_PATH = 'data/processed/actual_train_100k.txt'
VAL_PATH = 'data/processed/validation_100k.txt'

MAX_SAMPLES = None


# --------------------------------------------------
# 1. DATA SPLITTING
# --------------------------------------------------

def make_split(corpus_path, train_path, test_path):
    with open(corpus_path, encoding='utf-8') as f:
        sentences = [l.strip() for l in f if l.strip()]

    idx = list(range(len(sentences)))
    random.Random(SEED).shuffle(idx)

    n_test = int(len(sentences) * TEST_FRAC)
    test_idx = set(idx[:n_test])

    train = [s for i, s in enumerate(sentences) if i not in test_idx]
    test = [s for i, s in enumerate(sentences) if i in test_idx]

    Path(train_path).parent.mkdir(parents=True, exist_ok=True)

    with open(train_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(train) + '\n')

    with open(test_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(test) + '\n')

    print(f"Split: {len(train)} train, {len(test)} test")


def make_validation_split():
    with open(TRAIN_PATH, encoding='utf-8') as f:
        sentences = [l.strip() for l in f if l.strip()]

    idx = list(range(len(sentences)))
    random.Random(SEED).shuffle(idx)

    n_val = int(len(sentences) * VAL_FRAC)
    val_idx = set(idx[:n_val])

    train = [s for i, s in enumerate(sentences) if i not in val_idx]
    val = [s for i, s in enumerate(sentences) if i in val_idx]

    with open(ACTUAL_TRAIN_PATH, 'w', encoding='utf-8') as f:
        f.write('\n'.join(train) + '\n')

    with open(VAL_PATH, 'w', encoding='utf-8') as f:
        f.write('\n'.join(val) + '\n')

    print(f"Final split: {len(train)} train, {len(val)} validation")


# --------------------------------------------------
# 2. DATASET
# --------------------------------------------------

def encode_ids(tokenizer, sent):
    enc = tokenizer.encode(sent)
    return enc if isinstance(enc, list) else enc.ids


class HinglishDataset(Dataset):

    def __init__(self, corpus_path, tokenizer,
                 max_seq_length=256, max_samples=None):

        self.max_seq_length = max_seq_length

        with open(corpus_path, encoding='utf-8') as f:
            sentences = [l.strip() for l in f if l.strip()]

        if max_samples:
            sentences = sentences[:max_samples]

        self.token_ids = []

        for sent in sentences:
            self.token_ids.extend(encode_ids(tokenizer, sent))

        self.sequences = []

        for i in range(len(self.token_ids) - max_seq_length):
            seq = self.token_ids[i:i + max_seq_length]
            target = self.token_ids[i + 1:i + max_seq_length + 1]
            self.sequences.append((seq, target))

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq, target = self.sequences[idx]

        return (
            torch.tensor(seq, dtype=torch.long),
            torch.tensor(target, dtype=torch.long)
        )


# --------------------------------------------------
# 3. CHECKPOINTS
# --------------------------------------------------

def save_checkpoint(path, model, optimizer, epoch, extra):

    torch.save({
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'epoch': epoch,
        'extra': extra
    }, path)


def load_checkpoint(path, model, optimizer, device):

    ckpt = torch.load(path, map_location=device)

    model.load_state_dict(ckpt['model'])
    optimizer.load_state_dict(ckpt['optimizer'])

    return ckpt


# --------------------------------------------------
# 4. VALIDATION LOSS
# --------------------------------------------------

@torch.no_grad()
def evaluate_loss(model, dataloader, device):

    model.eval()

    total_loss = 0.0
    total_batches = 0

    for x, y in dataloader:

        x = x.to(device)
        y = y.to(device)

        _, loss = model(x, y)

        total_loss += loss.item()
        total_batches += 1

    avg_loss = total_loss / max(total_batches, 1)

    model.train()

    return avg_loss


# --------------------------------------------------
# 5. CSV TRAINING LOGS
# --------------------------------------------------

def save_training_log(history, path):

    with open(path, 'w', newline='', encoding='utf-8') as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                'epoch',
                'train_loss',
                'val_loss',
                'epoch_time',
                'learning_rate'
            ]
        )

        writer.writeheader()
        writer.writerows(history)


def load_training_log(path):

    if not path.exists():
        return []

    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


# --------------------------------------------------
# 6. GENERATE LOSS GRAPHS
# --------------------------------------------------

def generate_graphs(history, tokenizer_name):

    if not history:
        return

    epochs = [int(x['epoch']) for x in history]
    train_loss = [float(x['train_loss']) for x in history]
    val_loss = [float(x['val_loss']) for x in history]

    output = Path('results/graphs')
    output.mkdir(parents=True, exist_ok=True)

    # Combined graph
    plt.figure(figsize=(9, 5))

    plt.plot(epochs, train_loss, marker='o', label='Training Loss')
    plt.plot(epochs, val_loss, marker='o', label='Validation Loss')

    plt.xlabel('Epoch')
    plt.ylabel('Loss (nats/token)')
    plt.title(f'{tokenizer_name.upper()} - Training vs Validation Loss')

    plt.xticks(epochs)
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig(output / f'{tokenizer_name}_loss_comparison.png', dpi=300)
    plt.close()

    # Training loss only
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_loss, marker='o')
    plt.xlabel('Epoch')
    plt.ylabel('Training Loss (nats/token)')
    plt.title(f'{tokenizer_name.upper()} - Training Loss')
    plt.xticks(epochs)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output / f'{tokenizer_name}_train_loss.png', dpi=300)
    plt.close()

    # Validation loss only
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, val_loss, marker='o')
    plt.xlabel('Epoch')
    plt.ylabel('Validation Loss (nats/token)')
    plt.title(f'{tokenizer_name.upper()} - Validation Loss')
    plt.xticks(epochs)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output / f'{tokenizer_name}_val_loss.png', dpi=300)
    plt.close()

    print(f"Loss graphs saved in {output}/")


# --------------------------------------------------
# 7. TEST BITS PER CHARACTER
# --------------------------------------------------

@torch.no_grad()
def compute_bpc(model, tokenizer, test_path, config):

    model.eval()

    device = config.device

    with open(test_path, encoding='utf-8') as f:
        sentences = [l.strip() for l in f if l.strip()]

    total_chars = sum(len(s) for s in sentences)

    ids = []

    for s in sentences:
        ids.extend(encode_ids(tokenizer, s))

    L = config.max_seq_length

    total_nats = 0.0
    n_scored = 0

    for start in range(0, len(ids) - 1, L):

        chunk = ids[start:start + L + 1]

        if len(chunk) < 2:
            break

        x = torch.tensor(
            chunk[:-1], dtype=torch.long, device=device
        ).unsqueeze(0)

        y = torch.tensor(
            chunk[1:], dtype=torch.long, device=device
        ).unsqueeze(0)

        logits, _ = model(x)

        loss_sum = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
            reduction='sum'
        )

        total_nats += loss_sum.item()
        n_scored += y.numel()

    bits = total_nats / math.log(2)
    bpc = bits / max(total_chars, 1)

    model.train()

    return bpc, n_scored, total_chars


# --------------------------------------------------
# 8. MAIN TRAINING FUNCTION
# --------------------------------------------------

def train_model(tokenizer_name):

    print(f"\n{'=' * 60}")
    print(f"Training {tokenizer_name.upper()} tokenizer")
    print(f"{'=' * 60}")

    config = GPTConfig()
    device = config.device

    print(f"Device: {device}")

    # Tokenizer
    tok_path = Path(f'results/tokenizer_{tokenizer_name}_100k.json')

    if tokenizer_name == 'phonetic':

        if tok_path.exists():

            from tokenizers import Tokenizer

            tokenizer = PhoneticBPE(
                Tokenizer.from_file(str(tok_path)),
                PhoneticTokenizer()
            )

            print("Loaded saved phonetic tokenizer")

        else:

            print("Building phonetic tokenizer...")

            tokenizer = build_phonetic_bpe(
                ACTUAL_TRAIN_PATH,
                vocab_size=2000
            )

            tokenizer.tok.save(str(tok_path))

        config.vocab_size = tokenizer.get_vocab_size()

    else:

        if tok_path.exists():

            from tokenizers import Tokenizer

            tokenizer = BPETokenizer(vocab_size=2000)
            tokenizer.tokenizer = Tokenizer.from_file(str(tok_path))

            print("Loaded saved BPE tokenizer")

        else:

            print("Building BPE tokenizer...")

            tokenizer = BPETokenizer(vocab_size=2000)
            tokenizer.train(ACTUAL_TRAIN_PATH)
            tokenizer.tokenizer.save(str(tok_path))

        config.vocab_size = tokenizer.vocab_size()

    print(f"Vocabulary size: {config.vocab_size}")

    # Datasets
    train_dataset = HinglishDataset(
        ACTUAL_TRAIN_PATH,
        tokenizer,
        config.max_seq_length,
        MAX_SAMPLES
    )

    val_dataset = HinglishDataset(
        VAL_PATH,
        tokenizer,
        config.max_seq_length,
        MAX_SAMPLES
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False
    )

    print(f"Training sequences: {len(train_dataset)}")
    print(f"Validation sequences: {len(val_dataset)}")

    # Model
    model = GPT(config).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate
    )

    print(
        f"Total parameters: "
        f"{sum(p.numel() for p in model.parameters()):,}"
    )

    # Checkpoint and log paths
    ckpt_path = Path(f'results/ckpt_{tokenizer_name}_100K.pt')

    log_path = Path(
        f'results/tables/training_log_{tokenizer_name}_100k.csv'
    )

    log_path.parent.mkdir(parents=True, exist_ok=True)

    start_epoch = 0

    # Resume
    if ckpt_path.exists():

        ckpt = load_checkpoint(
            ckpt_path, model, optimizer, device
        )

        start_epoch = ckpt['epoch'] + 1

        print(f"Resuming from epoch {start_epoch + 1}")

    history = load_training_log(log_path)

    if not history and ckpt_path.exists():
        history = ckpt.get('extra', {}).get('history', [])

    # Training loop
    for epoch in range(start_epoch, config.num_epochs):

        epoch_start = time.perf_counter()

        model.train()

        epoch_loss = 0.0

        for batch_idx, (x, y) in enumerate(train_loader):

            x = x.to(device)
            y = y.to(device)

            _, loss = model(x, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

            if (batch_idx + 1) % 10 == 0:

                print(
                    f"Epoch {epoch + 1}/{config.num_epochs} | "
                    f"Batch {batch_idx + 1}/{len(train_loader)} | "
                    f"Loss: {epoch_loss / (batch_idx + 1):.4f}"
                )

        avg_train_loss = epoch_loss / max(len(train_loader), 1)

        # Validation
        avg_val_loss = evaluate_loss(
            model, val_loader, device
        )

        epoch_time = time.perf_counter() - epoch_start

        current_lr = optimizer.param_groups[0]['lr']

        print(f"\nEpoch {epoch + 1} completed")
        print(f"Training Loss:   {avg_train_loss:.4f}")
        print(f"Validation Loss: {avg_val_loss:.4f}")
        print(f"Epoch Time:      {epoch_time:.2f} seconds")
        print(f"Learning Rate:   {current_lr}")
        
        # Record epoch
        history.append({
            'epoch': epoch + 1,
            'train_loss': f'{avg_train_loss:.6f}',
            'val_loss': f'{avg_val_loss:.6f}',
            'epoch_time': f'{epoch_time:.2f}',
            'learning_rate': f'{current_lr:.8f}'
        })

        # Save logs after every epoch
        save_training_log(history, log_path)

        print(f"Training log saved: {log_path}")

        # Save checkpoint
        save_checkpoint(
            ckpt_path,
            model,
            optimizer,
            epoch,
            {'loss': avg_train_loss, 'history': history}
        )

        print(f"Checkpoint saved after epoch {epoch + 1}\n")

        # Update graphs after every epoch
        generate_graphs(history, tokenizer_name)

    # Save final model
    torch.save(
        model.state_dict(),
        f'results/model_{tokenizer_name}_100k_final.pt'
    )

    # Final test evaluation
    bpc, n_scored, total_chars = compute_bpc(
        model, tokenizer, TEST_PATH, config
    )

    print(f"\nTest: {n_scored} tokens over {total_chars} characters")
    print(f"BITS PER CHARACTER ({tokenizer_name}): {bpc:.4f}")

    return bpc


# --------------------------------------------------
# 9. RUN
# --------------------------------------------------

if __name__ == '__main__':

    Path('results/tables').mkdir(parents=True, exist_ok=True)
    Path('results/graphs').mkdir(parents=True, exist_ok=True)
    Path('results').mkdir(parents=True, exist_ok=True)

    make_split(FULL_PATH, TRAIN_PATH, TEST_PATH)
    make_validation_split()

    names = sys.argv[1:] or ['bpe', 'phonetic']

    for name in names:

        bpc = train_model(name)

        with open(
            'results/tables/bpc_100k.csv',
            'a',
            encoding='utf-8'
        ) as f:

            f.write(f'{name},{bpc:.4f}\n')
