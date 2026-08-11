"""
================================================================================
ANPR Project -- Step 3: Model
Trains a small CNN character classifier on the simulated-handwriting training
set (data_simulation.py), then evaluates it on two held-out sets:
  1. in-domain (simulated handwriting) -- sanity check the model learned
     *something*
  2. printed-plate domain -- the number that actually matters, since this is
     the domain the deployed system will see

Framework: PyTorch. Standard library per the assignment (nn.Conv2d is
explicitly permitted, "using someone's finished ANPR repo" is not -- this
architecture, training loop, and every line here is written for this project).
================================================================================
ARCHITECTURE (be ready to explain this in the demo Q&A):
  Conv2d(1  -> 16, 3x3, pad=1) -> ReLU -> MaxPool2d(2)   28x28 -> 14x14
  Conv2d(16 -> 32, 3x3, pad=1) -> ReLU -> MaxPool2d(2)   14x14 -> 7x7
  Flatten (32*7*7 = 1568)
  Linear(1568 -> 128) -> ReLU -> Dropout(0.3)
  Linear(128 -> NUM_CLASSES)
  -> 4 weight layers total (2 conv, 2 fc). Small on purpose: our training
  set is 13,200 images, not ImageNet -- a deeper net would overfit faster
  than it would learn, and we're training on a single CPU core.

HYPERPARAMETERS:
  Optimizer: Adam, lr=1e-3 (default, stable choice for a first pass)
  Batch size: 64
  Epochs: 15, with the best-val-accuracy checkpoint kept (simple early
    stopping) rather than trusting the final epoch
  Loss: CrossEntropyLoss (standard for multi-class classification)
  Train/val split: 90/10 stratified split of the simulated-handwriting
    training set (separate from both held-out test sets)
================================================================================
"""

import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

RNG_SEED = 42
torch.manual_seed(RNG_SEED)
np.random.seed(RNG_SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CharDataset(Dataset):
    def __init__(self, X, y):
        # X: (N, 28, 28) float32 in [0,1] -> (N, 1, 28, 28) for Conv2d
        self.X = torch.from_numpy(X).unsqueeze(1).float()
        self.y = torch.from_numpy(y).long()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class CharCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                              # 28 -> 14
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                              # 14 -> 7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def train_model(Xtr, ytr, num_classes, epochs=15, batch_size=64, lr=1e-3):
    Xt, Xv, yt, yv = train_test_split(
        Xtr, ytr, test_size=0.1, random_state=RNG_SEED, stratify=ytr
    )
    train_loader = DataLoader(CharDataset(Xt, yt), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(CharDataset(Xv, yv), batch_size=256, shuffle=False)

    model = CharCNN(num_classes).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_state = None
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(xb)
        train_loss = total_loss / len(train_loader.dataset)

        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(DEVICE)
                out = model(xb)
                preds.extend(out.argmax(1).cpu().numpy())
                trues.extend(yb.numpy())
        val_acc = accuracy_score(trues, preds)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_acc": val_acc})
        print(f"  epoch {epoch:2d}/{epochs} | train_loss={train_loss:.4f} | val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    print(f"Best val accuracy: {best_val_acc:.4f} (checkpoint restored)")
    return model, history, best_val_acc


def evaluate(model, X, y, label=""):
    loader = DataLoader(CharDataset(X, y), batch_size=256, shuffle=False)
    model.eval()
    preds = []
    with torch.no_grad():
        for xb, _ in loader:
            xb = xb.to(DEVICE)
            preds.extend(model(xb).argmax(1).cpu().numpy())
    preds = np.array(preds)
    acc = accuracy_score(y, preds)
    print(f"{label} accuracy: {acc:.4f}")
    return acc, preds


def main():
    print("Loading synthetic dataset...")
    d = np.load("data/synthetic_chars.npz", allow_pickle=True)
    Xtr, ytr = d["Xtr"], d["ytr"]
    Xte_hw, yte_hw = d["Xte_hw"], d["yte_hw"]
    Xte_pr, yte_pr = d["Xte_pr"], d["yte_pr"]
    char_set = list(d["char_set"])
    num_classes = len(char_set)

    print(f"Device: {DEVICE}")
    print(f"Train: {Xtr.shape}, classes: {num_classes}")

    model, history, best_val_acc = train_model(Xtr, ytr, num_classes)

    print("\n--- Evaluation ---")
    hw_acc, hw_preds = evaluate(model, Xte_hw, yte_hw, "In-domain (simulated handwriting) held-out test")
    pr_acc, pr_preds = evaluate(model, Xte_pr, yte_pr, "Printed-plate domain test")
    print(f"\nDomain gap (in-domain - printed): {hw_acc - pr_acc:+.4f}")

    # Confusion analysis on the printed-domain set (the one that matters) --
    # which characters get confused with which, so the segmentation/business
    # sections downstream can talk about specific failure modes rather than
    # a single accuracy number.
    cm = confusion_matrix(yte_pr, pr_preds, labels=range(num_classes))
    per_class_acc = cm.diagonal() / cm.sum(axis=1).clip(min=1)
    worst = np.argsort(per_class_acc)[:8]
    print("\nWorst-performing characters on printed-plate test:")
    confusions = []
    for idx in worst:
        row = cm[idx].copy()
        row[idx] = 0  # exclude the correct-class count
        if row.sum() > 0:
            confused_with = char_set[int(np.argmax(row))]
        else:
            confused_with = "n/a"
        print(f"  '{char_set[idx]}': {per_class_acc[idx]:.2f} accuracy, "
              f"most often mistaken for '{confused_with}'")
        confusions.append({"char": char_set[idx], "accuracy": float(per_class_acc[idx]),
                            "most_confused_with": confused_with})

    torch.save(model.state_dict(), "model_weights.pt")
    with open("model_meta.json", "w") as f:
        json.dump({
            "char_set": char_set,
            "architecture": "CharCNN: Conv(1->16)-Pool-Conv(16->32)-Pool-FC(1568->128)-FC(128->num_classes)",
            "hyperparameters": {"optimizer": "Adam", "lr": 1e-3, "batch_size": 64,
                                 "epochs": 15, "dropout": 0.3},
            "best_val_acc_in_domain": best_val_acc,
            "test_acc_in_domain_handwriting": float(hw_acc),
            "test_acc_printed_plate_domain": float(pr_acc),
            "worst_printed_characters": confusions,
            "history": history,
        }, f, indent=2)
    print("\nSaved model_weights.pt and model_meta.json")


if __name__ == "__main__":
    main()
