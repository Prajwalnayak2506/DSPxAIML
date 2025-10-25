import wfdb
import argparse
from scipy.signal import resample
from collections import Counter, defaultdict
import random
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
import numpy as np
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
torch.backends.cudnn.benchmark = True


# ==============================
# 1. LOAD + PREPROCESS DATA
# ==============================
def load_and_preprocess_data(mitdb_dir, target_fs=100): 
    MITBIH_to_AAMI = {
        'N': ['N', 'L', 'R', 'e', 'j'],
        'S': ['A', 'a', 'J', 'S'],
        'V': ['V', 'E'],
        'F': ['F'],
        'Q': ['/', 'f', 'Q']
    }

    def map_to_AAMI(symbol):
        for cls, symbols in MITBIH_to_AAMI.items():
            if symbol in symbols:
                return cls
        return 'Q'

    all_recordings = [str(i) for i in range(101, 249)]
    paced_removed = ['102', '104', '107', '217']
    recordings = [r for r in all_recordings if r not in paced_removed]

    all_beats, all_labels = [], []

    for rec in recordings:
        record_path = os.path.join(mitdb_dir, rec)
        try:
            record = wfdb.rdrecord(record_path)
            signal = record.p_signal[:, 0]
            fs = record.fs
            annotation = wfdb.rdann(record_path, 'atr')

            num_samples = int(len(signal) * target_fs / fs)
            signal_resampled = resample(signal, num_samples)
            resample_factor = len(signal_resampled) / len(signal)

            for idx, symbol in zip(annotation.sample, annotation.symbol):
                aami_class = map_to_AAMI(symbol)
                r_idx = int(idx * resample_factor)
                pre = int(0.15 * target_fs)
                post = int(0.5 * target_fs)
                start = max(r_idx - pre, 0)
                end = min(r_idx + post, len(signal_resampled))
                segment = signal_resampled[start:end]
                segment = (segment - np.mean(segment)) / (np.std(segment) + 1e-6)
                all_beats.append(segment)
                all_labels.append(aami_class)
        except Exception as e:
            print(f"Error processing {rec}: {e}")

    print("Original class distribution:", Counter(all_labels))

    # --- Augmentation ---
    target_counts = {'N': 45048, 'S': 41705, 'V': 24528, 'F': 24060, 'Q': 600}
    beats_by_class = defaultdict(list)
    for seg, lbl in zip(all_beats, all_labels):
        beats_by_class[lbl].append(seg)

    augmented_beats, augmented_labels = [], []
    for cls, segments in beats_by_class.items():
        current_count = len(segments)
        target_count = target_counts.get(cls, current_count)
        if current_count < target_count:
            while len(segments) < target_count:
                seg = random.choice(segments)
                shift = random.randint(-5, 5)
                seg_shifted = np.roll(seg, shift)
                segments.append(seg_shifted)
        elif current_count > target_count:
            segments = random.sample(segments, target_count)
        augmented_beats.extend(segments)
        augmented_labels.extend([cls] * len(segments))

    print("After augmentation class distribution:", Counter(augmented_labels))

    # --- Convert to tensors ---
    label_map = {'N': 0, 'S': 1, 'V': 2, 'F': 3, 'Q': 4}
    y_int = np.array([label_map[lbl] for lbl in augmented_labels])
    fixed_len = int(0.65 * target_fs)
    X_fixed = np.array([
        np.pad(seg, (0, max(0, fixed_len - len(seg))), mode='constant')[:fixed_len]
        for seg in augmented_beats
    ])
    X_tensor = torch.tensor(X_fixed, dtype=torch.float32).unsqueeze(1)
    y_tensor = torch.tensor(y_int, dtype=torch.long)
    return X_tensor, y_tensor


# ==============================
# 2. SINC CONVOLUTION LAYER
# ==============================
class SincConv1D(nn.Module):
    def __init__(self, out_channels, kernel_size, sample_rate=100):
        super(SincConv1D, self).__init__()
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.sample_rate = sample_rate

        hz = torch.linspace(0, sample_rate / 2, out_channels + 1)
        self.freqs = hz  # Fixed frequencies for now

        n = torch.linspace(0, kernel_size - 1, steps=kernel_size)
        self.window = 0.54 - 0.46 * torch.cos(2 * torch.pi * n / (kernel_size - 1))

    def forward(self, x):
        device = x.device
        t = torch.linspace(-(self.kernel_size // 2), self.kernel_size // 2, self.kernel_size).to(device)
        filters = []
        for i in range(self.out_channels):
            f1 = self.freqs[i]
            f2 = self.freqs[i + 1]
            band = (torch.sin(2 * torch.pi * f2 * t / self.sample_rate) -
                    torch.sin(2 * torch.pi * f1 * t / self.sample_rate)) / (t + 1e-6)
            band *= self.window.to(device)
            filters.append(band)
        filters = torch.stack(filters).unsqueeze(1)
        return F.conv1d(x, filters, stride=1, padding=self.kernel_size // 2)


# ==============================
# 3. CNN MODEL
# ==============================
class ECGClassifier(nn.Module):
    def __init__(self, use_sinc=False):
        super(ECGClassifier, self).__init__()
        self.use_sinc = use_sinc
        self.layer1_conv = SincConv1D(8, 11) if use_sinc else nn.Conv1d(1, 8, 11)
        self.layer1_pool = nn.MaxPool1d(2, 2)
        self.layer2_conv = nn.Conv1d(8, 16, 5)
        self.layer2_pool = nn.MaxPool1d(2, 2)
        self.layer3_conv = nn.Conv1d(16, 32, 3)
        self.layer3_pool = nn.MaxPool1d(2, 2)
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(32, 5)

    def forward(self, x):
        x = F.elu(self.layer1_conv(x))
        x = self.layer1_pool(x)
        x = F.elu(self.layer2_conv(x))
        x = self.layer2_pool(x)
        x = F.elu(self.layer3_conv(x))
        x = self.layer3_pool(x)
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


# ==============================
# 4. LOSS FUNCTION
# ==============================
# def get_weighted_loss(y):
#     class_counts = torch.bincount(y, minlength=5)
#     max_count = class_counts.max()
#     weights = max_count / (class_counts.float() + 1e-6)
#     return nn.CrossEntropyLoss(weight=weights)
def get_weighted_loss(y, device):
    class_counts = torch.bincount(y, minlength=5)
    max_count = class_counts.max()
    weights = max_count / (class_counts.float() + 1e-6)
    return nn.CrossEntropyLoss(weight=weights.to(device))

# ==============================
# 5. TRAINING LOOP
# ==============================
def train(model, device, train_loader, val_loader, args):
    model.to(device)
    criterion = get_weighted_loss(train_loader.dataset.tensors[1],device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=args.patience_lr, min_lr=1e-6
    )

    best_val_loss = float('inf')
    epochs_no_improve = 0

    for epoch in range(args.epochs):
        model.train()
        total_loss, correct = 0, 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            output = model(batch_x)
            loss = criterion(output, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            correct += (output.argmax(1) == batch_y).sum().item()

        train_acc = correct / len(train_loader.dataset)

        # Validation
        model.eval()
        val_loss = 0
        all_preds, all_targets = [], []
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                output = model(batch_x)
                val_loss += criterion(output, batch_y).item()
                preds = output.argmax(1)
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(batch_y.cpu().numpy())

        val_loss /= len(val_loader)
        val_f1 = f1_score(all_targets, all_preds, average='macro')
        scheduler.step(val_loss)

        print(f"Epoch {epoch+1:03d} | Train Acc: {train_acc:.2%} | Val Loss: {val_loss:.4f} | Val F1: {val_f1:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), f"best_model_fold.pt")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience_es:
                print("Early stopping triggered.")
                break


# ==============================
# 6. MAIN
# ==============================
def get_args():
    parser = argparse.ArgumentParser(description="Train ECG Beat Classifier")
    parser.add_argument("--use_sinc", action="store_true", help="Use SincConv1D in Layer-1")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--patience_es", type=int, default=10)
    parser.add_argument("--patience_lr", type=int, default=5)
    parser.add_argument("--mitdb_dir", type=str, default="data", help="Path to MIT-BIH Arrhythmia Database")
    parser.add_argument("--batch_size", type=int, default=32)
    return parser.parse_args()


if __name__ == "__main__":
    args = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_tensor, y_tensor = load_and_preprocess_data(args.mitdb_dir, target_fs=100)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_tensor, y_tensor)):
        print(f"\n========== Fold {fold+1} ==========")
        train_ds = TensorDataset(X_tensor[train_idx], y_tensor[train_idx])
        val_ds = TensorDataset(X_tensor[val_idx], y_tensor[val_idx])
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size)

        model = ECGClassifier(use_sinc=args.use_sinc)
        train(model, device, train_loader, val_loader, args)

    print("\n✅ Training complete for all folds.")
