"""Dataset e treino da t1 (Brevitas). Usado por 0_prepare_dataset, 1_train_t1_brevitas e 2_synth_t1."""

import copy
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

IMG_SIZE = 28
PAD_SIZE = 32
NUM_BANDS = 4
CLASSES = ["building", "barren_land", "trees", "grassland", "road", "water"]  # ordem do y_*_sat6.csv

DATA_DIR = "./dataset"
SPLITS = ("train", "test")


# ---------------------------------------------------------------- dataset

def load_sat6_csv(x_path, y_path, n_samples=None, chunksize=20000):
    """Lê o CSV da SAT-6 (cada linha = 28x28x4 uint8, HWC achatado) em blocos, já como uint8.

    Retorna X (N, 28, 28, 4) uint8 e y (N,) uint8 com o índice da classe.
    """
    print(f"Lendo {x_path} ...")
    blocos = pd.read_csv(x_path, header=None, nrows=n_samples, dtype=np.uint8, chunksize=chunksize)
    X = np.concatenate([b.values for b in blocos])
    print(f"Lendo {y_path} ...")
    y = pd.read_csv(y_path, header=None, nrows=n_samples, dtype=np.uint8).values

    X = X.reshape(-1, IMG_SIZE, IMG_SIZE, NUM_BANDS)
    y = y.argmax(axis=1).astype(np.uint8)  # one-hot -> índice
    return X, y


def pad_to_32x32(X):
    """Zero-padding de 2 pixels em cada borda: (N, 28, 28, C) -> (N, 32, 32, C)."""
    pad = (PAD_SIZE - IMG_SIZE) // 2
    return np.pad(X, ((0, 0), (pad, pad), (pad, pad), (0, 0)), mode="constant", constant_values=0)


def to_nchw(X):
    """(N, H, W, C) -> (N, C, H, W), layout do PyTorch."""
    return np.ascontiguousarray(X.transpose(0, 3, 1, 2))


def npy_paths(split, data_dir=DATA_DIR):
    return os.path.join(data_dir, f"X_{split}_nchw.npy"), os.path.join(data_dir, f"y_{split}.npy")


def save_split(X, y, split, data_dir=DATA_DIR):
    x_path, y_path = npy_paths(split, data_dir)
    np.save(x_path, X)
    np.save(y_path, y)
    print(f"  {x_path}  {X.shape} {X.dtype}\n  {y_path}  {y.shape} {y.dtype}")


def load_split(split, data_dir=DATA_DIR, mmap=False):
    """X (N, 4, 32, 32) uint8 e y (N,) uint8."""
    x_path, y_path = npy_paths(split, data_dir)
    print(f"Lendo {x_path} ...")
    return np.load(x_path, mmap_mode="r" if mmap else None), np.load(y_path)


def prepare_input(X_uint8):
    """uint8 0..255 -> float x/256 em [0, 255/256], que o InputQuant (uint8, escala 2^-8) representa
    sem perda. Aceita numpy ou tensor, em qualquer layout."""
    if isinstance(X_uint8, torch.Tensor):
        return X_uint8.float() / 256.0
    return np.asarray(X_uint8, dtype=np.float32) / 256.0


def train_val_split(X, y, val_frac=0.25):
    """Mesma divisão da versão QKeras: últimos 25% do treino viram validação."""
    idx = int((1 - val_frac) * len(X))
    return (X[:idx], y[:idx]), (X[idx:], y[idx:])


class Batches:
    """Iterador de mini-batches sobre tensores uint8 em memória (muito mais rápido que um
    Dataset que converte imagem por imagem). A conversão para float é feita por batch."""

    def __init__(self, X, y, batch_size, shuffle=False, seed=0):
        self.X = torch.from_numpy(np.ascontiguousarray(X))
        self.y = torch.from_numpy(np.asarray(y)).long()
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.gen = torch.Generator().manual_seed(seed)

    def __len__(self):
        return (len(self.y) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.y)
        order = torch.randperm(n, generator=self.gen) if self.shuffle else torch.arange(n)
        for i in range(0, n, self.batch_size):
            idx = order[i:i + self.batch_size]
            yield prepare_input(self.X[idx]), self.y[idx]


# ---------------------------------------------------------------- treino

def evaluate(model, batches, device="cpu", criterion=None):
    criterion = criterion or nn.CrossEntropyLoss()
    model.eval()
    total, correct, loss = 0, 0, 0.0
    with torch.no_grad():
        for x, y in batches:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss += criterion(out, y).item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            total += len(y)
    return loss / total, correct / total


def predict(model, X_uint8, batch_size=2048, device="cpu"):
    """Logits do modelo PyTorch para X uint8 (N, 4, 32, 32)."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X_uint8), batch_size):
            x = prepare_input(torch.from_numpy(np.ascontiguousarray(X_uint8[i:i + batch_size])))
            out.append(model(x.to(device)).cpu().numpy())
    return np.concatenate(out)


def fit(model, train_batches, val_batches, epochs, lr, patience=15, device="cpu"):
    """Adam + CrossEntropy, com early stopping em val_loss restaurando os melhores pesos
    (equivalente ao EarlyStopping(patience=15, restore_best_weights=True) da versão QKeras)."""
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
    best_loss, best_state, sem_melhora = float("inf"), None, 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total, correct, loss_sum = 0, 0, 0.0
        for x, y in train_batches:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            total += len(y)

        val_loss, val_acc = evaluate(model, val_batches, device, criterion)
        history["loss"].append(loss_sum / total)
        history["accuracy"].append(correct / total)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)
        print(f"Epoch {epoch}/{epochs} - {time.time() - t0:.0f}s - loss: {loss_sum / total:.4f} "
              f"- accuracy: {correct / total:.4f} - val_loss: {val_loss:.4f} - val_accuracy: {val_acc:.4f}")

        if val_loss < best_loss:
            best_loss, best_state, sem_melhora = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            sem_melhora += 1
            if sem_melhora >= patience:
                print(f"Early stopping: {patience} épocas sem melhora em val_loss.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"Pesos restaurados da melhor época (val_loss={best_loss:.4f}).")
    return history
