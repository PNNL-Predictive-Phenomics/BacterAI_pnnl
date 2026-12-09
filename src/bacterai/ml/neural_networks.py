import os
import random
import time

import re


import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
import optuna
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BAG_MODEL_PATTERN = re.compile(r"^bag_model_(\d+)\.pkl$")

class DatasetAminoAcids(Dataset):
    def __init__(self, X, y=None, mode="train"):
        self.mode = mode
        if self.mode == "train":
            self.X = X
            self.y = y
        else:
            self.X = X

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if self.mode == "train":
            X_ = torch.from_numpy(np.array(self.X[idx])).float()
            y_ = torch.from_numpy(np.array(self.y[idx])).float()
            return X_, y_
        else:
            X_ = torch.from_numpy(np.array(self.X[idx])).float()
            return X_


def split_data(path, train_size=0.80, test_size=0.20):
    data = pd.read_csv(path, index_col=None, header=0)
    print(data)
    if "environment" in data.columns:
        data = data.drop(columns="environment")

    X = data.drop(columns="growth").to_numpy()
    y = data["growth"].to_numpy()

    #X, y = data[data.columns[:-1]].to_numpy(), data["growth"].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=train_size, test_size=test_size, random_state=42
    )

    data_train = DatasetAminoAcids(X_train, y_train)
    data_test = DatasetAminoAcids(X_test, y_test)
    return data_train, data_test


class NeuralNetwork(nn.Module):
    def __init__(self, lr=0.001, n_inputs=20):
        super(NeuralNetwork, self).__init__()

        self.linear_relu_stack = nn.Sequential(
            nn.Linear(n_inputs, 64),
            nn.ReLU(),
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

        self.criterion = nn.MSELoss()
        self.mse = nn.MSELoss()
        self.optimizer = Adam(self.parameters(), lr=lr)
        self.threshold = 0.25

    def forward(self, x):
        pred = self.linear_relu_stack(x)
        return pred

    def evaluate(self, x):
        p = next(self.parameters())
        x = torch.as_tensor(np.asarray(x, dtype=np.float32), dtype=p.dtype, device=p.device)
        with torch.no_grad():
            y = self.forward(x)
        return y.cpu().numpy().flatten()


def _bag_model_entries(folder):
    """(bag index, path) for every bag_model_<i>.pkl, sorted by index."""
    if not os.path.isdir(folder):
        return []
    entries = []
    for name in os.listdir(folder):
        m = BAG_MODEL_PATTERN.match(name)
        if m:
            entries.append((int(m.group(1)), os.path.join(folder, name)))
    return sorted(entries)


def bag_model_files(folder):
    """Bag model paths in numeric order (bag_model_2 before bag_model_10)."""
    return [path for _, path in _bag_model_entries(folder)]


def _as_2d_float32(X):
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 1:
        X = X.reshape(1, -1)          # a single row
    return X
    
def model_predictions(models, X):
    """Prediction from every bagged network, shape (n_models, n_rows)."""
    X = _as_2d_float32(X)
    preds = []
    for m in models:
        m.eval()
        preds.append(m.evaluate(X))
    return np.asarray(preds)


def _ensemble_variance(per_model):
    """Variance across networks; zeros if there is only one network."""
    if per_model.shape[0] > 1:
        return np.var(per_model, axis=0, ddof=1)
    return np.zeros(per_model.shape[1])
   

def train_bagged(
    X_train,
    y_train_true,
    model_path_folder,
    n_ingredients=None,          # None -> taken from X_train
    n_bags=25,
    bag_proportion=1.0,
    epochs=50,
    batch_size=360,
    lr=0.001,
    transfer_models=None,
    random_state=None,           # set an int for reproducible bags and weights
):
    X_train = np.asarray(X_train, dtype=np.float32)
    y_train_true = np.asarray(y_train_true, dtype=np.float32).reshape(-1)  # 1-D targets
    if X_train.ndim != 2 or len(X_train) != len(y_train_true):
        raise ValueError("X must be 2-D and have the same number of rows as y.")
    if n_ingredients is None:
        n_ingredients = X_train.shape[1]
    elif n_ingredients != X_train.shape[1]:
        raise ValueError(f"n_ingredients={n_ingredients} but X has {X_train.shape[1]} columns.")

    rng = np.random.default_rng(random_state)
    if random_state is not None:
        torch.manual_seed(random_state)

    if transfer_models:
        transfer_models = list(transfer_models)          # don't reorder the caller's list
        if len(transfer_models) != n_bags:
            raise ValueError("The number of transfer models needs to match the number of bags.")
        transfer_models = [transfer_models[i] for i in rng.permutation(n_bags)]

    os.makedirs(model_path_folder, exist_ok=True)
    start_time = time.time()
    models, avg_mse = [], []
    n_train_data = int(bag_proportion * len(X_train))

    for b in range(n_bags):
        print(f"\nBag {b}, p={bag_proportion:.2f}")
        train_indexes = rng.choice(len(X_train), n_train_data, replace=True)
        dataset_bag = DatasetAminoAcids(X_train[train_indexes], y_train_true[train_indexes])

        if transfer_models:
            print(f"Using transfer model: {b}")
            model = transfer_models[b].to(DEVICE)
        else:
            model = NeuralNetwork(lr=lr, n_inputs=n_ingredients).to(DEVICE)

        model.train()
        for epoch in range(1, epochs + 1):
            train_loss_epoch, train_mse_epoch = [], []
            for batch_data in DataLoader(dataset=dataset_bag, batch_size=batch_size, shuffle=True):
                train_inputs = batch_data[0].to(DEVICE)
                train_labels = batch_data[1].to(DEVICE).unsqueeze(1)
                model.optimizer.zero_grad()
                train_outputs = model.forward(train_inputs)
                train_loss = model.criterion(train_outputs, train_labels)
                train_loss.backward()
                model.optimizer.step()
                train_loss_epoch.append(train_loss.item())
                train_mse_epoch.append(model.mse(train_outputs, train_labels).item())
            tr_l = sum(train_loss_epoch) / len(train_loss_epoch)
            tr_mse = sum(train_mse_epoch) / len(train_mse_epoch)
            print(f"\tEPOCH {epoch:2}/{epochs} | Train Loss: {tr_l:.4f}, Train MSE: {tr_mse:.4f}")
        
        model.eval()
        torch.save(model, os.path.join(model_path_folder, f"bag_model_{b}.pkl"))
        models.append(model)
        avg_mse.append(tr_mse)
        
    # Remove leftover bags from an earlier run with more bags (after all new ones are saved)
    for idx, path in _bag_model_entries(model_path_folder):
        if idx >= n_bags:
            os.remove(path)

    bagged_preds = model_predictions(models, X_train).mean(axis=0)
    final_r2 = r2_score(y_train_true, bagged_preds)
    print(f"\nAverage Training MSE ({time.time() - start_time:.1f}s): "
          f"{sum(avg_mse) / len(avg_mse):.4f}")
    print(f"Final Bagged Train R2: {final_r2:.4f}\n")
    
    return models
    
def sample_bagged(models, X, n_samples=1, random_state=None):
    """
    Draw predictive samples by picking whole networks at random (like sample_RF).

    Returns
    -------
    samples   : (n_samples, n_rows), or (n_rows,) when n_samples == 1
    variances : (n_rows,) variance across networks
    """
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1.")
    per_model = model_predictions(models, X)
    variances = _ensemble_variance(per_model)
    rng = np.random.default_rng(random_state)
    samples = per_model[rng.choice(len(per_model), size=n_samples, replace=True)]
    if n_samples == 1:
        samples = samples[0]
    return samples, variances

def predict_bagged(models, X, clip=True):
    """Exact ensemble mean and per-row variance across networks. Fully reproducible."""
    per_model = model_predictions(models, X)
    if clip:
        per_model = np.clip(per_model, 0.0, 1.0)   # clip BEFORE aggregating
    return per_model.mean(axis=0), _ensemble_variance(per_model)


def accuracy(preds, labels, threshold_value=None, **kwargs):
    """Fraction of rows where preds and labels fall on the same side of the threshold."""
    if threshold_value is None:
        threshold_value = kwargs.get("threshold")
    p = preds.detach() >= threshold_value               # no in-place modification
    l = labels.detach() >= threshold_value
    return (p == l).float().mean().item()               # Python float

def mean(data):
    return sum(data) / len(data) if data else 0.0      # safe for empty lists

def _batch_stats(model, inputs, labels):
    outputs = model(inputs)
    loss = model.criterion(outputs, labels)
    return outputs, loss


def _predict_dataset(model, dataset, batch_size):
    """Predictions and targets for a whole dataset, as 1-D NumPy arrays."""
    preds, ys = [], []
    with torch.no_grad():
        for inputs, labels in DataLoader(dataset, batch_size=batch_size, shuffle=False):
            preds.append(model(inputs.to(DEVICE)).cpu().numpy().reshape(-1))
            ys.append(labels.cpu().numpy().reshape(-1))
    return np.concatenate(preds), np.concatenate(ys)
    
def train(
    model,
    data_train,
    data_test,
    epochs,
    batch_size,
    lr,
    print_status=True,
    save_plots=True,
    optuna_trial=None,
    compute_test_stats=True,
):
    # Make the lr argument take effect (it was previously ignored)
    for group in model.optimizer.param_groups:
        group["lr"] = lr

    use_test = compute_test_stats and data_test is not None and len(data_test) > 0
    history = {k: [] for k in ["train_loss", "train_mse", "train_acc",
                               "test_loss", "test_mse", "test_acc", "test_mse_moving_avg"]}
                               
    for epoch in range(1, epochs + 1):
        # ---- Train: full pass over the training data ----
        model.train()
        tr_loss, tr_mse, tr_acc = [], [], []
        for inputs, labels in DataLoader(data_train, batch_size=batch_size, shuffle=True):
            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE).reshape(-1, 1)          # (batch, 1) for (n,) or (n, 1) y
            model.optimizer.zero_grad()
            outputs, loss = _batch_stats(model, inputs, labels)
            loss.backward()
            model.optimizer.step()
            tr_loss.append(loss.item())
            tr_mse.append(model.mse(outputs, labels).item())
            tr_acc.append(accuracy(outputs, labels, model.threshold))

        # ---- Test: separate pass, no gradients ----
        te_loss, te_mse, te_acc = [], [], []
        if use_test:
            model.eval()
            with torch.no_grad():
                for inputs, labels in DataLoader(data_test, batch_size=batch_size, shuffle=False):
                    inputs = inputs.to(DEVICE)
                    labels = labels.to(DEVICE).reshape(-1, 1)
                    outputs, loss = _batch_stats(model, inputs, labels)
                    te_loss.append(loss.item())
                    te_mse.append(model.mse(outputs, labels).item())
                    te_acc.append(accuracy(outputs, labels, model.threshold))

        for key, values in [("train_loss", tr_loss), ("train_mse", tr_mse), ("train_acc", tr_acc),
                            ("test_loss", te_loss), ("test_mse", te_mse), ("test_acc", te_acc)]:
            history[key].append(mean(values))

        moving_avg_mse = mean(history["test_mse"][-10:])
        history["test_mse_moving_avg"].append(moving_avg_mse)

        if print_status:
            h = {k: v[-1] for k, v in history.items()}
            print(f"E{epoch}\t| Train(Loss: {h['train_loss']:.4f}, MSE: {h['train_mse']:.4f}, "
                  f"ACC: {h['train_acc']:.4f}) | Test(Loss: {h['test_loss']:.4f}, "
                  f"MSE: {h['test_mse']:.4f}, ACC: {h['test_acc']:.4f})")

        if optuna_trial:
            optuna_trial.report(moving_avg_mse, epoch)
            if optuna_trial.should_prune():
                raise optuna.exceptions.TrialPruned()

    if save_plots:
        x = range(1, epochs + 1)
        fig = plt.figure()
        for key, label in [("train_loss", "train_loss"), ("train_mse", "train_mse"),
                           ("train_acc", "train_acc"), ("test_loss", "test_loss"),
                           ("test_mse", "test_mse"), ("test_acc", "test_acc"),
                           ("test_mse_moving_avg", "test_mse_moving_avg-10")]:
            plt.plot(x, history[key], label=label)
        plt.legend()
        plt.xlabel("Epoch")
        plt.title("NN performance")
        plt.savefig("result_training_nn.png")
        plt.close(fig)                                         # avoid figure build-up

    final_moving_avg = history["test_mse_moving_avg"][-1]
    if print_status:
        print(f"Final 10-Moving Avg Epoch MSE: {final_moving_avg}")

    # ---- Final R2 on train and test data ----
    model.eval()
    train_preds, train_y = _predict_dataset(model, data_train, batch_size)
    if print_status:
        print(f"Final Train R2: {r2_score(train_y, train_preds):.4f}")
    if use_test:
        test_preds, test_y = _predict_dataset(model, data_test, batch_size)
        if print_status:
            print(f"Final Test R2: {r2_score(test_y, test_preds):.4f}")
    model.train()
    return final_moving_avg