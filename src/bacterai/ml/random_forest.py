import os
import joblib
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

RF_MODEL_FILE = "random_forest_model.joblib"   # single source of truth for the file name

def _as_2d_float(X):
    """Float array of shape (n_rows, n_features); a 1-D input is treated as one row."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    return X


def _check_fitted(model):
    if not hasattr(model, "estimators_"):
        raise ValueError("The Random Forest model must be fitted first.")


def tree_predictions(model, X):
    """Prediction from every tree, shape (n_trees, n_rows)."""
    _check_fitted(model)
    X = _as_2d_float(X)   # plain arrays avoid sklearn feature-name warnings
    return np.asarray([tree.predict(X) for tree in model.estimators_])


def leaf_variances(model, X):
    """Variance of training targets in the leaf each row lands in, shape (n_trees, n_rows)."""
    _check_fitted(model)
    X = _as_2d_float(X)
    return np.asarray([tree.tree_.impurity[tree.apply(X)] for tree in model.estimators_])


def _tree_variance(per_tree):
    """Variance across trees; zeros if there is only one tree."""
    if per_tree.shape[0] > 1:
        return np.var(per_tree, axis=0, ddof=1)
    return np.zeros(per_tree.shape[1])
    
def train_new_RF(
    X,
    y,
    model_path,
    n_estimators=200,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features=1.0,
    random_state=42,
    n_jobs=-1,
    verbosity=1,
):
    """
    Train a Random Forest regression model and save it to model_path.

    Parameters
    ----------
    X : array-like
        Training features, shape (n_samples, n_features).

    y : array-like
        Training target values, shape (n_samples,).

    model_path : str
        Directory where the model will be saved.

    n_estimators : int
        Number of trees in the forest.

    max_depth : int or None
        Maximum depth of each tree.

    min_samples_split : int or float
        Minimum number of samples required to split a node.

    min_samples_leaf : int or float
        Minimum number of samples required at a leaf node.

    max_features : int, float, str, or None
        Number of features considered for each split.

    random_state : int
        Random seed.

    n_jobs : int
        Number of parallel jobs. Use -1 for all available cores.

    verbosity : int
        Controls the amount of output.

    Returns
    -------
    model : RandomForestRegressor
        Trained Random Forest model.
    """

    # Convert input data to NumPy arrays
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    

    # Basic validation
    if X.ndim != 2:
        raise ValueError("X must be a 2-dimensional array.")
    if len(X) != len(y):
        raise ValueError("X and y must contain the same number of samples.")
    if np.isnan(X).any():
        raise ValueError("X contains NaN values. Impute or remove them first.")
    if np.isnan(y).any():
        raise ValueError("y contains NaN values. Remove them first.")
        

    # Initialize the Random Forest model
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbosity if verbosity > 1 else 0,
    )

    # Train the model
    model.fit(X, y)
    
    # Training-set fit (optimistic for a forest)
    if verbosity > 0:
        # Calculate predictions on the training data
        y_pred = model.predict(X)

        final_mse = mean_squared_error(y, y_pred)
        final_r2 = r2_score(y, y_pred)

        print(f"Final MSE: {final_mse:.4f}")
        print(f"Final R2: {final_r2:.4f}")
        
    # Create output directory
    os.makedirs(model_path, exist_ok=True)

    # Save the model
    model_file = os.path.join(model_path, RF_MODEL_FILE)
    joblib.dump(model, model_file)

    if verbosity > 0:
        print(f"Model saved to: {model_file}")

    return model

def sample_RF(model, X, n_samples=1, random_state=None):
    """
    Draw predictive samples by picking whole trees at random. Each sample is
    one tree's prediction for all rows (like one GP function draw).

    Parameters
    ----------
    model : RandomForestRegressor
        A trained Random Forest model.

    X : array-like
        Input features, shape (n_samples, n_features).

    n_samples : int
        Number of predictive samples to generate.

    random_state : int or None
        Random seed used when selecting trees.
        
    Returns
    -------
    samples   : (n_samples, n_rows), or (n_rows,) when n_samples == 1 (same as sample_GP)
    variances : (n_rows,) variance of tree predictions
    """
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1.")

    per_tree = tree_predictions(model, X)            # (n_trees, n_rows)
    variances = _tree_variance(per_tree)

    rng = np.random.default_rng(random_state)
    idx = rng.choice(per_tree.shape[0], size=n_samples, replace=True)
    samples = per_tree[idx]                           # (n_samples, n_rows)
    if n_samples == 1:
        samples = samples[0]                          # (n_rows,), matches sample_GP

    return samples, variances

def predict_RF(model, X, clip=True, include_noise=False):
    """
    Exact forest mean and per-row variance. Fully reproducible.

    Returns
    -------
    mean : (n_rows,)
    var  : (n_rows,) variance across trees (+ mean leaf variance if include_noise)
    """
    per_tree = tree_predictions(model, X)            # (n_trees, n_rows)
    if clip:
        per_tree = np.clip(per_tree, 0.0, 1.0)        # clip BEFORE aggregating

    mean = per_tree.mean(axis=0)
    var = _tree_variance(per_tree)                    # epistemic
    if include_noise:
        var = var + leaf_variances(model, X).mean(axis=0)   # + observation noise
    return mean, var
    
def load_RF(model_path):
    """Load a saved Random Forest model."""
    model_file = os.path.join(model_path, RF_MODEL_FILE)
    if not os.path.exists(model_file):
        raise FileNotFoundError(f"Random Forest model not found: {model_file}")
    model = joblib.load(model_file)
    _check_fitted(model)
    return model
    


# Usage

"""
import numpy as np

# Example training data
X_train = np.random.rand(100, 5)
y_train = np.sin(X_train[:, 0]) + 0.1 * np.random.randn(100)

# Train and save the model
model = train_new_RF(
    X=X_train,
    y=y_train,
    model_path="./models",
    n_estimators=300,
    max_depth=None,
    random_state=42,
)

# Test data
X_test = np.random.rand(10, 5)

# Mean prediction and estimated variance
mean_prediction, variances = predict_RF(model, X_test)

print("Mean predictions:")
print(mean_prediction)

print("Prediction variances:")
print(variances)

# Generate approximate predictive samples
samples, variances = sample_RF(
    model=model,
    X=X_test,
    n_samples=100,
    random_state=42,
)

print("Samples shape:", samples.shape)
print("Variances shape:", variances.shape)


"""
