# core/model_training.py
"""Model training utilities for BacterAI experiments."""

import os
import shutil
from .models import GPRModel, NeuralNetModel, RandomForestModel, ModelType

def train_experiment_model(X_train, y_train, settings, new_round_folder, transfer_model):
    """
    Train a model based on configuration and training data.

    Parameters
    ----------
    X_train : np.ndarray
        Training input data
    y_train : np.ndarray
        Training target data
    settings : Settings
        Experiment settings object
    new_round_folder : Path
        Path to new round folder
    transfer_model : NeuralNetModel or None
        Pre-trained model for transfer learning (neural net only)

    Returns
    -------
    Model
        Trained model ready for use
    """
    
    n_ingredients = len(X_train[0]) if X_train is not None and len(X_train) > 0 else None
    
    if settings.model_type == ModelType.GPR:
        print("Training GPR model...")
        model = GPRModel(os.path.join(new_round_folder, "gpr_model"))
        model.train(X_train, y_train)
        return model

    if settings.model_type == ModelType.RF:
        print("Training RF model...")
        model = RandomForestModel(os.path.join(new_round_folder, "rf_model"))
        model.train(X_train, y_train)
        return model

    if settings.model_type != ModelType.NEURAL_NET:
        raise ValueError(f"Unknown model type: {settings.model_type}")

    models_folder = os.path.join(new_round_folder, "nn_models")
    use_transfer = bool(settings.transfer_model_folder)

    if use_transfer and settings.round_number == 1:
        # Use the purely pre-trained NN model for the 1st round
        print(f"Using pre-trained NN model from {settings.transfer_model_folder}")
        if os.path.exists(models_folder):
            raise FileExistsError(
                f"'{models_folder}' already exists. Remove it before copying "
                f"the pre-trained models here."
            )
        shutil.copytree(settings.transfer_model_folder, models_folder)
        # Load from the copy so models_path points at this round's folder
        return NeuralNetModel.load_trained_models(models_folder)

    # Train a new NN model (with transfer learning if configured)
    print("Training new Neural Network model...")
    transfer_models = None
    if use_transfer:
        if transfer_model is None or not getattr(transfer_model, "models", None):
            raise ValueError(
                "settings.transfer_model_folder is set, but no transfer model was loaded."
            )
        if len(transfer_model.models) != settings.n_bags:
            raise ValueError(
                f"Transfer model has {len(transfer_model.models)} networks, "
                f"but settings.n_bags = {settings.n_bags}."
            )
        # Deep copies, so training doesn't change the original pre-trained networks
        transfer_models = [copy.deepcopy(m) for m in transfer_model.models]

    model = NeuralNetModel(models_folder)
    model.train(
            X_train,
            y_train,
            n_ingredients=n_ingredients,
            n_bags=settings.n_bags,
            bag_proportion=1.0,
            epochs=50,
            batch_size=360,
            lr=0.001,
            transfer_models=transfer_models,
        )
        
    return model

        