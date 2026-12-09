from abc import ABC, abstractmethod
from enum import Enum
import os

import joblib
import numpy as np
import torch

# from constants import *
from ..ml import neural_networks as net
from ..ml import gaussian_process as gpr
from ..ml import random_forest as rf



class ModelType(Enum):
    GPR = 0
    NEURAL_NET = 1
    RF = 2


class Model(ABC):
    def __init__(self, model, model_type):
        self.model_type = model_type

    def __enter__(self):
        return self

    def __exit__(self):
        self.close()

    def close(self):
        pass

    def get_type(self):
        return self.model_type

    @abstractmethod
    def train(self, X_train, y_train):
        pass

    @abstractmethod
    def evaluate(self, X):
        pass


from scipy.stats import norm

def _clipped_normal_moments(mu, var, lo=0.0, hi=1.0):
    """Exact mean and variance of clip(Y, lo, hi) for Y ~ N(mu, var)."""
    sd = np.sqrt(np.maximum(var, 1e-12))
    a, b = (lo - mu) / sd, (hi - mu) / sd
    Pa, Sb = norm.cdf(a), norm.sf(b)          # P(Y < lo), P(Y > hi)
    pa, pb = norm.pdf(a), norm.pdf(b)
    P = 1.0 - Pa - Sb                         # P(lo <= Y <= hi)
    m1 = lo * Pa + hi * Sb + mu * P + sd * (pa - pb)
    m2 = (lo**2 * Pa + hi**2 * Sb + (mu**2 + sd**2) * P
          + 2 * mu * sd * (pa - pb) + sd**2 * (a * pa - b * pb))
    return m1, np.maximum(m2 - m1**2, 0.0)
  
GPR_MODEL_FILE = gpr.GPR_MODEL_FILE
GPR_LIKELIHOOD_FILE = gpr.GPR_LIKELIHOOD_FILE
  
class GPRModel(Model):
    
    def __init__(self, model_path):
        # self.activate_R()
        self.model = None
        self.likelihood = None
        self.model_path = model_path
        self.is_trained = False
        super().__init__(None, ModelType.GPR)
        
    @classmethod
    def load_trained_models(cls, models_path):
        """Load the trained GP model and its likelihood from models_path."""
        device = torch.device(net.DEVICE)
        model_file = os.path.join(models_path, GPR_MODEL_FILE)
        lik_file = os.path.join(models_path, GPR_LIKELIHOOD_FILE)
        if not os.path.exists(model_file):
            raise FileNotFoundError(f"GPR model not found: {model_file}")

        obj = cls(models_path)
        model = torch.load(model_file, map_location=device, weights_only=False)
        if isinstance(model, dict):
            raise RuntimeError(
                f"{model_file} contains a state_dict (older save format). "
                "Retrain the GPR model to save the full model object."
            )
        obj.model = model
        obj.likelihood = model.likelihood   # the trained likelihood lives inside the model

        # Restore the separately saved likelihood parameters into that same object
        if os.path.exists(lik_file):
            obj.likelihood.load_state_dict(torch.load(lik_file, map_location=device))

        obj.model.eval()
        obj.likelihood.eval()
        obj.is_trained = True
        return obj
        
        
    def check_path(self):
        os.makedirs(self.model_path,exist_ok=True)
        #if not os.path.exists(self.model_path):
         #   os.makedirs(self.model_path)

    def train(self, X_train, y_train, **kwargs):
        # X_trainR = robjects.r.matrix(
        #     X_train, nrow=X_train.shape[0], ncol=X_train.shape[1]
        # )
        # y_trainR = robjects.r.matrix(y_train, nrow=y_train.shape[0], ncol=1)
        # self.model = self.gpr_lib.train_new_GP(X_trainR, y_trainR)
        self.check_path()
        self.model, self.likelihood = gpr.train_new_GP(X_train, y_train, self.model_path, **kwargs)
        
       # train_new_GP trains on the CPU; a loaded model sits on net.DEVICE. To match:
        self.model.train()                        # clears GPyTorch's cached prediction strategy
        self.model.to(torch.device(net.DEVICE))   # also moves the likelihood and stored training data
        self.model.eval()
        self.likelihood.eval()    
        self.is_trained = True

    def _require_trained(self):
        if not self.is_trained or self.model is None or self.likelihood is None:
            raise RuntimeError("GPR model must be trained or loaded before evaluating.")
            
    def evaluate(self, X, clip=True, n=1):
        # X_evalR = robjects.r.matrix(X, nrow=X.shape[0], ncol=X.shape[1])
        #if not self.is_trained:
         #   raise Exception("GPR model needs to be trained before evaluating.")

        self._require_trained()
        samples, variances  = gpr.sample_GP(self.model, self.likelihood, X, n)
        # Do we want to clip samples?
        if clip:
            samples = np.clip(samples, 0, 1)
        return samples, variances

    def predict(self, X, clip=True, include_noise=True):
        """
        Exact GP predictive mean and per-row variance. Fully reproducible.
        Returns
        -------
        mean : ndarray, shape (n_rows,)
        var  : ndarray, shape (n_rows,)   predictive variance
                                          (incl. observation noise if include_noise)
        """
        self._require_trained()
        self.model.eval()
        self.likelihood.eval()
        p = next(self.model.parameters())                      # match dtype/device (float32)
        X_t = torch.as_tensor(np.atleast_2d(np.asarray(X, dtype=float)),
                              dtype=p.dtype, device=p.device)
        with torch.no_grad():
            post = self.model(X_t)                             # latent f: epistemic only
            if include_noise:
                post = self.likelihood(post)                   # same as sample_GP
            mean = post.mean.cpu().numpy().astype(float)
            var = post.variance.cpu().numpy().astype(float)    # diagonal only, no full cov
        if clip:
            mean, var = _clipped_normal_moments(mean, var, 0.0, 1.0)  # exact "clip BEFORE aggregating"
        return mean, var
        
    # def activate_R(self):
    #     with open("gpr_lib.R", "r") as f:
    #         s = f.read()
    #         self.gpr_lib = STAP(s, "gpr_lib")
    #         robjects.r("Sys.setenv(MKL_DEBUG_CPU_TYPE = '5')")
    #     rpyn.activate()

    # def close(self):
    #     # Clean up R's GPR model object
    #     self.gpr_lib.delete_GP(self.model)

    # Usage
    """
    m = GPRModel(path)
    m.train(X_train, y_train)
    mean1, var1 = m.predict(X_test)

    m2 = GPRModel.load_trained_models(path)
    mean2, var2 = m2.predict(X_test)

    print(np.allclose(mean1, mean2), np.allclose(var1, var2))   # True True
    print(m2.likelihood is m2.model.likelihood)                  # True
        
    """


class NeuralNetModel(Model):
    def __init__(self, models_path):
        self.models_path = models_path
        self.models = []
        self.is_trained = False
        super().__init__(None, ModelType.NEURAL_NET)

    @classmethod
    def load_trained_models(cls, models_path):
        """Load all bagged networks (bag_model_<i>.pkl) from models_path."""
        device = torch.device(net.DEVICE)
        files = net.bag_model_files(models_path)
        if not files:
            raise FileNotFoundError(f"No bag_model_<i>.pkl files found in {models_path}")
        obj = cls(models_path)
        for f in files:
            model = torch.load(f, map_location=device, weights_only=False)
            model.eval()
            obj.models.append(model)
        obj.is_trained = True
        return obj


    def check_path(self):
        os.makedirs(self.models_path, exist_ok=True)
        

    def train(self, X_train, y_train, **kwargs):
        self.check_path()
        self.models = net.train_bagged(X_train, y_train, self.models_path, **kwargs)
        self.is_trained = True
        #return self.models
        
    def _require_trained(self):
        if not self.is_trained or not self.models:
            raise RuntimeError("Neural net model must be trained or loaded before evaluating.")

    def evaluate(self, X, clip=True, n=1,seed=None):
        """Predictive samples (whole networks) and per-row variance across networks."""
        self._require_trained()
        samples, variances = net.sample_bagged(self.models, X, n,random_state=seed)
        if clip:
            samples = np.clip(samples, 0, 1)
        return samples, variances
        
    
    def predict(self, X, clip=True,include_noise=False):
        """
        Exact ensemble mean and per-row epistemic variance. Fully reproducible.
        Returns
        -------
        mean : ndarray, shape (n_rows,)
        var  : ndarray, shape (n_rows,)   variance across bagged networks
        """
        self._require_trained()
        mean, var = net.predict_bagged(self.models, X, clip=clip)
        return mean, var
        
    # Usage
    """
    m = NeuralNetModel(path)
    m.train(X_train, y_train, n_bags=3, epochs=2, random_state=0)
    print(m.predict(X_test)[0].shape)            # (n_rows,)
    
    mean, var = m.predict(X_test)
    samples, _ = m.evaluate(X_test, n=10)
    print(mean.shape, var.shape, samples.shape)    # (n_rows,) (n_rows,) (10, n_rows)

    m2 = NeuralNetModel.load_trained_models(path)
    print(len(m2.models), np.allclose(mean, m2.predict(X_test)[0], atol=1e-6))   # 3 True
    # If this prints the expected shapes, then 3 True, training, saving, loading and prediction all match
    """
    
    

class RandomForestModel(Model):
    def __init__(self, model_path):
        self.model = None
        self.model_path = model_path
        self.is_trained = False

        # Use the enum name defined in your project
        super().__init__(None, ModelType.RF)

    @classmethod
    def load_trained_models(cls, models_path):
        """Load the trained Random Forest model from models_path."""
        obj = cls(models_path)
        obj.model = rf.load_RF(models_path)   # raises FileNotFoundError / ValueError
        obj.is_trained = True
        return obj
        
    def check_path(self):
        os.makedirs(self.model_path, exist_ok=True)

    def train(self, X_train, y_train, **kwargs):
        """Train and save the Random Forest model."""
        self.check_path()
        self.model = rf.train_new_RF(X_train, y_train, self.model_path, **kwargs)
        self.is_trained = True
        #return self.model

    def _require_trained(self):
        if not self.is_trained or self.model is None:
            raise RuntimeError("Random Forest model must be trained or loaded before evaluating.")

    def evaluate(self, X, clip=True, n=1,seed=None):
        """
        Predictive samples (whole trees) and per-row variance across trees.
        
        Parameters
        ----------
        X : array-like
            Input features.

        clip : bool
            Clip predictions to the range [0, 1].

        n : int
            Number of approximate predictive samples to generate.

        seed: int
            Seed for initializing the random state
        Returns
        -------
        samples : numpy.ndarray
            Predictions generated from individual trees.

        variances : numpy.ndarray
            Variance of tree predictions for each input row.
        """
        
        self._require_trained()
        samples, variances = rf.sample_RF(self.model, X, n,random_state=seed)
        if clip:
            samples = np.clip(samples, 0, 1)
        return samples, variances
        
    
    def predict(self, X, clip=True, include_noise=False):
        """
        Exact forest mean and per-row epistemic variance. Fully reproducible.

        Returns
        -------
        mean : ndarray, shape (n_rows,)
        var  : ndarray, shape (n_rows,)   variance across trees
        """
        self._require_trained()
        mean, var = rf.predict_RF(self.model, X, clip=clip, include_noise=include_noise)
        return mean, var
        
        
    # Usage
    """ 
    m = RandomForestModel(path)
    m.train(X_train, y_train, n_estimators=500, min_samples_leaf=5)
    samples, variances = m.evaluate(X_test, n=100)   # (100, n_rows), (n_rows,)
    mean, var = m.predict(X_test)                    # (n_rows,), (n_rows,)

    m2 = RandomForestModel.load_trained_models(path)
    mean2, var2 = m2.predict(X_test)
    print(np.allclose(mean, mean2), np.allclose(var, var2))   # True True

    
    
    """
        
        
    