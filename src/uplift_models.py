"""S-Learner, T-Learner, and X-Learner uplift models using scikit-learn."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.data_preprocessing import RANDOM_STATE, make_preprocessor

LR_GRID = {"model__C": [0.01, 0.1, 1.0, 10.0]}
RF_GRID = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [5, 8],
    "model__min_samples_split": [20, 50],
    "model__min_samples_leaf": [50, 100, 200],
}
RIDGE_GRID = {"model__alpha": [0.1, 1.0, 10.0, 100.0]}
RF_REG_GRID = {
    "model__n_estimators": [150],
    "model__max_depth": [5, 8],
    "model__min_samples_leaf": [50, 100, 200],
}


def _make_clf_pipeline(model_type: str, include_treatment: bool, random_state: int) -> tuple[Pipeline, dict]:
    if model_type == "lr":
        est = LogisticRegression(max_iter=1000, random_state=random_state)
        grid = LR_GRID
    elif model_type == "rf":
        est = RandomForestClassifier(random_state=random_state)
        grid = RF_GRID
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")
    pipe = Pipeline([("prep", make_preprocessor(include_treatment=include_treatment)), ("model", est)])
    return pipe, grid


def fit_s_learner(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    t_train: pd.Series,
    model_type: str = "lr",
    random_state: int = RANDOM_STATE,
) -> dict:
    """Fit a single-model S-Learner with treatment included as a feature."""
    X_s = X_train.copy()
    X_s["treatment"] = t_train.to_numpy()
    strat = t_train.astype(str) + "_" + y_train.astype(str)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    pipe, grid = _make_clf_pipeline(model_type, include_treatment=True, random_state=random_state)
    search = GridSearchCV(pipe, grid, cv=cv, scoring="neg_log_loss", n_jobs=-1)
    # StratifiedKFold uses strat labels via split indices
    splits = list(cv.split(X_s, strat))
    search = GridSearchCV(pipe, grid, cv=splits, scoring="neg_log_loss", n_jobs=-1)
    search.fit(X_s, y_train)

    return {
        "model": search.best_estimator_,
        "best_params": search.best_params_,
        "best_cv_score": float(search.best_score_),
    }


def predict_s_learner(fitted: dict, X: pd.DataFrame) -> np.ndarray:
    """Predict uplift P(visit | T=1) - P(visit | T=0) from an S-Learner."""
    X_t = X.copy()
    X_t["treatment"] = 1
    X_c = X.copy()
    X_c["treatment"] = 0
    p_t = fitted["model"].predict_proba(X_t)[:, 1]
    p_c = fitted["model"].predict_proba(X_c)[:, 1]
    return p_t - p_c


def fit_t_learner(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    t_train: pd.Series,
    model_type: str = "lr",
    random_state: int = RANDOM_STATE,
) -> dict:
    """Fit separate treated and control models (T-Learner) using training CV only."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    pipe_t, grid = _make_clf_pipeline(model_type, include_treatment=False, random_state=random_state)
    pipe_c, _ = _make_clf_pipeline(model_type, include_treatment=False, random_state=random_state)

    cv_t = GridSearchCV(pipe_t, grid, cv=cv, scoring="neg_log_loss", n_jobs=-1)
    cv_c = GridSearchCV(pipe_c, grid, cv=cv, scoring="neg_log_loss", n_jobs=-1)

    cv_t.fit(X_train[t_train == 1], y_train[t_train == 1])
    cv_c.fit(X_train[t_train == 0], y_train[t_train == 0])

    return {
        "treat_model": cv_t.best_estimator_,
        "ctrl_model": cv_c.best_estimator_,
        "treat_params": cv_t.best_params_,
        "ctrl_params": cv_c.best_params_,
        "treat_cv_score": float(cv_t.best_score_),
        "ctrl_cv_score": float(cv_c.best_score_),
    }


def predict_t_learner(fitted: dict, X: pd.DataFrame) -> np.ndarray:
    """Predict uplift P(visit | T=1) - P(visit | T=0) from a T-Learner."""
    p_t = fitted["treat_model"].predict_proba(X)[:, 1]
    p_c = fitted["ctrl_model"].predict_proba(X)[:, 1]
    return p_t - p_c


def fit_x_learner(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    t_train: pd.Series,
    base_t_learner: dict,
    model_type: str = "lr",
    random_state: int = RANDOM_STATE,
) -> dict:
    """Fit second-stage X-Learner regressors on cross-arm imputed treatment effects."""
    X_t = X_train[t_train == 1]
    y_t = y_train[t_train == 1].to_numpy(dtype=float)
    X_c = X_train[t_train == 0]
    y_c = y_train[t_train == 0].to_numpy(dtype=float)

    # Cross-arm predictions: mu0 evaluated on treated rows, mu1 evaluated on control rows
    d_treat = y_t - base_t_learner["ctrl_model"].predict_proba(X_t)[:, 1]
    d_ctrl = base_t_learner["treat_model"].predict_proba(X_c)[:, 1] - y_c

    cv_reg = KFold(n_splits=5, shuffle=True, random_state=random_state)
    if model_type == "lr":
        reg_t = Pipeline([("prep", make_preprocessor()), ("model", Ridge())])
        reg_c = Pipeline([("prep", make_preprocessor()), ("model", Ridge())])
        grid = RIDGE_GRID
    elif model_type == "rf":
        reg_t = Pipeline([("prep", make_preprocessor()), ("model", RandomForestRegressor(random_state=random_state))])
        reg_c = Pipeline([("prep", make_preprocessor()), ("model", RandomForestRegressor(random_state=random_state))])
        grid = RF_REG_GRID
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    tau_t_cv = GridSearchCV(reg_t, grid, cv=cv_reg, scoring="neg_mean_squared_error", n_jobs=-1)
    tau_c_cv = GridSearchCV(reg_c, grid, cv=cv_reg, scoring="neg_mean_squared_error", n_jobs=-1)
    tau_t_cv.fit(X_t, d_treat)
    tau_c_cv.fit(X_c, d_ctrl)

    # Propensity weight in this 50/50 randomized experiment
    p_treat = float(t_train.mean())
    return {
        "tau_treat": tau_t_cv.best_estimator_,
        "tau_ctrl": tau_c_cv.best_estimator_,
        "treat_params": tau_t_cv.best_params_,
        "ctrl_params": tau_c_cv.best_params_,
        "p_treat": p_treat,
    }


def predict_x_learner(fitted: dict, X: pd.DataFrame) -> np.ndarray:
    """Predict uplift as propensity-weighted average of treated and control effect models."""
    p = fitted["p_treat"]
    tau_1 = fitted["tau_treat"].predict(X)
    tau_0 = fitted["tau_ctrl"].predict(X)
    return p * tau_0 + (1.0 - p) * tau_1
