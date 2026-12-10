"""Fit random forests and produce classification or regression predictions."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor


def fit_rf_classifier(X_train, y_train, X_test, parameters, *, batch_size=128):
    """Return the fitted RF, predicted classes, and class probabilities."""
    model = RandomForestClassifier(**parameters).fit(X_train, y_train)
    model.set_params(n_jobs=1)  # Accumulate tree predictions in a fixed order.
    probability = np.concatenate(
        [
            model.predict_proba(X_test[start : start + batch_size])
            for start in range(0, len(X_test), batch_size)
        ]
    )
    prediction = model.classes_[probability.argmax(axis=1)]
    return model, prediction, probability


def fit_rf_regressor(X_train, y_train, X_test, parameters, *, batch_size=128):
    """Return the fitted RF and regression predictions."""
    model = RandomForestRegressor(**parameters).fit(X_train, y_train)
    model.set_params(n_jobs=1)
    prediction = np.concatenate(
        [
            model.predict(X_test[start : start + batch_size])
            for start in range(0, len(X_test), batch_size)
        ]
    )
    return model, prediction
