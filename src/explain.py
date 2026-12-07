"""Exact interventional Shapley values for the 11-feature classifier.

For the chosen model output (class-1 probability), compute the Shapley value of
each feature in the cooperative game v(S)=E[f(x_S, X_background,-S)]. With 11
features this requires only 2**11 coalitions. Averaging over the persisted
training background makes the values local, additive, and fast enough for this
small feature set. This is an exact SHAP computation for the empirical
interventional background distribution; it does not imply medical causation.
"""
from __future__ import annotations
import math
import numpy as np
import pandas as pd


def exact_interventional_shap(model, row, background):
    """Return expected probability and exact feature Shapley values.

    Args:
        model: fitted sklearn-compatible model with predict_proba.
        row: 1D numeric array containing the 11 model inputs.
        background: representative matrix sampled from the training partition.
    """
    x = np.asarray(row, dtype=float).reshape(-1)
    b = np.asarray(background, dtype=float)
    if b.ndim == 1:
        b = b.reshape(1, -1)
    n = len(x)
    if b.shape[1] != n:
        raise ValueError(f"Expected {n} features; got {b.shape[1]} background columns")
    coalitions = np.arange(1 << n, dtype=np.uint16)
    masks = ((coalitions[:, None] >> np.arange(n, dtype=np.uint16)) & 1).astype(bool)
    # Evaluate all coalition/reference combinations in one vectorized batch.
    assembled = np.broadcast_to(b, (len(coalitions), *b.shape)).copy()
    for mask_id, mask in enumerate(masks):
        if mask.any():
            assembled[mask_id][:, mask] = x[mask]
    flat = assembled.reshape(-1, n)
    feature_names = getattr(model, "feature_names_in_", None)
    batch = pd.DataFrame(flat, columns=feature_names) if feature_names is not None else flat
    probabilities = model.predict_proba(batch)[:, 1].reshape(len(coalitions), len(b)).mean(axis=1)
    phi = np.zeros(n, dtype=float)
    factorial_n = math.factorial(n)
    for i in range(n):
        bit = 1 << i
        for mask_id, mask in enumerate(masks):
            if not (mask_id & bit):
                size = int(mask.sum())
                weight = math.factorial(size) * math.factorial(n - size - 1) / factorial_n
                phi[i] += weight * (probabilities[mask_id | bit] - probabilities[mask_id])
    one = pd.DataFrame([x], columns=feature_names) if feature_names is not None else x.reshape(1, -1)
    return float(probabilities[0]), phi, float(model.predict_proba(one)[0, 1])


def global_importance(model, rows, background):
    """Return mean absolute exact SHAP values over a bounded representative sample."""
    rows = np.asarray(rows, dtype=float)
    vals = []
    for row in rows:
        _, shap_values, _ = exact_interventional_shap(model, row, background)
        vals.append(shap_values)
    return np.mean(np.abs(np.asarray(vals)), axis=0).tolist()
