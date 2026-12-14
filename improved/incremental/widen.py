"""
Keep a trained model usable after new names add input columns.

New columns are always added at the end of X (registry.py), so a model trained on n_old columns
can be widened: the first layer gets zero weights for the new columns. Its output is then exactly
the same as before for every game, and the new columns start to matter once you fine-tune.

    widen_first_layer(classifier, n_old, n_new)
    widen_first_layer(gold_model_k, n_old, n_new)   # works for the gold chain too: its input is
                                                    # [X | earlier predictions], and the zero
                                                    # columns go between the two, not at the end
    std = extend_std(std_old, X_train)              # keep the old scaling, add std for new columns

Make a new optimizer after widening (Adam's saved moments have the old shape).
"""
import numpy as np
import torch
import torch.nn as nn


def widen_first_layer(model, n_old, n_new):
    first = model.net[0]
    W, b = first.weight.data, first.bias.data
    extra = W.shape[1] - n_old                      # trailing non-X inputs (gold chain predictions)
    assert extra >= 0 and n_new >= n_old
    new = nn.Linear(n_new + extra, W.shape[0])
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, :n_old] = W[:, :n_old]
        new.weight[:, n_new:] = W[:, n_old:]
        new.bias.copy_(b)
    model.net[0] = new
    return model


def extend_std(std_old, X_train):
    """The model was trained with inputs divided by std_old; keep those values (recomputing them
    would shift every input against the trained weights) and compute std only for new columns."""
    n_old, n_new = len(std_old), X_train.shape[1]
    if n_new == n_old:
        return std_old
    cols = X_train[:, n_old:]
    n = cols.shape[0]
    mean = np.asarray(cols.mean(axis=0)).ravel()
    sq = np.asarray(cols.multiply(cols).mean(axis=0)).ravel() if hasattr(cols, "multiply") else (cols ** 2).mean(0)
    std_new = np.sqrt(np.maximum((sq - mean ** 2) * n / max(n - 1, 1), 0)).astype(np.float32)
    return np.concatenate([std_old, std_new])
