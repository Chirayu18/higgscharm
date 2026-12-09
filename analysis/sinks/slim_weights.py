"""Materialize negrw once in slim weights, retaining signed inputs for closure."""
import numpy as np


def apply_negrw(arrays, score, std, nuisance=None):
    """Correct every stored physics weight; score columns are diagnostics only.

    `signed_weight_*` preserves the input convention. Consumers histogram the
    corrected `weight_*` columns directly, without applying negrw again. Global
    selected-yield normalization still uses signed and corrected nominal sums.
    """
    if any(k.startswith('signed_weight_') for k in arrays) or 'negrw_score' in arrays:
        raise ValueError('negrw is already applied to these slim weights')
    nominal = np.asarray(arrays['weight_nominal'], dtype=np.float64)
    score, std = np.asarray(score, dtype=np.float64), np.asarray(std, dtype=np.float64)
    if (score.shape != nominal.shape or std.shape != nominal.shape
            or not np.all(np.isfinite(score)) or not np.all(np.isfinite(std))
            or np.any(np.abs(score) > 1) or np.any(std < 0)):
        raise ValueError('Invalid slim negrw score/spread')
    result = dict(arrays)
    for key, value in arrays.items():
        if key.startswith('weight_'):
            weight = np.asarray(value, dtype=np.float64)
            if weight.shape != nominal.shape or not np.all(np.isfinite(weight)):
                raise ValueError('Invalid slim physics weight: ' + key)
            result['signed_' + key] = weight.copy()
            result[key] = np.abs(weight) * score
    result.update(negrw_score=score, negrw_std=std)
    if nuisance:
        for direction, varied in [('Up', score + std), ('Down', score - std)]:
            result['weight_' + nuisance + direction] = np.abs(nominal) * np.clip(varied, -1, 1)
    return result
