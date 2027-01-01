"""Generate the fixed two-component score vectors for Figures 2 and R1."""

import hashlib

import numpy as np
from scipy.special import log_ndtr


def generate_scores(config):
    """Keep the published draw order and use an RNG separate from the noise streams."""
    d, m = config["d"], config["m1"]
    if not 0 <= m <= d:
        raise ValueError("The number of signals must lie between zero and d")
    rng = np.random.default_rng(config["score_seed"])
    scores = -np.log(rng.uniform(size=d))
    positions = rng.choice(d, m, replace=False)
    scores[positions] = -log_ndtr(rng.normal(size=m) - config["a"])
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite synthetic scores")

    # Some math libraries differ in the last bits of log and log_ndtr.
    digest = hashlib.sha256(scores.astype("<f8", copy=False).tobytes()).hexdigest()
    if digest != config["score_sha256"]:
        rounded = np.rint(scores * 1e9).astype("<i8")
        if hashlib.sha256(rounded.tobytes()).hexdigest() != config["score_sha256_9dp"]:
            raise ValueError("The generated scores differ from the published realization")
    return scores


def study_scores(config, directory, *, create):
    """Save new scores with the run or check an existing run without changing it."""
    scores = generate_scores(config)
    path = directory / "scores.npy"
    if create:
        np.save(path, scores, allow_pickle=False)
    elif path.exists():
        saved = np.load(path, allow_pickle=False)
        if saved.shape != scores.shape or saved.dtype.kind != "f":
            raise ValueError(f"Invalid score vector in {path}")
        np.testing.assert_allclose(saved, scores, rtol=1e-14, atol=1e-14, equal_nan=False)
        return saved
    # Older runs stored only the seed and the releases.
    return scores
