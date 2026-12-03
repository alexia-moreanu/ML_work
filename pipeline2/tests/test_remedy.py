"""Unit tests for the remedy models: zero-shot debiasing, MAP prior-anchored
logistic regression, and selective-prediction coverage curves."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from learning_curve import point_seed  # noqa: E402
from prior_anchored import (  # noqa: E402
    PriorAnchoredLogistic,
    calibrate_temperature,
    coverage_curve,
    l2_norm,
    zeroshot_debiased,
    zeroshot_raw,
)


def test_zeroshot_debiasing_removes_constant_class_bias():
    rng = np.random.default_rng(156)
    K, d, per_class = 4, 16, 40
    # Orthogonal prototypes
    T = np.eye(K, d)
    # Build embeddings clustered around each prototype, plus a constant shift
    # favouring class 0 (mimicking web-frequency bias).
    X_list, y_list = [], []
    for c in range(K):
        pts = T[c] + 0.15 * rng.normal(size=(per_class, d))
        X_list.append(pts)
        y_list.append(np.full(per_class, c))
    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    # Shift class 0 prototype closer to the mean direction
    X_biased = l2_norm(X + 0.8 * T[0])

    raw_acc = (zeroshot_raw(X_biased, T) == y).mean()
    deb_acc = (zeroshot_debiased(X_biased, T) == y).mean()
    assert deb_acc > raw_acc
    assert deb_acc > 0.90


def test_prior_anchored_logistic_interpolates_prior_and_data():
    rng = np.random.default_rng(42)
    K, d = 4, 12
    T = np.eye(K, d)
    # Classes 0..2 match T; class 3 looks like a mix of T[0] and dim 4 so
    # pure zero-shot confuses it with class 0 (like Bucharest -> Western city).
    X_tr, y_tr, X_te, y_te = [], [], [], []
    for c in range(K):
        proto = T[c] if c < 3 else (0.7 * T[0] + 0.7 * np.eye(1, d, 4)[0])
        X_tr.append(l2_norm(proto + 0.15 * rng.normal(size=(30, d))))
        y_tr.append(np.full(30, c))
        X_te.append(l2_norm(proto + 0.15 * rng.normal(size=(30, d))))
        y_te.append(np.full(30, c))
    X_tr, y_tr = np.vstack(X_tr), np.concatenate(y_tr)
    X_te, y_te = np.vstack(X_te), np.concatenate(y_te)

    # Strong prior (large lambda) stays glued to W0 = gamma * T
    m_prior = PriorAnchoredLogistic(T, lam=500.0, gamma=10.0).fit(X_tr, y_tr)
    # Moderate prior adapts away from W0 to rescue class 3
    m_adapt = PriorAnchoredLogistic(T, lam=0.05, gamma=10.0).fit(X_tr, y_tr)

    W0 = 10.0 * T
    assert np.linalg.norm(m_prior.W_ - W0) < np.linalg.norm(m_adapt.W_ - W0)
    assert (m_adapt.predict(X_te) == y_te).mean() > (m_prior.predict(X_te) == y_te).mean()
    assert (m_adapt.predict(X_te) == y_te).mean() > 0.90


def test_coverage_curve_monotonic_counts():
    truth = np.array([0, 0, 1, 1, 2, 2, 3, 3, 0, 1])
    preds = np.array([0, 1, 1, 0, 2, 2, 3, 2, 0, 1])
    # Higher score for correct examples
    scores = (preds == truth).astype(float) + np.linspace(0, 0.1, len(truth))
    cc = coverage_curve(preds, truth, scores, coverages=(1.0, 0.6, 0.3))
    assert list(cc["n_photos"]) == [10, 6, 3]
    assert cc.iloc[-1]["accuracy"] >= cc.iloc[0]["accuracy"]


def test_auto_gamma_calibrates_positive_temperature():
    rng = np.random.default_rng(7)
    K, d = 4, 10
    T = np.eye(K, d)
    X = np.vstack([l2_norm(T[c] + 0.3 * rng.normal(size=(25, d))) for c in range(K)])
    y = np.repeat(np.arange(K), 25)
    g = calibrate_temperature(X, y, T)
    assert 1.0 < g <= 100.0
    m = PriorAnchoredLogistic(T, lam=0.01, gamma="auto").fit(X, y)
    assert m.gamma_ == pytest.approx(g)
    assert (m.predict(X) == y).mean() > 0.90


def test_learning_curve_point_seed_is_deterministic_and_distinct():
    s1 = point_seed("clip", "trip", 0, 0.25)
    s2 = point_seed("clip", "trip", 0, 0.25)
    s3 = point_seed("clip", "trip", 0, 0.50)
    s4 = point_seed("clip", "random", 0, 0.25)
    assert s1 == s2
    assert len({s1, s3, s4}) == 3
