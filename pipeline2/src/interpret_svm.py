"""What is the classifier actually looking at?

An SVM has no convolutional filters, but a *linear* SVM fitted on PCA features
has something almost as readable. Its weight vector lives in eigen-photo space,
and eigen-photos are images, so the weights can be projected straight back to
pixels:

    w_pixels(c) = w_pca(c) @ V        with V the PCA component matrix

One image per city, showing the direction in pixel space that pushes a photo
toward that city. Warm regions argue for the class, cool regions against it.
This is the eigenfaces trick (VanderPlas ch. 5.9, Session 16) applied to a
decision boundary rather than to reconstruction.

Alongside each weight image we show that city's mean photo, which is directly
interpretable and makes clear how much of the weight image is simply "this city
is brighter / bluer / greener than the others".
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from splits import folds  # noqa: E402

PX = 64
N_PCA = 150
SEED = 156


def weight_images(X_pixels, y, n_pca=N_PCA):
    """Fit PCA + linear SVM, return (weights_as_images, pca) in pixel space."""
    pca = PCA(n_components=n_pca, random_state=SEED).fit(X_pixels)
    Z = pca.transform(X_pixels)
    scaler = StandardScaler().fit(Z)
    svm = LinearSVC(C=0.1, max_iter=5000, random_state=SEED).fit(scaler.transform(Z), y)

    # Undo the scaling so the weights live in raw PCA coordinates, then project
    # back through the components into pixel space.
    w_pca = svm.coef_ / scaler.scale_
    return w_pca @ pca.components_, pca


def stability(X_pixels, y, df, n_folds=3):
    """Cosine similarity between weight images fitted on different trips.

    If the model were learning something stable about each city, held-out-trip
    fits would agree. If it is learning trip-specific appearance, they will not.
    """
    per_fold = []
    for k, (train_idx, _) in enumerate(folds(df, "trip")):
        if k >= n_folds:
            break
        W, _ = weight_images(X_pixels[train_idx], y[train_idx])
        per_fold.append(W)

    sims = []
    for i in range(len(per_fold)):
        for j in range(i + 1, len(per_fold)):
            a, b = per_fold[i], per_fold[j]
            cos = (a * b).sum(axis=1) / (
                np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
            sims.append(cos)
    return np.array(sims)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent.parent
    cache = here / "data_private" / "cache"

    df = pd.read_csv(cache / "faces.csv", parse_dates=["taken"]).drop_duplicates("path")
    df = df.reset_index(drop=True)
    encoder = LabelEncoder().fit(df.city)
    y = encoder.transform(df.city)
    X = np.load(cache / "pixels64.npy")

    W, pca = weight_images(X, y)
    np.save(cache / "svm_weight_images.npy", W)

    means = np.stack([X[y == i].mean(axis=0) for i in range(len(encoder.classes_))])
    np.save(cache / "city_mean_images.npy", means)
    print(f"weight images: {W.shape}  ·  city means: {means.shape}")

    sims = stability(X, y, df)
    print("\ncosine similarity between weight images fitted on different trip folds:")
    for i, city in enumerate(encoder.classes_):
        print(f"  {city:14s} {sims[:, i].mean():+.3f}")
    print(f"  {'MEAN':14s} {sims.mean():+.3f}   (1.0 = identical, 0 = unrelated)")
