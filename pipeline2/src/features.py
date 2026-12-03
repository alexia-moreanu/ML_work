"""Two ways to turn a photo into a vector.

1. PCA on raw pixels ("eigen-photos"). Follows the eigenfaces treatment in
   VanderPlas, *Python Data Science Handbook*, "In Depth: Principal Component
   Analysis", and the derivation in Richardson (2009) -- both Session 16
   readings. Images are flattened to vectors, PCA finds an orthogonal basis of
   "basis images", and every photo becomes its coordinates in that basis.

2. Frozen MobileNetV2 features. This is the feature-extraction half of the
   Session 20 pre-class work (TensorFlow, "Transfer learning and fine-tuning"):
   load ImageNet weights, drop the classifier head, global-average-pool the
   final conv block to one 1280-d vector per image. Implementation here is
   torchvision's port of the same architecture and the same ImageNet-1k
   weights, used instead of Keras so that CLIP (also torch) does not require a
   second deep-learning framework on the machine.

References
    Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018).
        MobileNetV2: Inverted residuals and linear bottlenecks. CVPR.
    TensorFlow Authors (2023). Transfer learning and fine-tuning.
        https://www.tensorflow.org/tutorials/images/transfer_learning
    VanderPlas, J. (2016). Python Data Science Handbook, ch. 5.9.
    Richardson, M. (2009). Principal Component Analysis.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image
from torchvision import transforms

PCA_PX = 64          # eigen-photos are built at low resolution, like eigenfaces
MOBILENET_PX = 224   # the input size the ImageNet weights expect
BATCH = 64


# --------------------------------------------------------------- raw pixels --
def load_pixels(paths, px=PCA_PX) -> np.ndarray:
    """Flatten every image to one row of RGB values scaled to [0, 1]."""
    rows = [
        np.asarray(Image.open(p).resize((px, px)), dtype=np.float32).ravel() / 255.0
        for p in paths
    ]
    return np.stack(rows)


# ------------------------------------------------------- MobileNetV2 features --
def _mobilenet_backbone():
    """ImageNet MobileNetV2 with the classifier head removed, frozen."""
    weights = torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1
    model = torchvision.models.mobilenet_v2(weights=weights)
    model.classifier = torch.nn.Identity()      # keep the 1280-d pooled features
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


_PREPROCESS = transforms.Compose([
    transforms.Resize((MOBILENET_PX, MOBILENET_PX)),
    transforms.ToTensor(),
    # ImageNet channel statistics, as the pretrained weights expect.
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def mobilenet_embeddings(paths, cache: Path, chunk=512, deadline_s=None) -> np.ndarray:
    """Embed every image. Saved in chunks so a run can be resumed."""
    cache.mkdir(parents=True, exist_ok=True)
    paths = list(paths)
    chunks = [(i, paths[i:i + chunk]) for i in range(0, len(paths), chunk)]
    model, started = None, __import__("time").time()

    for start, group in chunks:
        part = cache / f"mnv2_{start:06d}.npy"
        if part.exists():
            continue
        if model is None:
            model = _mobilenet_backbone()
        feats = []
        for i in range(0, len(group), BATCH):
            batch = torch.stack([
                _PREPROCESS(Image.open(p).convert("RGB")) for p in group[i:i + BATCH]
            ])
            with torch.no_grad():
                feats.append(model(batch).numpy())
        np.save(part, np.concatenate(feats))
        print(f"  embedded {start + len(group)}/{len(paths)}", flush=True)
        if deadline_s and __import__("time").time() - started > deadline_s:
            print("  deadline reached, rerun to resume", flush=True)
            return None

    return np.concatenate([np.load(cache / f"mnv2_{s:06d}.npy") for s, _ in chunks])


if __name__ == "__main__":
    here = Path(__file__).resolve().parent.parent
    cache = here / "data_private" / "cache"
    deadline = float(sys.argv[1]) if len(sys.argv) > 1 else None

    manifest = pd.read_csv(cache / "faces.csv").drop_duplicates("path").reset_index(drop=True)

    emb = mobilenet_embeddings(manifest.path, cache / "mnv2", deadline_s=deadline)
    if emb is None:
        sys.exit(0)
    np.save(cache / "mobilenet.npy", emb)
    print(f"\nMobileNetV2 embeddings: {emb.shape}")

    pix = load_pixels(manifest.path)
    np.save(cache / "pixels64.npy", pix)
    print(f"raw pixels:             {pix.shape}")
