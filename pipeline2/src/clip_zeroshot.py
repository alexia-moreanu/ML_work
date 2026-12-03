"""CLIP zero-shot: a model that has never seen a single one of these photos.

Every other model here is trained on the archive, so every one of them can
exploit the archive's structure -- bursts, trips, the fact that each city is
one chapter of a life. CLIP cannot. It was trained on image-caption pairs from
the open web, it sees each photo exactly once at test time, and it has no
opportunity to learn anything about the photographer.

That makes it the external reference point: whatever CLIP scores is roughly
what "actually recognising the place" is worth on this data, with no shortcut
available. It also needs no train/test split at all, which is why it reports a
single number rather than four.

Classification is by cosine similarity between the image embedding and a text
embedding of each candidate city, following Radford et al. (2021) section 3.1.2:

    y_hat = argmax_c  cos( f_image(x), f_text(prompt_c) )

Prompt ensembling (averaging several phrasings per class) is also from that
paper -- it reduces sensitivity to any single wording.

Reference
    Radford, A., Kim, J. W., Hallacy, C., et al. (2021). Learning transferable
    visual models from natural language supervision. ICML.
    Implementation: open_clip (Ilharco et al., 2021), ViT-B/32, laion2b weights.
"""

import sys
import time
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image

MODEL_NAME = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"
BATCH = 64

# The label the pipeline uses -> how a caption writer would name the place.
CITY_NAMES = {
    "berlin": "Berlin, Germany",
    "bucharest": "Bucharest, Romania",
    "buenosaires": "Buenos Aires, Argentina",
    "newyork": "New York City, United States",
    "sanfrancisco": "San Francisco, United States",
    "seoul": "Seoul, South Korea",
    "taipei": "Taipei, Taiwan",
    "vancouver": "Vancouver, Canada",
}

TEMPLATES = [
    "a photo taken in {}",
    "a photo of {}",
    "a street in {}",
    "a holiday snapshot from {}",
]


def text_vectors(model, tokenizer, classes):
    """One averaged, normalised text embedding per city (prompt ensembling)."""
    vectors = []
    for city in classes:
        name = CITY_NAMES[city]
        tokens = tokenizer([t.format(name) for t in TEMPLATES])
        with torch.no_grad():
            emb = model.encode_text(tokens)
        emb = emb / emb.norm(dim=-1, keepdim=True)
        mean = emb.mean(dim=0)
        vectors.append(mean / mean.norm())
    return torch.stack(vectors)


def image_vectors(model, preprocess, paths, cache: Path,
                  chunk=512, deadline_s=None):
    """Normalised image embeddings, cached in chunks so runs can resume."""
    cache.mkdir(parents=True, exist_ok=True)
    paths = list(paths)
    chunks = [(i, paths[i:i + chunk]) for i in range(0, len(paths), chunk)]
    started = time.time()

    for start, group in chunks:
        part = cache / f"clip_{start:06d}.npy"
        if part.exists():
            continue
        feats = []
        for i in range(0, len(group), BATCH):
            batch = torch.stack([
                preprocess(Image.open(p).convert("RGB")) for p in group[i:i + BATCH]
            ])
            with torch.no_grad():
                emb = model.encode_image(batch)
            feats.append((emb / emb.norm(dim=-1, keepdim=True)).numpy())
        np.save(part, np.concatenate(feats))
        print(f"  embedded {start + len(group)}/{len(paths)}", flush=True)
        if deadline_s and time.time() - started > deadline_s:
            print("  deadline reached, rerun to resume", flush=True)
            return None
    return np.concatenate([np.load(cache / f"clip_{s:06d}.npy") for s, _ in chunks])


if __name__ == "__main__":
    here = Path(__file__).resolve().parent.parent
    cache = here / "data_private" / "cache"
    deadline = float(sys.argv[1]) if len(sys.argv) > 1 else None

    df = pd.read_csv(cache / "faces.csv").drop_duplicates("path").reset_index(drop=True)
    classes = list(np.load(cache / "classes.npy", allow_pickle=True))

    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_NAME, pretrained=PRETRAINED)
    model.eval()
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)

    img = image_vectors(model, preprocess, df.path, cache / "clipemb",
                        deadline_s=deadline)
    if img is None:
        sys.exit(0)
    np.save(cache / "clip.npy", img)

    txt = text_vectors(model, tokenizer, classes).numpy()
    preds = (img @ txt.T).argmax(axis=1)
    np.save(cache / "preds" / "clip__zeroshot__none.npy", preds)

    truth = np.searchsorted(classes, df.city.values)
    correct = preds == truth
    print(f"\nCLIP zero-shot (no training, no split)")
    print(f"  overall : {correct.mean():.3f}")
    print(f"  face    : {correct[df.has_face.values].mean():.3f}")
    print(f"  no_face : {correct[~df.has_face.values].mean():.3f}")
    print("\nper city:")
    print(pd.DataFrame({"city": df.city, "correct": correct})
          .groupby("city").correct.mean().round(3).to_string())
