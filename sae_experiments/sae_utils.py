"""
SAE-Based Steering Utilities

Shared functions for loading pretrained MSAE models, embedding datasets with
ViT-B/16, steering in SAE latent space, and computing experiment metrics.
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
from tqdm import tqdm

# Add MSAE code to path
MSAE_DIR = Path(__file__).parent.parent / "heirarchical" / "MSAE"
sys.path.insert(0, str(MSAE_DIR))

from sae import SAE

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).parent.parent
QUERIES_DIR = PROJECT_ROOT / "queries"
DATA_DIR = PROJECT_ROOT / "data"
SAE_EXPERIMENTS_DIR = Path(__file__).parent

OPENAI_CLIP_MODEL_NAME = "ViT-B/16"

# Pretrained SAE config (ViT-B/16, 4096 latents, TopKReLU k=64, RW)
SAE_HF_REPO = "WolodjaZ/MSAE"
SAE_WEIGHTS_PATH = "ViT-B_16/centered/4096_512_TopKReLU_64_RW_False_False_0.0_cc3m_ViT-B~16_train_image_2905936_512.pth"
CONCEPT_INTERPRETER_PATH = (
    "ViT-B_16/centered/Concept_Interpreter_4096_512_TopKReLU_64_RW_False_False_0.0_cc3m_ViT-B~16_train_image_2905936_512_disect_ViT-B~16_-1_text_20000_512.npy"
)
VOCAB_FILE = MSAE_DIR / "vocab" / "clip_disect_20k.txt"

DATASET_CONFIGS = {
    "flickr8k": {
        "image_dir": DATA_DIR / "flickr8k_subset",
        "old_embeddings": PROJECT_ROOT / "image_embeddings.npz",
        "new_embeddings": SAE_EXPERIMENTS_DIR / "flickr8k_vit_b16_embeddings.npz",
    },
    "celeba": {
        # Prefer the subset used by the existing project embeddings if present.
        "image_dir": PROJECT_ROOT / "celeba_subset" if (PROJECT_ROOT / "celeba_subset").exists() else DATA_DIR / "celeba_subset",
        "old_embeddings": PROJECT_ROOT / "celeba_embeddings.npz",
        "new_embeddings": SAE_EXPERIMENTS_DIR / "celeba_vit_b16_embeddings.npz",
    },
    "stanford_dogs": {
        "image_dir": DATA_DIR / "stanford_dogs_subset" if (DATA_DIR / "stanford_dogs_subset").exists() else PROJECT_ROOT / "stanford_dogs_subset",
        "old_embeddings": PROJECT_ROOT / "stanford_dogs_embeddings.npz",
        "new_embeddings": SAE_EXPERIMENTS_DIR / "stanford_dogs_vit_b16_embeddings.npz",
    },
}

# ---------------------------------------------------------------------------
# CLIP Embedding
# ---------------------------------------------------------------------------


def get_clip_model(device=None):
    """Load OpenAI CLIP ViT-B/16 (matches the embedding space used by pretrained MSAE).

    Returns:
        (model, preprocess, device)
    """
    try:
        import clip  # OpenAI CLIP
    except ImportError as e:
        raise ImportError(
            "OpenAI CLIP is required for these experiments (MSAE is trained on OpenAI CLIP embeddings). "
            'Install with: `uv add "clip @ git+https://github.com/openai/CLIP.git"`'
        ) from e

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load(OPENAI_CLIP_MODEL_NAME, device=device, jit=False)
    model.eval()
    return model, preprocess, device


def embed_images(image_paths, model, preprocess, device, batch_size=32):
    """Embed a list of image paths using OpenAI CLIP ViT-B/16.

    Note: Do NOT L2-normalize here. The pretrained MSAE checkpoints were trained
    on raw OpenAI CLIP embeddings.

    Returns:
        np.ndarray of shape (N, 512) (float32)
    """
    all_embeddings = []
    for i in tqdm(range(0, len(image_paths), batch_size), desc="Embedding images"):
        batch_paths = image_paths[i : i + batch_size]
        images = [preprocess(Image.open(p).convert("RGB")) for p in batch_paths]
        image_tensor = torch.stack(images, dim=0).to(device)
        with torch.no_grad():
            feats = model.encode_image(image_tensor)
        all_embeddings.append(feats.detach().float().cpu().numpy())
    return np.concatenate(all_embeddings, axis=0).astype(np.float32)


def embed_texts(texts, model, _unused_processor, device):
    """Embed a list of text strings using OpenAI CLIP ViT-B/16.

    Note: Do NOT L2-normalize here; match MSAE training distribution.

    Returns:
        np.ndarray of shape (N, 512) (float32)
    """
    try:
        import clip
    except ImportError as e:
        raise ImportError('OpenAI CLIP is required. Install with: `uv add "clip @ git+https://github.com/openai/CLIP.git"`') from e
    tokens = clip.tokenize(texts, truncate=True).to(device)
    with torch.no_grad():
        feats = model.encode_text(tokens)
    return feats.detach().float().cpu().numpy().astype(np.float32)


def embed_single_text(text, model, processor, device):
    """Embed a single text query. Returns (1, 512) numpy array."""
    return embed_texts([text], model, processor, device)


# ---------------------------------------------------------------------------
# Dataset I/O
# ---------------------------------------------------------------------------


def save_embeddings(path, image_names, embeddings):
    """Save embeddings in the project's .npz convention."""
    np.savez_compressed(str(path), image_names=np.array(image_names), embeddings=embeddings)
    print(f"Saved {len(image_names)} embeddings to {path}")


def load_embeddings(path):
    """Load embeddings from .npz file.

    Returns:
        (image_names: list[str], embeddings: np.ndarray (N, 512))
    """
    data = np.load(str(path), allow_pickle=True)
    return list(data["image_names"]), data["embeddings"]


def load_queries(dataset_name):
    """Load objective and subjective queries for a dataset.

    Returns:
        dict with keys 'objective' and 'subjective', each a list of strings.
    """
    path = QUERIES_DIR / f"{dataset_name}.json"
    with open(path) as f:
        return json.load(f)


def get_image_paths(dataset_name):
    """Get sorted list of image paths for a dataset from existing embeddings."""
    cfg = DATASET_CONFIGS[dataset_name]
    old_emb_path = cfg["old_embeddings"]
    if old_emb_path.exists():
        names, _ = load_embeddings(old_emb_path)
        img_dir = cfg["image_dir"]
        # Try to resolve full paths
        paths = []
        for name in names:
            # Handle both relative and absolute stored names
            candidate = Path(name)
            if candidate.exists():
                paths.append(str(candidate))
            elif (img_dir / candidate.name).exists():
                paths.append(str(img_dir / candidate.name))
            elif (img_dir / name).exists():
                paths.append(str(img_dir / name))
            else:
                paths.append(str(name))
        return paths, names
    raise FileNotFoundError(f"No existing embeddings found at {old_emb_path}")


# ---------------------------------------------------------------------------
# Pretrained SAE Loading
# ---------------------------------------------------------------------------


def download_sae_weights(force=False):
    """Download pretrained SAE weights and concept interpreter from HuggingFace.

    Returns:
        (sae_weights_local_path, concept_interpreter_local_path)
    """
    from huggingface_hub import hf_hub_download

    weights_path = hf_hub_download(repo_id=SAE_HF_REPO, filename=SAE_WEIGHTS_PATH)
    concept_path = hf_hub_download(repo_id=SAE_HF_REPO, filename=CONCEPT_INTERPRETER_PATH)
    return weights_path, concept_path


def load_sae(weights_path=None):
    """Load the pretrained SAE model using the MSAE code's SAE wrapper.

    Returns:
        SAE model (on CPU by default).
    """
    if weights_path is None:
        weights_path, _ = download_sae_weights()
    # MSAE's load_model parses config from the filename using path.split("/"),
    # which breaks on Windows backslash paths. Normalize to forward slashes.
    weights_path = str(weights_path).replace("\\", "/")
    # The MSAE checkpoint contains numpy scalar objects. PyTorch 2.6+ defaults
    # weights_only=True which rejects these. Allow numpy globals before loading.
    import numpy as np

    torch.serialization.add_safe_globals([np.core.multiarray.scalar, np.dtype, np.dtypes.Float64DType])
    sae_model = SAE(weights_path)
    # Move model + buffers to a consistent device.
    sae_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sae_model = sae_model.to(sae_device)
    sae_model.eval()
    return sae_model


def load_concept_interpreter(concept_path=None):
    """Load the concept interpreter matrix and vocabulary names.

    Returns:
        (concept_scores: np.ndarray (20000, 4096), vocab_names: list[str])
    """
    if concept_path is None:
        _, concept_path = download_sae_weights()
    concept_scores = np.load(concept_path)
    with open(VOCAB_FILE) as f:
        vocab_names = [line.strip() for line in f.readlines()]
    return concept_scores, vocab_names


# ---------------------------------------------------------------------------
# SAE Encoding / Decoding
# ---------------------------------------------------------------------------


def sae_encode(sae_model, embeddings):
    """Encode CLIP embeddings through the SAE.

    Args:
        sae_model: loaded SAE model
        embeddings: np.ndarray (N, 512) or torch.Tensor

    Returns:
        latents: torch.Tensor (N, 4096)
    """
    if isinstance(embeddings, np.ndarray):
        embeddings = torch.from_numpy(embeddings).float()
    # Ensure embeddings live on the same device as the SAE model.
    sae_device = sae_model.mean.device
    embeddings = embeddings.to(sae_device)
    with torch.no_grad():
        _, full_latents = sae_model.encode(embeddings)
    # Return on CPU for easier downstream metric computation.
    return full_latents.detach().cpu()


def sae_decode(sae_model, latents):
    """Decode SAE latents back to CLIP embedding space.

    Args:
        sae_model: loaded SAE model
        latents: torch.Tensor (N, n_latents)

    Returns:
        reconstructed: np.ndarray (N, 512), L2-normalized
    """
    # Decode on the model device.
    sae_device = sae_model.mean.device
    if isinstance(latents, np.ndarray):
        latents = torch.from_numpy(latents).float()
    latents = latents.to(sae_device)
    with torch.no_grad():
        reconstructed = sae_model.model.decode(latents)
        reconstructed = sae_model.postprocess(reconstructed)
    recon_np = reconstructed.cpu().numpy().astype(np.float32)
    return recon_np


def sae_reconstruct(sae_model, embeddings):
    """Full encode-decode roundtrip.

    Returns:
        (reconstructed: np.ndarray (N,512), latents: torch.Tensor (N,4096))
    """
    latents = sae_encode(sae_model, embeddings)
    reconstructed = sae_decode(sae_model, latents)
    return reconstructed, latents


# ---------------------------------------------------------------------------
# SAE Reconstruction Metrics
# ---------------------------------------------------------------------------


def reconstruction_metrics(original, reconstructed):
    """Compute reconstruction quality metrics.

    Args:
        original: np.ndarray (N, 512)
        reconstructed: np.ndarray (N, 512)

    Returns:
        dict with cosine_similarity, fvu, mse (all averaged over N)
    """
    orig_t = torch.from_numpy(original).float()
    recon_t = torch.from_numpy(reconstructed).float()

    cos_sim = F.cosine_similarity(orig_t, recon_t, dim=-1).mean().item()
    mse = ((orig_t - recon_t) ** 2).mean().item()
    # Fraction of Variance Unexplained
    residual_var = ((orig_t - recon_t) ** 2).mean(dim=-1)
    total_var = orig_t.var(dim=-1)
    fvu = (residual_var / (total_var + 1e-8)).mean().item()

    return {"cosine_similarity": cos_sim, "fvu": fvu, "mse": mse}


def sparsity_metrics(latents):
    """Compute sparsity metrics for SAE latents.

    Args:
        latents: torch.Tensor (N, n_latents)

    Returns:
        dict with l0_sparsity (fraction of zeros), active_per_sample (mean # active)
    """
    l0 = (latents == 0).float().mean().item()
    active = (latents != 0).float().sum(dim=-1).mean().item()
    return {"l0_sparsity": l0, "mean_active_per_sample": active}


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


def retrieve(query_embedding, image_embeddings, top_k=10):
    """Cosine similarity retrieval.

    Args:
        query_embedding: np.ndarray (1, 512) or (512,)
        image_embeddings: np.ndarray (N, 512)
        top_k: number of results

    Returns:
        (indices: np.ndarray (top_k,), scores: np.ndarray (top_k,))
    """
    q = query_embedding.reshape(1, -1)
    # Normalize
    q = q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-8)
    emb = image_embeddings / (np.linalg.norm(image_embeddings, axis=-1, keepdims=True) + 1e-8)
    scores = (q @ emb.T).flatten()
    # np.argsort(...)[::-1] creates a negative-stride view, which PyTorch cannot
    # convert to a tensor when used for indexing. Make results contiguous.
    top_indices = np.argsort(scores)[::-1][:top_k].copy()
    top_scores = scores[top_indices].copy()
    return top_indices, top_scores


# ---------------------------------------------------------------------------
# Concept Interpreter Helpers
# ---------------------------------------------------------------------------


def label_feature(feature_idx, concept_scores, vocab_names, top_k=1):
    """Get the top vocabulary label(s) for a given SAE feature.

    Args:
        feature_idx: int, the SAE neuron index
        concept_scores: np.ndarray (vocab_size, n_latents)
        vocab_names: list[str]
        top_k: number of labels to return

    Returns:
        list of (label, score) tuples
    """
    scores = concept_scores[:, feature_idx]
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(vocab_names[i], float(scores[i])) for i in top_indices]


def label_top_features(latent_vector, concept_scores, vocab_names, top_k=10):
    """Label the top-K most active features in a latent vector.

    Args:
        latent_vector: torch.Tensor (n_latents,) or np.ndarray
        concept_scores: np.ndarray (vocab_size, n_latents)
        vocab_names: list[str]
        top_k: number of features to label

    Returns:
        list of dicts: [{feature_idx, activation, label, label_score}, ...]
    """
    if isinstance(latent_vector, torch.Tensor):
        latent_vector = latent_vector.cpu().numpy()

    top_indices = np.argsort(np.abs(latent_vector))[::-1][:top_k]
    results = []
    for idx in top_indices:
        labels = label_feature(int(idx), concept_scores, vocab_names, top_k=1)
        results.append(
            {
                "feature_idx": int(idx),
                "activation": float(latent_vector[idx]),
                "label": labels[0][0],
                "label_score": labels[0][1],
            }
        )
    return results


def find_features_for_concept(concept_keyword, concept_scores, vocab_names, top_k=3):
    """Find the SAE features most associated with a concept keyword.

    Looks up the keyword in the vocabulary, then finds which SAE features
    have the highest similarity score to that keyword.

    Args:
        concept_keyword: str (e.g., "frown", "smile")
        concept_scores: np.ndarray (vocab_size, n_latents)
        vocab_names: list[str]
        top_k: number of features to return

    Returns:
        list of (feature_idx, score) tuples, or empty list if keyword not found
    """
    # Find the keyword in vocabulary (exact or substring match)
    keyword_lower = concept_keyword.lower()
    exact_idx = None
    partial_indices = []

    for i, name in enumerate(vocab_names):
        if name.lower() == keyword_lower:
            exact_idx = i
            break
        if keyword_lower in name.lower():
            partial_indices.append(i)

    if exact_idx is not None:
        vocab_idx = exact_idx
    elif partial_indices:
        vocab_idx = partial_indices[0]
    else:
        return []

    scores = concept_scores[vocab_idx, :]
    top_features = np.argsort(scores)[::-1][:top_k]
    return [(int(f), float(scores[f])) for f in top_features]


def find_features_for_concepts(concept_keywords, concept_scores, vocab_names, top_k_per=2):
    """Find SAE features for a list of concept keywords, deduplicated.

    Returns:
        list of unique feature indices
    """
    features = set()
    for kw in concept_keywords:
        for feat_idx, score in find_features_for_concept(kw, concept_scores, vocab_names, top_k=top_k_per):
            if score > 0.0:  # Only include positively correlated features
                features.add(feat_idx)
    return sorted(features)


# ---------------------------------------------------------------------------
# Steering
# ---------------------------------------------------------------------------


def steer_clip_space(query_embedding, modifier_embedding, alpha=0.4):
    """Steer a query in raw CLIP embedding space.

    Args:
        query_embedding: np.ndarray (1, 512)
        modifier_embedding: np.ndarray (1, 512) - the concept direction
        alpha: steering strength

    Returns:
        steered_embedding: np.ndarray (1, 512), L2-normalized
    """
    steered = query_embedding + alpha * modifier_embedding
    steered = steered / (np.linalg.norm(steered, axis=-1, keepdims=True) + 1e-8)
    return steered


def steer_sae_space(sae_model, query_embedding, feature_indices, strength=0.5, mean_activations=None):
    """Steer a query by manipulating specific SAE features.

    Args:
        sae_model: loaded SAE model
        query_embedding: np.ndarray (1, 512) or (512,)
        feature_indices: list[int] - SAE neuron indices to amplify
        strength: how much to add to each feature's activation
        mean_activations: torch.Tensor (n_latents,) - dataset mean for centering.
                          If provided, steering is relative to mean.

    Returns:
        steered_embedding: np.ndarray (1, 512), L2-normalized
    """
    q = query_embedding.reshape(1, -1)
    latents = sae_encode(sae_model, q)  # (1, 4096)

    for idx in feature_indices:
        if mean_activations is not None:
            latents[0, idx] = strength + mean_activations[idx].item()
        else:
            latents[0, idx] += strength

    return sae_decode(sae_model, latents)


def steer_sae_space_bidirectional(
    sae_model, query_embedding, amplify_indices, suppress_indices, amplify_strength=2.0, suppress_strength=0.0, mean_activations=None
):
    """Steer by amplifying some features and suppressing others.

    Args:
        sae_model: loaded SAE model
        query_embedding: np.ndarray (1, 512)
        amplify_indices: list[int] - features to increase
        suppress_indices: list[int] - features to decrease/zero out
        amplify_strength: value to set amplified features to
        suppress_strength: value to set suppressed features to
        mean_activations: dataset-level mean activations for centering

    Returns:
        steered_embedding: np.ndarray (1, 512), L2-normalized
    """
    q = query_embedding.reshape(1, -1)
    latents = sae_encode(sae_model, q)

    for idx in amplify_indices:
        if mean_activations is not None:
            latents[0, idx] = amplify_strength + mean_activations[idx].item()
        else:
            latents[0, idx] += amplify_strength

    for idx in suppress_indices:
        if mean_activations is not None:
            latents[0, idx] = mean_activations[idx].item() + suppress_strength
        else:
            latents[0, idx] = suppress_strength

    return sae_decode(sae_model, latents)


def steer_sae_space_prf(
    sae_model,
    query_embedding,
    image_embeddings,
    baseline_indices,
    *,
    mean_activations=None,
    prf_k=10,
    top_feats=32,
    scale=1.0,
    return_debug=False,
):
    """Pseudo-relevance feedback (PRF) steering in SAE space.

    Idea: use the baseline CLIP retrieval top-K images as pseudo-positives,
    extract their dominant SAE feature residuals, then nudge the query's SAE
    latents along those residual directions before decoding back to CLIP space.

    This tends to be more stable than keyword->feature steering because it is
    anchored to the dataset's actual nearest-neighbor region.

    Args:
        sae_model: loaded SAE model
        query_embedding: np.ndarray (1, 512) or (512,)
        image_embeddings: np.ndarray (N, 512)
        baseline_indices: np.ndarray/list of ints (>= prf_k)
        mean_activations: torch.Tensor (n_latents,) for centering (recommended)
        prf_k: number of baseline images to use
        top_feats: number of SAE features to modify (by |mean residual|)
        scale: step size applied to the mean residual on selected features
        return_debug: if True, also return a dict with selected features etc.

    Returns:
        steered_embedding: np.ndarray (1, 512)
        (optional) debug dict
    """
    if isinstance(baseline_indices, np.ndarray):
        idx = baseline_indices
    else:
        idx = np.array(list(baseline_indices), dtype=np.int64)

    prf_k = int(min(prf_k, len(idx)))
    if prf_k <= 0:
        out = query_embedding.reshape(1, -1)
        return (out, {"selected_features": []}) if return_debug else out

    q = query_embedding.reshape(1, -1)
    q_lat = sae_encode(sae_model, q)  # (1, D) on CPU

    top_embs = image_embeddings[idx[:prf_k]]
    top_lat = sae_encode(sae_model, top_embs)  # (K, D) on CPU

    if mean_activations is not None:
        mean = mean_activations.detach().cpu().unsqueeze(0)  # (1, D)
        q_resid = q_lat - mean
        top_resid = top_lat - mean
    else:
        mean = None
        q_resid = q_lat
        top_resid = top_lat

    mean_resid = top_resid.mean(dim=0)  # (D,)
    d = int(mean_resid.numel())
    k = int(min(top_feats, d))

    if k <= 0:
        out = q
        return (out, {"selected_features": []}) if return_debug else out

    selected = torch.topk(mean_resid.abs(), k=k).indices  # (k,)

    q_resid = q_resid.clone()
    q_resid[0, selected] = q_resid[0, selected] + float(scale) * mean_resid[selected]

    if mean is not None:
        steered_lat = q_resid + mean
    else:
        steered_lat = q_resid

    steered = sae_decode(sae_model, steered_lat)
    if return_debug:
        return steered, {
            "selected_features": selected.cpu().tolist(),
            "prf_k": prf_k,
            "top_feats": k,
        }
    return steered


# ---------------------------------------------------------------------------
# Experiment 2: Feature Analysis Metrics
# ---------------------------------------------------------------------------


def compute_feature_overlap(latents, mean_activations):
    """Compute how many SAE features are consistently active across a set of images.

    Args:
        latents: torch.Tensor (N, n_latents) - SAE activations for N images
        mean_activations: torch.Tensor (n_latents,) - dataset-wide mean

    Returns:
        int - number of features active (above mean) in ALL N images
    """
    above_mean = latents > mean_activations.unsqueeze(0)  # (N, D)
    # A feature has overlap if active in every image
    overlap = above_mean.all(dim=0).sum().item()
    return overlap


def compute_feature_variance(latents, mean_activations):
    """Compute mean variance of active features across images.

    Args:
        latents: torch.Tensor (N, n_latents)
        mean_activations: torch.Tensor (n_latents,)

    Returns:
        float - mean variance across features that are active in at least 1 image
    """
    centered = latents - mean_activations.unsqueeze(0)
    active_mask = (latents > 0).any(dim=0)  # features active in at least 1 image
    if active_mask.sum() == 0:
        return 0.0
    variances = centered[:, active_mask].var(dim=0)
    return variances.mean().item()


def compute_subjectivity_score(latents, mean_activations, eps=1e-6):
    """Compute subjectivity score = feature_variance / feature_overlap.

    Higher = more subjective (variable features, low consistency).
    """
    overlap = compute_feature_overlap(latents, mean_activations)
    variance = compute_feature_variance(latents, mean_activations)
    return variance / (overlap + eps)


# ---------------------------------------------------------------------------
# Experiment 4: Personalization Metrics
# ---------------------------------------------------------------------------


def personalization_divergence(indices_a, indices_b):
    """Fraction of top-K results that differ between two profiles.

    Args:
        indices_a, indices_b: np.ndarray of top-K image indices

    Returns:
        float in [0, 1] - 0 means identical, 1 means completely different
    """
    set_a = set(indices_a.tolist())
    set_b = set(indices_b.tolist())
    overlap = len(set_a & set_b)
    total = len(set_a | set_b)
    if total == 0:
        return 0.0
    return 1.0 - (overlap / total)


# ---------------------------------------------------------------------------
# Visualization Helpers
# ---------------------------------------------------------------------------


def display_results_grid(image_paths, indices, scores=None, title="", ncols=5):
    """Display a grid of retrieved images.

    Args:
        image_paths: list[str] - all image paths
        indices: array of indices into image_paths
        scores: optional array of similarity scores
        title: plot title
        ncols: columns in grid
    """
    import matplotlib.pyplot as plt

    n = len(indices)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3 * nrows))
    if nrows == 1:
        axes = [axes] if ncols == 1 else axes
    axes_flat = np.array(axes).flatten()

    for i, ax in enumerate(axes_flat):
        if i < n:
            idx = indices[i]
            img = Image.open(image_paths[idx]).convert("RGB")
            ax.imshow(img)
            label = f"#{idx}"
            if scores is not None:
                label += f" ({scores[i]:.3f})"
            ax.set_title(label, fontsize=8)
        ax.axis("off")

    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    return fig


def plot_feature_bars(feature_labels, activations, title=""):
    """Horizontal bar chart of SAE feature activations with labels."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, max(3, len(feature_labels) * 0.4)))
    y = range(len(feature_labels))
    ax.barh(y, activations)
    ax.set_yticks(y)
    ax.set_yticklabels(feature_labels, fontsize=9)
    ax.set_xlabel("Activation")
    ax.set_title(title)
    ax.invert_yaxis()
    plt.tight_layout()
    return fig
