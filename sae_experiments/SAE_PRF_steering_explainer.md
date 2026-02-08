# SAE PRF Steering (Pseudo‑Relevance Feedback in SAE Space)

This note explains **pseudo‑relevance feedback (PRF)** applied to **sparse autoencoder (SAE)** latent space for steering CLIP retrieval.

## Setup

- Let $q \in \mathbb{R}^d$ be a **CLIP query embedding** (text → CLIP).
- Let $x_i \in \mathbb{R}^d$ be **CLIP image embeddings** in a dataset.
- Retrieval uses cosine similarity (typically with normalized embeddings).
- Let an SAE encoder/decoder map between CLIP space and an interpretable latent space:
  - $z = E(q) \in \mathbb{R}^D$ (SAE latent)
  - $\hat{q} = D(z) \in \mathbb{R}^d$ (decoded CLIP embedding)
- Often we also keep a dataset-level mean latent activation $\mu \in \mathbb{R}^D$ (e.g., `mean_activations.pt`) to work with **residual latents**:
  - $r = z - \mu$

## What “PRF steering” means here

**PRF** treats the **baseline top‑K retrieved images** as if they were relevant (“pseudo‑positives”). The key idea is:

1. Retrieve the top‑$K$ images using the original query embedding $q$.
2. Encode the query and those top‑$K$ images into SAE space.
3. Compute the **average residual direction** of those top‑$K$ images.
4. Modify the query residual latent in that direction for a selected set of features.
5. Decode back to CLIP space and retrieve again.

This avoids having to map words → SAE features directly (which can be brittle for subjective concepts).

## Algorithm (SAE‑space PRF)

Let $\mathcal{I}_K$ be the indices of the baseline top‑$K$ images.

1) **Baseline retrieval**

- $\mathcal{I}_K \leftarrow \text{TopK}\\left(\cos(q, x_i)\right)$

2) **Encode and mean-center**

- Query latent: $z_q = E(q)$, residual $r_q = z_q - \mu$
- Retrieved latents: $z_i = E(x_i)$ for $i \in \mathcal{I}_K$, residuals $r_i = z_i - \mu$

3) **Compute PRF direction**

- Mean residual across pseudo-positives:

$$
\bar{r} = \frac{1}{K} \sum_{i \in \mathcal{I}_K} r_i
$$

4) **Select features**

Choose a set of features $S$ (e.g., the top-`TOP_FEATS` by magnitude):

$$
S = \text{TopMIndices}(|\bar{r}|)
$$

5) **Steer the query in residual space**

For $j \in S$:

$$
(r'_q)_j = (r_q)_j + \alpha \cdot \bar{r}_j
$$

For $j \notin S$, keep $(r'_q)_j = (r_q)_j$.

6) **Decode back to CLIP space**

- $z'_q = r'_q + \mu$
- $q' = D(z'_q)$
- Retrieve with $q'$ to get the post‑steering ranking.

**Interpretation.** $\bar{r}$ is a “what the baseline results have in common” direction in SAE space. Steering moves the query toward that shared latent signature.

## Why SAE space helps

- SAE latents can be **sparse and more interpretable**, so $\bar{r}$ often concentrates on a relatively small set of meaningful features.
- The “feature selection + update” step gives a direct handle on *which* dimensions are being changed and by how much.

## How this relates to classical PRF / Rocchio

The classic information retrieval relevance feedback view (often associated with the **vector space model**) updates a query vector using “relevant” and “non‑relevant” document centroids. A common form is:

$$
q' = \alpha q + \frac{\beta}{|D_r|} \sum_{d \in D_r} d \; - \; \frac{\gamma}{|D_{nr}|} \sum_{d \in D_{nr}} d
$$

- **Pseudo‑relevance feedback (PRF)** is the *blind* variant where $D_r$ is assumed to be the baseline top results.
- In this project, we apply the same spirit **not directly in CLIP space**, but in a learned latent space (SAE residual space), and we often omit the explicit negative term.

So you can view SAE‑PRF as a **Rocchio‑style update** performed on a **sparse latent residual** rather than on the raw embedding.

## Provenance: who introduced it first?

- **Relevance feedback** in the vector space model is classically attributed to the **SMART** retrieval tradition and is widely known via the **Rocchio** feedback formulation (developed and popularized in mid‑20th‑century information retrieval work).
- **Pseudo‑relevance feedback** (also called **blind relevance feedback**) is the later idea of using the top retrieved items as presumed relevant when explicit relevance labels are unavailable.

For citations in a paper, typical foundational references to look up and cite (depending on your venue/style):

- J. J. Rocchio, *Relevance feedback in information retrieval* (often cited via SMART/Salton-era compilations).
- G. Salton and C. Buckley, papers on relevance feedback and automatic query expansion (SMART system lineage).
- For probabilistic language-model-style feedback (related but different), see:
  - V. Lavrenko and W. B. Croft, *Relevance-based language models* ("relevance models"), which influenced later PRF variants.

## Practical knobs (as used in the demo notebook)

- `PRF_K`: how many baseline top images are treated as pseudo-positives.
- `TOP_FEATS`: number of SAE features updated (feature selection by $|\bar{r}|$).
- `SCALE` (or $\alpha$): update strength.
- Optional stabilizers:
  - Normalize $q'$ before retrieval.
  - Clip the update on each feature to avoid extreme shifts.
  - Use a smaller `PRF_K` if the baseline is noisy.

## Common failure modes

- **Query drift**: if baseline top‑K are off-topic, $\bar{r}$ pushes the query further away.
- **Over-steering**: large `SCALE` can collapse diversity or retrieve near-duplicates.
- **Dataset bias**: the SAE mean $\mu$ and the learned features reflect the dataset distribution.

## One-sentence takeaway

SAE‑PRF steering updates a CLIP query by moving it in the SAE residual direction that best summarizes the baseline top‑K retrieved images, giving a principled, interpretable alternative to keyword→feature steering.
