"""
Flask Backend for CLIP-based Image Retrieval with Progressive Pipeline Steering
Enhanced version with per-attribute weights and multi-stage comparison
"""

import os
import json
import base64
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, asdict

import torch
import numpy as np
from flask import Flask, request, jsonify, send_from_directory, send_file
from flask_cors import CORS
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
from groq import Groq

# Initialize Flask app
app = Flask(__name__, static_folder='.')
CORS(app)

# Configuration
PROJECT_DIR = Path(".")
MODEL_NAME = "openai/clip-vit-base-patch32"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TOP_K = 5  # Default for larger images

# Dataset configurations
DATASETS = {
    "flickr": {
        "name": "Flickr Images",
        "images_dir": PROJECT_DIR / "Images",
        "embeddings_file": PROJECT_DIR / "image_embeddings.npz",
        "description": "Flickr image dataset (300 images)"
    },
    "stanford_dogs": {
        "name": "Stanford Dogs",
        "images_dir": PROJECT_DIR / "stanford_dogs_subset",
        "embeddings_file": PROJECT_DIR / "stanford_dogs_embeddings.npz",
        "description": "Stanford Dogs dataset (500 images)"
    },
    "celeba": {
        "name": "CelebA Faces",
        "images_dir": PROJECT_DIR / "celeba_subset",
        "embeddings_file": PROJECT_DIR / "celeba_embeddings.npz",
        "description": "CelebA celebrity faces (80 images)"
    }
}

# Current active dataset
current_dataset = "flickr"
IMAGES_DIR = DATASETS[current_dataset]["images_dir"]
EMBEDDINGS_FILE = DATASETS[current_dataset]["embeddings_file"]

# Initialize Groq client
try:
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    if not GROQ_API_KEY:
        print("⚠️ Warning: GROQ_API_KEY not set. Feedback generation will be disabled.")
        groq_client = None
    else:
        groq_client = Groq(api_key=GROQ_API_KEY)
        print("✅ Groq client initialized")
except Exception as e:
    print(f"⚠️ Warning: Could not initialize Groq client: {e}")
    groq_client = None

# Global variables
model = None
processor = None
image_embeddings = None
image_names = None


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class AttributeWithWeight:
    """Single attribute with weight from LLM."""
    attribute: str
    weight: float  # 0.0 to 1.0 - steering importance
    rationale: str = ""


@dataclass
class AttributeProposal:
    """Complete proposal with per-attribute weights."""
    concept: str
    positive_attributes: List[AttributeWithWeight]
    negative_attributes: List[AttributeWithWeight]
    alpha: float  # Global positive steering strength
    beta: float   # Global negative steering strength
    uncertainty: float = 0.5


# =============================================================================
# MODEL AND EMBEDDING FUNCTIONS
# =============================================================================

def load_clip_model():
    """Load CLIP model and processor."""
    global model, processor
    if model is None or processor is None:
        print(f"🔄 Loading CLIP model: {MODEL_NAME}")
        processor = CLIPProcessor.from_pretrained(MODEL_NAME)
        model = CLIPModel.from_pretrained(MODEL_NAME).to(DEVICE)
        model.eval()
        print(f"✅ CLIP model loaded on {DEVICE}")
    return model, processor


def get_text_embedding(text: str, normalize: bool = True) -> np.ndarray:
    """Extract CLIP embedding from text."""
    model, processor = load_clip_model()
    
    if isinstance(text, str):
        text = [text]
        single = True
    else:
        single = False
    
    inputs = processor(text=text, return_tensors="pt", padding=True).to(DEVICE)
    
    with torch.no_grad():
        text_features = model.get_text_features(**inputs)
        if hasattr(text_features, 'pooler_output'):
            text_features = text_features.pooler_output
        elif hasattr(text_features, 'last_hidden_state'):
            text_features = text_features.last_hidden_state[:, 0, :]
    
    if normalize:
        text_features = text_features / torch.norm(text_features, dim=-1, keepdim=True)
    
    result = text_features[0].cpu().numpy() if single else text_features.cpu().numpy()
    return result


def load_or_compute_embeddings() -> Tuple[np.ndarray, List[str]]:
    """Load precomputed embeddings or compute them."""
    global image_embeddings, image_names
    
    if image_embeddings is not None and image_names is not None:
        return image_embeddings, image_names
    
    if EMBEDDINGS_FILE.exists():
        print(f"📂 Loading embeddings from {EMBEDDINGS_FILE}")
        data = np.load(EMBEDDINGS_FILE, allow_pickle=True)
        image_embeddings = data['embeddings']
        image_names = data['image_names'].tolist()
        print(f"✅ Loaded {len(image_embeddings)} embeddings")
        return image_embeddings, image_names
    
    print("🔄 Computing embeddings...")
    if not IMAGES_DIR.exists():
        raise FileNotFoundError(f"Images directory not found: {IMAGES_DIR}")
    
    model, processor = load_clip_model()
    image_files = list(IMAGES_DIR.glob("*.jpg"))[:500]
    
    embeddings_list = []
    valid_names = []
    batch_size = 16
    
    for i in range(0, len(image_files), batch_size):
        batch_files = image_files[i:i+batch_size]
        batch_images = []
        batch_names = []
        
        for img_path in batch_files:
            try:
                img = Image.open(img_path).convert('RGB')
                batch_images.append(img)
                batch_names.append(img_path.name)
            except Exception as e:
                print(f"⚠️ Error loading {img_path.name}: {e}")
        
        if batch_images:
            inputs = processor(images=batch_images, return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                batch_embeddings = model.get_image_features(**inputs)
                batch_embeddings = batch_embeddings / batch_embeddings.norm(dim=-1, keepdim=True)
            embeddings_list.extend(batch_embeddings.cpu().numpy())
            valid_names.extend(batch_names)
    
    image_embeddings = np.array(embeddings_list)
    image_names = valid_names
    
    np.savez_compressed(EMBEDDINGS_FILE, embeddings=image_embeddings, image_names=np.array(image_names))
    return image_embeddings, image_names


# =============================================================================
# LLM FEEDBACK WITH PER-ATTRIBUTE WEIGHTS
# =============================================================================

def generate_feedback_with_weights(query: str) -> Dict:
    """
    Generate feedback with per-attribute weights from LLM.
    Each attribute gets its own weight indicating importance.
    """
    if groq_client is None:
        return {
            "positive": [
                {"attribute": "sad", "weight": 0.8, "rationale": "Primary emotion"},
                {"attribute": "droopy", "weight": 0.7, "rationale": "Physical indicator"},
                {"attribute": "ashamed", "weight": 0.5, "rationale": "Secondary emotion"}
            ],
            "negative": [
                {"attribute": "happy", "weight": 0.8, "rationale": "Opposite emotion"},
                {"attribute": "playful", "weight": 0.6, "rationale": "Contradicting behavior"},
                {"attribute": "energetic", "weight": 0.5, "rationale": "Contradicting state"}
            ],
            "alpha": 0.4,
            "beta": 0.4
        }
    
    prompt = f"""You are an AI assistant helping to refine an image search query using CLIP embeddings.

User's query: "{query}"

Generate attributes with individual weights for query steering.

Return JSON with this exact format:
{{
    "positive": [
        {{"attribute": "concept1", "weight": 0.8, "rationale": "why this is important"}},
        {{"attribute": "concept2", "weight": 0.6, "rationale": "explanation"}}
    ],
    "negative": [
        {{"attribute": "concept1", "weight": 0.7, "rationale": "why to suppress this"}},
        {{"attribute": "concept2", "weight": 0.5, "rationale": "explanation"}}
    ],
    "alpha": 0.4,
    "beta": 0.4
}}

IMPORTANT:
- weight: 0.0-1.0 indicates how much this specific attribute should influence steering
  - 1.0 = most important attribute
  - 0.5 = moderate importance
  - 0.1 = minor influence
- Provide 3-5 positive and 3-5 negative attributes
- Higher weights for more visually distinctive/important attributes
- Lower weights for supplementary attributes

Return ONLY the JSON object."""

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": "Generate JSON for image search with per-attribute weights."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=800
        )
        
        content = response.choices[0].message.content.strip()
        
        # Clean JSON
        if content.startswith("```json"):
            content = content[7:]
        if content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()
        
        feedback = json.loads(content)
        
        # Validate and ensure structure
        for attr_type in ["positive", "negative"]:
            if attr_type not in feedback or not isinstance(feedback[attr_type], list):
                feedback[attr_type] = []
            for attr in feedback[attr_type]:
                if "weight" not in attr:
                    attr["weight"] = 0.5
                attr["weight"] = max(0.0, min(1.0, float(attr["weight"])))
                if "rationale" not in attr:
                    attr["rationale"] = ""
        
        feedback.setdefault("alpha", 0.4)
        feedback.setdefault("beta", 0.4)
        feedback["alpha"] = max(0.1, min(0.8, float(feedback["alpha"])))
        feedback["beta"] = max(0.1, min(0.8, float(feedback["beta"])))
        
        return feedback
        
    except Exception as e:
        print(f"⚠️ Error generating feedback: {e}")
        return {
            "positive": [{"attribute": "sad", "weight": 0.8, "rationale": ""}],
            "negative": [{"attribute": "happy", "weight": 0.8, "rationale": ""}],
            "alpha": 0.4,
            "beta": 0.4
        }


# =============================================================================
# STEERING METHODS
# =============================================================================

def baseline_retrieval(query_emb: np.ndarray, embeddings: np.ndarray, 
                       image_names: List[str], top_k: int = 5) -> List[Dict]:
    """Pure CLIP retrieval without steering."""
    similarities = embeddings @ query_emb
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    results = []
    for idx in top_indices:
        results.append({
            "image_name": image_names[idx],
            "similarity": float(similarities[idx])
        })
    return results


def linear_steering(query_emb: np.ndarray, positive_attrs: List[Dict], 
                    negative_attrs: List[Dict], alpha: float = 0.4, 
                    beta: float = 0.4) -> np.ndarray:
    """
    Linear steering with per-attribute weights.
    q' = q + α·Σ(w_i·p_i) - β·Σ(w_j·n_j)
    """
    steered = query_emb.copy()
    
    for attr in positive_attrs:
        direction = get_text_embedding(f"a photo of {attr['attribute']}")
        weight = attr.get("weight", 1.0)
        steered = steered + alpha * weight * direction
    
    for attr in negative_attrs:
        direction = get_text_embedding(f"a photo of {attr['attribute']}")
        weight = attr.get("weight", 1.0)
        steered = steered - beta * weight * direction
    
    return steered / np.linalg.norm(steered)


def subspace_steering(query_emb: np.ndarray, positive_attrs: List[Dict],
                      negative_attrs: List[Dict]) -> np.ndarray:
    """
    Contrastive subspace steering.
    Uses PCA-like approach on attribute embeddings.
    """
    # Collect attribute embeddings
    pos_embs = [get_text_embedding(f"a photo of {a['attribute']}") for a in positive_attrs]
    neg_embs = [get_text_embedding(f"a photo of {a['attribute']}") for a in negative_attrs]
    
    if not pos_embs or not neg_embs:
        return query_emb
    
    # Compute centroids
    pos_centroid = np.mean(pos_embs, axis=0)
    neg_centroid = np.mean(neg_embs, axis=0)
    
    # Steering direction: from negative to positive
    direction = pos_centroid - neg_centroid
    direction = direction / np.linalg.norm(direction)
    
    # Apply steering
    alpha = 0.5  # Subspace steering strength
    steered = query_emb + alpha * direction
    
    return steered / np.linalg.norm(steered)


def energy_based_steering(query_emb: np.ndarray, positive_attrs: List[Dict],
                          negative_attrs: List[Dict], n_steps: int = 30,
                          lr: float = 0.05) -> np.ndarray:
    """
    Energy-based steering with gradient descent.
    Minimizes energy function in embedding space.
    """
    steered = query_emb.copy()
    original = query_emb.copy()
    
    pos_embs = [(get_text_embedding(f"a photo of {a['attribute']}"), a.get("weight", 1.0)) 
                for a in positive_attrs]
    neg_embs = [(get_text_embedding(f"a photo of {a['attribute']}"), a.get("weight", 1.0)) 
                for a in negative_attrs]
    
    for _ in range(n_steps):
        grad = np.zeros_like(steered)
        
        # Gradient toward positive concepts (weighted)
        for emb, weight in pos_embs:
            grad -= weight * (emb - steered)
        
        # Gradient away from negative concepts (weighted)
        for emb, weight in neg_embs:
            grad += 0.5 * weight * (emb - steered)
        
        # Regularization
        grad += 0.1 * (steered - original)
        
        steered = steered - lr * grad
    
    return steered / np.linalg.norm(steered)


def weighted_energy_steering(query_emb: np.ndarray, positive_attrs: List[Dict],
                             negative_attrs: List[Dict], n_steps: int = 30,
                             lr: float = 0.05) -> np.ndarray:
    """
    Full weighted energy steering with normalized weights.
    """
    steered = query_emb.copy()
    original = query_emb.copy()
    
    # Extract weights and normalize
    pos_weights = [a.get("weight", 1.0) for a in positive_attrs]
    neg_weights = [a.get("weight", 1.0) for a in negative_attrs]
    
    if sum(pos_weights) > 0:
        pos_weights = [w / sum(pos_weights) * len(pos_weights) for w in pos_weights]
    if sum(neg_weights) > 0:
        neg_weights = [w / sum(neg_weights) * len(neg_weights) for w in neg_weights]
    
    pos_embs = [get_text_embedding(f"a photo of {a['attribute']}") for a in positive_attrs]
    neg_embs = [get_text_embedding(f"a photo of {a['attribute']}") for a in negative_attrs]
    
    for _ in range(n_steps):
        grad = np.zeros_like(steered)
        
        for emb, weight in zip(pos_embs, pos_weights):
            grad -= weight * (emb - steered)
        
        for emb, weight in zip(neg_embs, neg_weights):
            grad += weight * (emb - steered)
        
        grad += 0.1 * (steered - original)
        steered = steered - lr * grad
    
    return steered / np.linalg.norm(steered)


# =============================================================================
# FLASK ROUTES
# =============================================================================

@app.route('/')
def index():
    """Serve the HTML frontend."""
    return send_file('index2.html')


@app.route('/health', methods=['GET'])
def health():
    """Health check."""
    return jsonify({"status": "healthy", "device": DEVICE, "current_dataset": current_dataset})


@app.route('/datasets', methods=['GET'])
def list_datasets():
    """List available datasets."""
    datasets_info = {}
    for key, config in DATASETS.items():
        datasets_info[key] = {
            "name": config["name"],
            "description": config["description"],
            "available": config["embeddings_file"].exists(),
            "images_available": config["images_dir"].exists()
        }
    return jsonify({"current_dataset": current_dataset, "datasets": datasets_info})


@app.route('/datasets/switch', methods=['POST'])
def switch_dataset():
    """Switch dataset."""
    global current_dataset, IMAGES_DIR, EMBEDDINGS_FILE, image_embeddings, image_names
    
    data = request.get_json()
    if not data or 'dataset' not in data:
        return jsonify({"error": "Missing 'dataset' field"}), 400
    
    dataset_key = data['dataset']
    if dataset_key not in DATASETS:
        return jsonify({"error": f"Unknown dataset: {dataset_key}"}), 400
    
    if not DATASETS[dataset_key]["embeddings_file"].exists():
        return jsonify({"error": f"Embeddings not found for {dataset_key}"}), 400
    
    current_dataset = dataset_key
    IMAGES_DIR = DATASETS[current_dataset]["images_dir"]
    EMBEDDINGS_FILE = DATASETS[current_dataset]["embeddings_file"]
    image_embeddings = None
    image_names = None
    
    try:
        load_or_compute_embeddings()
        return jsonify({
            "success": True,
            "current_dataset": current_dataset,
            "name": DATASETS[current_dataset]["name"],
            "num_embeddings": len(image_embeddings) if image_embeddings is not None else 0
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/search', methods=['POST'])
def search():
    """Basic search with LLM feedback."""
    try:
        data = request.get_json()
        if not data or 'query' not in data:
            return jsonify({"error": "Missing 'query' field"}), 400
        
        query = data['query'].strip()
        if not query:
            return jsonify({"error": "Query cannot be empty"}), 400
        
        embeddings, img_names = load_or_compute_embeddings()
        
        # Get feedback with weights
        user_positive = data.get('positive', [])
        user_negative = data.get('negative', [])
        
        if not user_positive and not user_negative:
            feedback = generate_feedback_with_weights(query)
        else:
            # Convert user input to weighted format
            pos_list = []
            for a in user_positive:
                if isinstance(a, str):
                    pos_list.append({"attribute": a, "weight": 0.7, "rationale": ""})
                elif isinstance(a, dict):
                    pos_list.append(a)
            
            neg_list = []
            for a in user_negative:
                if isinstance(a, str):
                    neg_list.append({"attribute": a, "weight": 0.7, "rationale": ""})
                elif isinstance(a, dict):
                    neg_list.append(a)
            
            feedback = {
                "positive": pos_list,
                "negative": neg_list,
                "alpha": data.get('alpha', 0.4),
                "beta": data.get('beta', 0.4)
            }
        
        # Override with user values
        if 'alpha' in data:
            feedback['alpha'] = float(data['alpha'])
        if 'beta' in data:
            feedback['beta'] = float(data['beta'])
        
        top_k = min(50, max(1, int(data.get('top_k', TOP_K))))
        
        # Get query embedding
        query_emb = get_text_embedding(query)
        
        # Apply weighted linear steering
        steered_emb = linear_steering(
            query_emb, 
            feedback['positive'], 
            feedback['negative'],
            feedback['alpha'], 
            feedback['beta']
        )
        
        # Retrieve images
        similarities = embeddings @ steered_emb
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            results.append({
                "image_name": img_names[idx],
                "similarity": float(similarities[idx])
            })
        
        return jsonify({
            "query": query,
            "feedback": feedback,
            "results": results,
            "num_results": len(results)
        })
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route('/search/progressive', methods=['POST'])
def progressive_search():
    """
    Progressive pipeline comparison.
    Returns results from all steering stages for comparison.
    """
    try:
        data = request.get_json()
        if not data or 'query' not in data:
            return jsonify({"error": "Missing 'query' field"}), 400
        
        query = data['query'].strip()
        embeddings, img_names = load_or_compute_embeddings()
        
        # Get feedback with weights
        user_positive = data.get('positive', [])
        user_negative = data.get('negative', [])
        
        if not user_positive and not user_negative:
            feedback = generate_feedback_with_weights(query)
        else:
            # Convert user input to weighted format
            pos_list = []
            for a in user_positive:
                if isinstance(a, str):
                    pos_list.append({"attribute": a, "weight": 0.7})
                elif isinstance(a, dict):
                    pos_list.append(a)
            
            neg_list = []
            for a in user_negative:
                if isinstance(a, str):
                    neg_list.append({"attribute": a, "weight": 0.7})
                elif isinstance(a, dict):
                    neg_list.append(a)
            
            feedback = {
                "positive": pos_list,
                "negative": neg_list,
                "alpha": data.get('alpha', 0.4),
                "beta": data.get('beta', 0.4)
            }
        
        top_k = min(10, max(1, int(data.get('top_k', 5))))
        
        # Get query embedding
        query_emb = get_text_embedding(query)
        
        # Stage 1: Baseline CLIP
        baseline_results = baseline_retrieval(query_emb, embeddings, img_names, top_k)
        baseline_names = [r["image_name"] for r in baseline_results]
        
        # Stage 2: LLM Feedback (Linear Steering)
        llm_emb = linear_steering(query_emb, feedback['positive'], feedback['negative'],
                                   feedback['alpha'], feedback['beta'])
        llm_sims = embeddings @ llm_emb
        llm_indices = np.argsort(llm_sims)[::-1][:top_k]
        llm_results = [{"image_name": img_names[i], "similarity": float(llm_sims[i]),
                        "is_new": img_names[i] not in baseline_names} for i in llm_indices]
        
        # Stage 3: Contrastive Subspace
        subspace_emb = subspace_steering(query_emb, feedback['positive'], feedback['negative'])
        subspace_sims = embeddings @ subspace_emb
        subspace_indices = np.argsort(subspace_sims)[::-1][:top_k]
        subspace_results = [{"image_name": img_names[i], "similarity": float(subspace_sims[i]),
                             "is_new": img_names[i] not in baseline_names} for i in subspace_indices]
        
        # Stage 4: Energy-Based Steering
        energy_emb = energy_based_steering(query_emb, feedback['positive'], feedback['negative'])
        energy_sims = embeddings @ energy_emb
        energy_indices = np.argsort(energy_sims)[::-1][:top_k]
        energy_results = [{"image_name": img_names[i], "similarity": float(energy_sims[i]),
                           "is_new": img_names[i] not in baseline_names} for i in energy_indices]
        
        # Stage 5: Per-Concept Weighting
        weighted_emb = weighted_energy_steering(query_emb, feedback['positive'], feedback['negative'])
        weighted_sims = embeddings @ weighted_emb
        weighted_indices = np.argsort(weighted_sims)[::-1][:top_k]
        weighted_results = [{"image_name": img_names[i], "similarity": float(weighted_sims[i]),
                             "is_new": img_names[i] not in baseline_names} for i in weighted_indices]
        
        return jsonify({
            "query": query,
            "feedback": feedback,
            "stages": {
                "baseline": {
                    "name": "Baseline CLIP",
                    "description": "Pure CLIP retrieval",
                    "results": baseline_results,
                    "avg_similarity": float(np.mean([r["similarity"] for r in baseline_results]))
                },
                "llm_feedback": {
                    "name": "LLM Feedback",
                    "description": "Linear steering with +α·P -β·N",
                    "results": llm_results,
                    "avg_similarity": float(np.mean([r["similarity"] for r in llm_results])),
                    "new_count": sum(1 for r in llm_results if r["is_new"])
                },
                "subspace": {
                    "name": "Contrastive Subspace",
                    "description": "Centroid-based steering",
                    "results": subspace_results,
                    "avg_similarity": float(np.mean([r["similarity"] for r in subspace_results])),
                    "new_count": sum(1 for r in subspace_results if r["is_new"])
                },
                "energy": {
                    "name": "Energy-Based",
                    "description": "Gradient descent optimization",
                    "results": energy_results,
                    "avg_similarity": float(np.mean([r["similarity"] for r in energy_results])),
                    "new_count": sum(1 for r in energy_results if r["is_new"])
                },
                "weighted": {
                    "name": "Per-Concept Weighted",
                    "description": "Weighted energy steering",
                    "results": weighted_results,
                    "avg_similarity": float(np.mean([r["similarity"] for r in weighted_results])),
                    "new_count": sum(1 for r in weighted_results if r["is_new"])
                }
            }
        })
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route('/images/<path:filename>')
def serve_image(filename):
    """Serve images."""
    try:
        current_images_dir = DATASETS[current_dataset]["images_dir"]
        return send_from_directory(str(current_images_dir), filename)
    except Exception as e:
        return jsonify({"error": f"Image not found: {e}"}), 404


if __name__ == '__main__':
    print("🚀 Starting Flask server (Progressive Pipeline)...")
    print(f"📁 Images directory: {IMAGES_DIR.absolute()}")
    print(f"🔧 Device: {DEVICE}")
    print(f"🔑 Groq API: {'✅ Configured' if groq_client else '❌ Not configured'}")
    
    try:
        load_clip_model()
        load_or_compute_embeddings()
        print("✅ Model and embeddings loaded")
    except Exception as e:
        print(f"⚠️ Warning: {e}")
    
    port = int(os.getenv('FLASK_PORT', 5002))
    print(f"🌐 Server starting on http://localhost:{port}")
    app.run(host='0.0.0.0', port=port, debug=True)
