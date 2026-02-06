"""
Flask Backend for CLIP-based Image Retrieval with Groq-Generated Feedback
"""

import os
import json
import base64
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import torch
import numpy as np
from flask import Flask, request, jsonify, send_from_directory, send_file
from flask_cors import CORS
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
from groq import Groq

# Initialize Flask app
app = Flask(__name__, static_folder='.')
CORS(app)  # Enable CORS for frontend

# Configuration
PROJECT_DIR = Path(".")
MODEL_NAME = "openai/clip-vit-base-patch32"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TOP_K = 10  # Default, can be overridden by user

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

# Initialize Groq client (set GROQ_API_KEY environment variable)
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

# Global variables for model and embeddings
model = None
processor = None
image_embeddings = None
image_names = None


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
    """
    Extract CLIP embedding from a text string.
    
    Args:
        text: String or list of strings
        normalize: If True, L2-normalize the embedding
    
    Returns:
        numpy array of shape (512,) for single text
    """
    model, processor = load_clip_model()
    
    # Handle single string
    if isinstance(text, str):
        text = [text]
        single = True
    else:
        single = False
    
    # Process text
    inputs = processor(text=text, return_tensors="pt", padding=True).to(DEVICE)
    
    # Get embedding
    with torch.no_grad():
        text_features = model.get_text_features(**inputs)
        
        # Handle case where output might be a BaseModelOutputWithPooling
        if hasattr(text_features, 'pooler_output'):
            text_features = text_features.pooler_output
        elif hasattr(text_features, 'last_hidden_state'):
            # Use the [CLS] token embedding (first token)
            text_features = text_features.last_hidden_state[:, 0, :]
        # Otherwise assume it's already a tensor
    
    # Normalize if requested
    if normalize:
        # Use torch.norm for proper tensor normalization
        text_features = text_features / torch.norm(text_features, dim=-1, keepdim=True)
    
    result = text_features[0].cpu().numpy() if single else text_features.cpu().numpy()
    return result


def load_or_compute_embeddings() -> Tuple[np.ndarray, List[str]]:
    """
    Load precomputed embeddings or compute them if they don't exist.
    
    Returns:
        embeddings: numpy array of shape (N, 512)
        image_names: list of image filenames
    """
    global image_embeddings, image_names
    
    if image_embeddings is not None and image_names is not None:
        return image_embeddings, image_names
    
    # Try to load existing embeddings
    if EMBEDDINGS_FILE.exists():
        print(f"📂 Loading existing embeddings from {EMBEDDINGS_FILE}")
        data = np.load(EMBEDDINGS_FILE, allow_pickle=True)
        image_embeddings = data['embeddings']
        image_names = data['image_names'].tolist()
        print(f"✅ Loaded {len(image_embeddings)} embeddings")
        return image_embeddings, image_names
    
    # Compute embeddings if they don't exist
    print("🔄 Computing embeddings (this may take a few minutes)...")
    if not IMAGES_DIR.exists():
        raise FileNotFoundError(f"Images directory not found: {IMAGES_DIR}")
    
    model, processor = load_clip_model()
    
    image_files = list(IMAGES_DIR.glob("*.jpg"))
    if not image_files:
        raise FileNotFoundError(f"No images found in {IMAGES_DIR}")
    
    # Limit to first 500 images for faster computation
    image_files = image_files[:500]
    print(f"Processing {len(image_files)} images...")
    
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
                continue
        
        if batch_images:
            # Process batch
            inputs = processor(images=batch_images, return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                batch_embeddings = model.get_image_features(**inputs)
                batch_embeddings = batch_embeddings / batch_embeddings.norm(dim=-1, keepdim=True)
            
            embeddings_list.extend(batch_embeddings.cpu().numpy())
            valid_names.extend(batch_names)
        
        if (i // batch_size + 1) % 10 == 0:
            print(f"   Processed {min(i + batch_size, len(image_files))}/{len(image_files)} images...")
    
    image_embeddings = np.array(embeddings_list)
    image_names = valid_names
    
    # Save embeddings
    np.savez_compressed(
        EMBEDDINGS_FILE,
        embeddings=image_embeddings,
        image_names=np.array(image_names)
    )
    print(f"✅ Saved embeddings to {EMBEDDINGS_FILE}")
    
    return image_embeddings, image_names


def generate_feedback_with_groq(query: str) -> Dict:
    """
    Use Groq to generate positive/negative feedback concepts and alpha/beta values.
    
    Args:
        query: User's search query (e.g., "a guilty dog")
    
    Returns:
        Dictionary with 'positive', 'negative', 'alpha', 'beta'
    """
    if groq_client is None:
        # Fallback to default values if Groq is not available
        return {
            "positive": ["sad", "droopy", "ashamed"],
            "negative": ["happy", "playful", "energetic"],
            "alpha": 0.4,
            "beta": 0.4
        }
    
    prompt = f"""You are an AI assistant helping to refine an image search query using CLIP embeddings.

User's query: "{query}"

Your task is to generate:
1. Positive concepts (3-5 short phrases) that should be emphasized to better match the user's intent
2. Negative concepts (3-5 short phrases) that should be suppressed
3. Alpha value (0.2-0.6) - strength of positive steering
4. Beta value (0.2-0.6) - strength of negative steering

Return your response as a JSON object with this exact format:
{{
    "positive": ["concept1", "concept2", "concept3"],
    "negative": ["concept1", "concept2", "concept3"],
    "alpha": 0.4,
    "beta": 0.4
}}

Make the concepts specific and relevant to the query. For example, if the query is "a guilty dog", 
positive concepts might be: ["sad", "droopy", "ashamed", "looking down"], 
and negative concepts might be: ["happy", "playful", "energetic", "excited"].

Return ONLY the JSON object, no other text."""

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that generates JSON responses for image search refinement."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=500
        )
        
        content = response.choices[0].message.content.strip()
        
        # Try to extract JSON from the response
        if content.startswith("```json"):
            content = content[7:]
        if content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()
        
        feedback = json.loads(content)
        
        # Validate and set defaults - ensure arrays are always lists
        if "positive" not in feedback or not isinstance(feedback.get("positive"), list):
            feedback["positive"] = []
        if "negative" not in feedback or not isinstance(feedback.get("negative"), list):
            feedback["negative"] = []
        feedback.setdefault("alpha", 0.4)
        feedback.setdefault("beta", 0.4)
        
        # Ensure positive and negative are lists (not None or other types)
        feedback["positive"] = list(feedback["positive"]) if feedback["positive"] else []
        feedback["negative"] = list(feedback["negative"]) if feedback["negative"] else []
        
        # Clamp alpha and beta to reasonable ranges
        feedback["alpha"] = max(0.1, min(0.8, float(feedback["alpha"])))
        feedback["beta"] = max(0.1, min(0.8, float(feedback["beta"])))
        
        return feedback
        
    except Exception as e:
        print(f"⚠️ Error generating feedback with Groq: {e}")
        # Fallback to default values
        return {
            "positive": ["sad", "droopy", "ashamed"],
            "negative": ["happy", "playful", "energetic"],
            "alpha": 0.4,
            "beta": 0.4
        }


def steer_query(query_embedding: np.ndarray, positive_concepts: List[str], 
                negative_concepts: List[str], alpha: float = 0.3, beta: float = 0.3) -> np.ndarray:
    """
    Steer a query embedding using positive and negative concepts.
    
    Args:
        query_embedding: Original query embedding (512,) as numpy array
        positive_concepts: List of concept strings to emphasize
        negative_concepts: List of concept strings to suppress
        alpha: Strength of positive steering
        beta: Strength of negative steering
    
    Returns:
        steered_embedding: Modified query embedding (numpy array)
    """
    steered = query_embedding.copy()
    
    # Add positive directions
    for concept in positive_concepts:
        direction = get_text_embedding(f"a photo of {concept}")
        if isinstance(direction, np.ndarray) and direction.ndim == 1:
            steered = steered + alpha * direction
    
    # Subtract negative directions
    for concept in negative_concepts:
        direction = get_text_embedding(f"a photo of {concept}")
        if isinstance(direction, np.ndarray) and direction.ndim == 1:
            steered = steered - beta * direction
    
    # Normalize the result
    steered = steered / np.linalg.norm(steered)
    
    return steered


def retrieve_images(query: str, embeddings: np.ndarray, image_names: List[str],
                    positive: Optional[List[str]] = None, negative: Optional[List[str]] = None,
                    alpha: float = 0.3, beta: float = 0.3, top_k: int = 10) -> List[Dict]:
    """
    Retrieve images using a query, optionally with steering.
    
    Args:
        query: Search query text
        embeddings: Image embeddings array (N, 512)
        image_names: List of image filenames
        positive: Optional list of positive concepts
        negative: Optional list of negative concepts
        alpha: Steering strength for positive concepts
        beta: Steering strength for negative concepts
        top_k: Number of results to return
    
    Returns:
        List of dictionaries with 'image_name', 'similarity', 'image_path'
    """
    # Get original query embedding
    original_query = get_text_embedding(query)
    if isinstance(original_query, np.ndarray) and original_query.ndim == 1:
        query_emb = original_query
    else:
        query_emb = original_query[0] if original_query.ndim > 1 else original_query
    
    # Apply steering if concepts provided
    if positive or negative:
        query_emb = steer_query(query_emb, positive or [], negative or [], alpha, beta)
    
    # Compute similarities
    similarities = embeddings @ query_emb
    
    # Get top-k results
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    # Use the current dataset's images directory
    current_images_dir = DATASETS[current_dataset]["images_dir"]
    
    results = []
    for idx in top_indices:
        img_name = image_names[idx]
        img_path = current_images_dir / img_name
        results.append({
            "image_name": img_name,
            "similarity": float(similarities[idx]),
            "image_path": str(img_path) if img_path.exists() else None
        })
    
    return results


@app.route('/')
def index():
    """Serve the HTML frontend."""
    return send_file('index.html')


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({"status": "healthy", "device": DEVICE, "current_dataset": current_dataset})


@app.route('/datasets', methods=['GET'])
def list_datasets():
    """List all available datasets."""
    datasets_info = {}
    for key, config in DATASETS.items():
        datasets_info[key] = {
            "name": config["name"],
            "description": config["description"],
            "images_dir": str(config["images_dir"]),
            "embeddings_file": str(config["embeddings_file"]),
            "available": config["embeddings_file"].exists(),
            "images_available": config["images_dir"].exists()
        }
    return jsonify({
        "current_dataset": current_dataset,
        "datasets": datasets_info
    })


@app.route('/datasets/switch', methods=['POST'])
def switch_dataset():
    """Switch to a different dataset."""
    global current_dataset, IMAGES_DIR, EMBEDDINGS_FILE, image_embeddings, image_names
    
    data = request.get_json()
    if not data or 'dataset' not in data:
        return jsonify({"error": "Missing 'dataset' field"}), 400
    
    dataset_key = data['dataset']
    if dataset_key not in DATASETS:
        return jsonify({"error": f"Unknown dataset: {dataset_key}. Available: {list(DATASETS.keys())}"}), 400
    
    # Check if embeddings file exists
    if not DATASETS[dataset_key]["embeddings_file"].exists():
        return jsonify({"error": f"Embeddings file not found for {dataset_key}. Please compute embeddings first."}), 400
    
    # Switch dataset
    current_dataset = dataset_key
    IMAGES_DIR = DATASETS[current_dataset]["images_dir"]
    EMBEDDINGS_FILE = DATASETS[current_dataset]["embeddings_file"]
    
    # Reset cached embeddings to force reload
    image_embeddings = None
    image_names = None
    
    # Load the new embeddings
    try:
        load_or_compute_embeddings()
        print(f"✅ Switched to dataset: {current_dataset}")
        return jsonify({
            "success": True,
            "current_dataset": current_dataset,
            "name": DATASETS[current_dataset]["name"],
            "description": DATASETS[current_dataset]["description"],
            "images_dir": str(IMAGES_DIR),
            "num_embeddings": len(image_embeddings) if image_embeddings is not None else 0
        })
    except Exception as e:
        return jsonify({"error": f"Failed to load dataset: {e}"}), 500


@app.route('/search', methods=['POST'])
def search():
    """
    Main search endpoint.
    
    Request body:
        {
            "query": "a guilty dog",
            "use_groq": true,  # optional, default true
            "positive": [],    # optional, overrides Groq
            "negative": [],    # optional, overrides Groq
            "alpha": 0.4,      # optional, overrides Groq
            "beta": 0.4        # optional, overrides Groq
        }
    
    Response:
        {
            "query": "...",
            "feedback": {
                "positive": [...],
                "negative": [...],
                "alpha": 0.4,
                "beta": 0.4
            },
            "results": [
                {
                    "image_name": "...",
                    "similarity": 0.85,
                    "image_path": "..."
                },
                ...
            ]
        }
    """
    try:
        data = request.get_json()
        if not data or 'query' not in data:
            return jsonify({"error": "Missing 'query' field"}), 400
        
        query = data['query'].strip()
        if not query:
            return jsonify({"error": "Query cannot be empty"}), 400
        
        # Load embeddings
        embeddings, image_names_list = load_or_compute_embeddings()
        
        # Check if user provided feedback
        user_provided_positive = data.get('positive', [])
        user_provided_negative = data.get('negative', [])
        has_user_feedback = len(user_provided_positive) > 0 or len(user_provided_negative) > 0
        
        print(f"🔍 Debug: user_provided_positive={user_provided_positive}, user_provided_negative={user_provided_negative}")
        print(f"🔍 Debug: has_user_feedback={has_user_feedback}, groq_client={'available' if groq_client else 'None'}")
        
        # Generate feedback using Groq only if user hasn't provided any
        use_groq = data.get('use_groq', True) and not has_user_feedback
        
        if use_groq and groq_client:
            feedback = generate_feedback_with_groq(query)
            print(f"🤖 Groq generated feedback: {feedback}")
        elif has_user_feedback:
            # User provided feedback, use it
            feedback = {
                "positive": user_provided_positive,
                "negative": user_provided_negative,
                "alpha": data.get('alpha', 0.4),
                "beta": data.get('beta', 0.4)
            }
            print(f"📝 Using user-provided feedback: {feedback}")
        else:
            # No Groq and no user feedback - use defaults
            feedback = {
                "positive": ["sad", "droopy", "ashamed"],
                "negative": ["happy", "playful", "energetic"],
                "alpha": data.get('alpha', 0.4),
                "beta": data.get('beta', 0.4)
            }
            print(f"⚠️ Using default feedback (Groq not available): {feedback}")
        
        # Only override with user-provided values if they are non-empty (overrides Groq)
        if 'positive' in data and isinstance(data['positive'], list) and len(data['positive']) > 0:
            feedback['positive'] = data['positive']
        if 'negative' in data and isinstance(data['negative'], list) and len(data['negative']) > 0:
            feedback['negative'] = data['negative']
        if 'alpha' in data:
            feedback['alpha'] = float(data['alpha'])
        if 'beta' in data:
            feedback['beta'] = float(data['beta'])
        
        # Ensure feedback arrays are always lists (never None)
        if not isinstance(feedback.get('positive'), list):
            feedback['positive'] = []
        if not isinstance(feedback.get('negative'), list):
            feedback['negative'] = []
        
        # Get top_k parameter with validation
        top_k = data.get('top_k', TOP_K)
        try:
            top_k = int(top_k)
            # Clamp between 1 and 50
            top_k = max(1, min(50, top_k))
        except (ValueError, TypeError):
            top_k = TOP_K
        
        # Retrieve images
        results = retrieve_images(
            query,
            embeddings,
            image_names_list,
            positive=feedback['positive'],
            negative=feedback['negative'],
            alpha=feedback['alpha'],
            beta=feedback['beta'],
            top_k=top_k
        )
        
        # Debug print
        print(f"📤 Returning feedback: positive={feedback['positive']}, negative={feedback['negative']}")
        
        return jsonify({
            "query": query,
            "feedback": feedback,
            "results": results,
            "num_results": len(results)
        })
        
    except Exception as e:
        print(f"❌ Error in /search endpoint: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route('/images/<path:filename>')
def serve_image(filename):
    """Serve images from the current dataset's Images directory."""
    try:
        # Use the current dataset's images directory
        current_images_dir = DATASETS[current_dataset]["images_dir"]
        return send_from_directory(str(current_images_dir), filename)
    except Exception as e:
        return jsonify({"error": f"Image not found: {e}"}), 404


@app.route('/encode_image', methods=['POST'])
def encode_image():
    """
    Helper endpoint to encode an image to base64 for frontend display.
    
    Request body:
        {
            "image_path": "Images/123.jpg"
        }
    """
    try:
        data = request.get_json()
        if not data or 'image_path' not in data:
            return jsonify({"error": "Missing 'image_path' field"}), 400
        
        image_path = Path(data['image_path'])
        if not image_path.exists():
            return jsonify({"error": f"Image not found: {image_path}"}), 404
        
        # Read and encode image
        with open(image_path, 'rb') as f:
            image_data = f.read()
            image_base64 = base64.b64encode(image_data).decode('utf-8')
        
        return jsonify({
            "image_path": str(image_path),
            "image_base64": image_base64,
            "mime_type": "image/jpeg"
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    print("🚀 Starting Flask server...")
    print(f"📁 Images directory: {IMAGES_DIR.absolute()}")
    print(f"💾 Embeddings file: {EMBEDDINGS_FILE.absolute()}")
    print(f"🔧 Device: {DEVICE}")
    print(f"🔑 Groq API: {'✅ Configured' if groq_client else '❌ Not configured'}")
    
    # Pre-load model and embeddings
    try:
        load_clip_model()
        load_or_compute_embeddings()
        print("✅ Model and embeddings loaded successfully")
    except Exception as e:
        print(f"⚠️ Warning: Could not pre-load: {e}")
        print("   Will load on first request")
    
    # Use port from environment variable or default to 5001 (5000 is often used by AirPlay on macOS)
    port = int(os.getenv('FLASK_PORT', 5001))
    print(f"🌐 Server starting on http://localhost:{port}")
    print(f"   (Change port by setting FLASK_PORT environment variable)")
    
    app.run(host='0.0.0.0', port=port, debug=True)

