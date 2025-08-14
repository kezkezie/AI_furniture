import os
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel
from ultralytics import YOLO
import faiss

# ==== CONFIGURATION ====
# YOLOv8 model (e.g., 'yolov8n.pt', 'yolov8s.pt')
YOLO_MODEL_NAME = 'yolov8n.pt'
# Hugging Face model for feature extraction (CLIP ViT-B/16)
CLIP_MODEL_NAME = "openai/clip-vit-base-patch16"
# Device: 'cuda' if GPU is available, else 'cpu'
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ==== LOAD MODELS ====
# Load YOLOv8 model
yolo_model = YOLO(YOLO_MODEL_NAME)
yolo_model.to(DEVICE)

# Load CLIP image processor and model
clip_image_processor = AutoImageProcessor.from_pretrained(CLIP_MODEL_NAME)
clip_model = AutoModel.from_pretrained(CLIP_MODEL_NAME).to(DEVICE)
clip_model.eval() # Set model to evaluation mode

# ==== HELPER FUNCTIONS ====

def detect_objects(image_path, confidence_threshold=0.25):
    """
    Detects objects in an image using YOLOv8.
    Returns a list of cropped PIL Images of detected objects.
    """
    img = Image.open(image_path).convert("RGB")
    results = yolo_model(img, verbose=False) # verbose=False to reduce console output
    
    cropped_objects = []
    for result in results:
        for box in result.boxes:
            if box.conf >= confidence_threshold: # Filter by confidence
                xyxy = box.xyxy[0].cpu().numpy().astype(int)
                cropped_img = img.crop((xyxy[0], xyxy[1], xyxy[2], xyxy[3]))
                cropped_objects.append(cropped_img)
    return cropped_objects

def preprocess_image_for_clip(pil_image):
    """
    Preprocesses a PIL image for the CLIP model.
    """
    # The processor handles resizing, normalization, and tensor conversion
    inputs = clip_image_processor(images=pil_image, return_tensors="pt").to(DEVICE)
    return inputs

def extract_embedding(processed_inputs):
    """
    Extracts embedding from preprocessed image inputs using CLIP.
    """
    with torch.no_grad():
        # For CLIP, we typically use image_embeds or pooler_output
        # If using AutoModel, it might give VisionTransformerOutput,
        # from which we can get image_embeds (if it's a CLIP vision model)
        # or last_hidden_state and then pool.
        # For "openai/clip-vit-base-patch16", it's a full CLIP model.
        # We want the image features.
        outputs = clip_model.get_image_features(**processed_inputs)
        embedding = outputs.cpu().numpy() # Shape (1, embedding_dim)
    
    # L2 normalize the embedding (CLIP embeddings are usually pre-normalized, but good practice)
    embedding = embedding / np.linalg.norm(embedding, axis=1, keepdims=True)
    return embedding.squeeze() # Shape (embedding_dim,)


def build_faiss_index(dataset_dir):
    """
    Builds a Faiss index from images in the dataset_dir.
    Returns the Faiss index and a list of corresponding file names.
    """
    dataset_embeddings = []
    dataset_file_names = []
    
    print(f"Building Faiss index for dataset: {dataset_dir}")
    image_files = [f for f in os.listdir(dataset_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    
    for i, file_name in enumerate(image_files):
        file_path = os.path.join(dataset_dir, file_name)
        try:
            img = Image.open(file_path).convert("RGB")
            processed_inputs = preprocess_image_for_clip(img)
            emb = extract_embedding(processed_inputs)
            dataset_embeddings.append(emb)
            dataset_file_names.append(file_name)
            if (i + 1) % 50 == 0 or (i + 1) == len(image_files):
                print(f"  Processed {i+1}/{len(image_files)} images...")
        except Exception as e:
            print(f"Could not process {file_path}: {e}")
            
    if not dataset_embeddings:
        print("No embeddings extracted from the dataset. Exiting.")
        return None, []

    dataset_embeddings_np = np.array(dataset_embeddings).astype('float32')
    embedding_dim = dataset_embeddings_np.shape[1]
    
    # Using IndexFlatIP for cosine similarity (since embeddings are L2 normalized)
    index = faiss.IndexFlatIP(embedding_dim)
    index.add(dataset_embeddings_np)
    
    print(f"Faiss index built with {index.ntotal} embeddings.")
    return index, dataset_file_names

def find_similar_products(query_image_path, faiss_index, dataset_file_names, top_k=5):
    """
    Detects objects in the query image, extracts embeddings,
    and searches the Faiss index for similar products.
    """
    print(f"\nProcessing query image: {query_image_path}")
    detected_pil_objects = detect_objects(query_image_path)

    if not detected_pil_objects:
        print("No objects detected in the query image.")
        return

    print(f"Detected {len(detected_pil_objects)} objects in the query image.")

    all_results = []

    for i, obj_img in enumerate(detected_pil_objects):
        print(f"  Processing detected object #{i+1}...")
        try:
            processed_query_inputs = preprocess_image_for_clip(obj_img)
            query_embedding = extract_embedding(processed_query_inputs)
            query_embedding_np = np.array([query_embedding]).astype('float32')

            # Search in Faiss index
            # D: distances (inner products), I: indices of similar items
            distances, indices = faiss_index.search(query_embedding_np, top_k)
            
            print(f"  Top matches for object #{i+1}:")
            for j in range(len(indices[0])):
                idx = indices[0][j]
                sim = distances[0][j]
                if idx != -1: # faiss returns -1 if less than k results are found
                    file_name = dataset_file_names[idx]
                    print(f"    - {file_name} (Similarity: {sim:.4f})")
                    all_results.append({'query_object_index': i, 'match_file': file_name, 'similarity': sim})
        except Exception as e:
            print(f"    Error processing object #{i+1}: {e}")
    
    return all_results


# ==== USAGE ====
if __name__ == "__main__":
    # Provide paths
    query_image = "photo/aisofa1.jpeg"     # Your query image with objects
    dataset_folder = "./test photos/"       # Folder with standalone product images

    if not os.path.exists(query_image):
        print(f"Query image not found: {query_image}")
        exit()
    if not os.path.isdir(dataset_folder):
        print(f"Dataset folder not found: {dataset_folder}")
        exit()

    # 1. Build Faiss index from the dataset (or load if pre-built)
    # For simplicity, we rebuild it every time. For larger datasets, save/load the index.
    faiss_index, dataset_files = build_faiss_index(dataset_folder)

    if faiss_index:
        # 2. Find similar products for the query image
        results = find_similar_products(query_image, faiss_index, dataset_files, top_k=5)
        # You can further process 'results' if needed
