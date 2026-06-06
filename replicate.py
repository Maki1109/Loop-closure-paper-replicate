import os
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

class HolisticFeatureExtractor:
    def __init__(self, layer_name='conv5'):
        self.model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.layer_name = layer_name
        self.features = None
        
        # Map paper layers to ResNet18 architecture blocks
        layer_mapping = {
            'conv1': self.model.conv1,    # 64 x 112 x 112
            'conv2': self.model.layer1,   # 64 x 56 x 56
            'conv3': self.model.layer2,   # 128 x 28 x 28
            'conv4': self.model.layer3,   # 256 x 14 x 14
            'conv5': self.model.layer4    # 512 x 7 x 7
        }
        
        self.target_layer = layer_mapping[layer_name]
        self.model.eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)
            
        self.target_layer.register_forward_hook(self._hook_fn)
        
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def _hook_fn(self, module, input, output):
        self.features = output.detach().cpu().numpy()

    def extract(self, img_path):
        img = Image.open(img_path).convert('RGB')
        tensor = self.transform(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            self.model(tensor)
        return self.features.flatten()

def post_process_descriptors(X_ref, X_query, gamma, epsilon=1e-4):
    """Calculates SVD projection on the Reference map, applies to both."""
    m_r = X_ref.shape[0]
    
    mean_vector = np.mean(X_ref, axis=0)
    X_ref_centered = X_ref - mean_vector
    X_query_centered = X_query - mean_vector
    
    U_svd, S_svd, Vt = np.linalg.svd(X_ref_centered, full_matrices=False)
    eigenvalues = (S_svd ** 2) / m_r
    
    total_energy = np.sum(eigenvalues)
    cumulative_energy = np.cumsum(eigenvalues)
    k = np.argmax(cumulative_energy / total_energy >= gamma) + 1
    
    U_k = Vt[:k, :].T 
    S_k = eigenvalues[:k]
    
    Y_ref = np.dot(X_ref_centered, U_k)
    Y_query = np.dot(X_query_centered, U_k)
    
    W_ref = np.zeros_like(Y_ref)
    W_query = np.zeros_like(Y_query)
    
    for j in range(k):
        denom = np.sqrt(S_k[j] + epsilon)
        W_ref[:, j] = Y_ref[:, j] / denom
        W_query[:, j] = Y_query[:, j] / denom
        
    return W_ref, W_query

def compute_similarity(W_query, W_ref):
    """Computes raw visual cosine similarities (Time penalty disabled for cross-sequence)."""
    norm_q = np.linalg.norm(W_query, axis=1, keepdims=True) + 1e-6
    norm_r = np.linalg.norm(W_ref, axis=1, keepdims=True) + 1e-6
    return np.dot(W_query / norm_q, (W_ref / norm_r).T)

def evaluate_vpr_metrics(S_matrix, tolerance=2):
    """Standard Visual Place Recognition Evaluation (Max score per query)."""
    m_q = S_matrix.shape[0]
    max_scores = np.max(S_matrix, axis=1)
    best_matches = np.argmax(S_matrix, axis=1)
    
    thresholds = np.sort(np.unique(max_scores))[::-1]
    
    max_recall_100 = 0.0
    best_f1 = 0.0
    precisions, recalls = [], []
    
    for t in thresholds:
        TP, FP = 0, 0
        for i in range(m_q):
            if max_scores[i] >= t:
                # If the highest scoring reference frame is within our tolerance, it's a hit.
                if abs(i - best_matches[i]) <= tolerance:
                    TP += 1
                else:
                    FP += 1
                    
        P = TP / (TP + FP) if (TP + FP) > 0 else 1.0
        R = TP / m_q
        
        precisions.append(P)
        recalls.append(R)
        
        if P == 1.0 and R > max_recall_100:
            max_recall_100 = R
            
        if P + R > 0:
            f1 = 2 * P * R / (P + R)
            if f1 > best_f1:
                best_f1 = f1

    # Calculate AUC
    sorted_indices = np.argsort(recalls)
    auc = np.trapezoid(np.array(precisions)[sorted_indices], np.array(recalls)[sorted_indices])
    
    return max_recall_100 * 100, auc, best_f1

if __name__ == "__main__":
    ref_dir = "data/GardensPoint/day_left"
    query_dir = "data/GardensPoint/day_right"  
    
    valid_exts = ('.jpg', '.jpeg', '.png')
    ref_files = sorted([os.path.join(ref_dir, f) for f in os.listdir(ref_dir) if f.lower().endswith(valid_exts)])
    query_files = sorted([os.path.join(query_dir, f) for f in os.listdir(query_dir) if f.lower().endswith(valid_exts)])
    
    min_frames = min(len(ref_files), len(query_files))
    ref_files, query_files = ref_files[:min_frames], query_files[:min_frames]
    
    layers = ['conv1', 'conv2', 'conv3', 'conv4', 'conv5']
    gammas = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    
    # Dictionaries to store table results
    results_recall = {l: [] for l in layers}
    results_auc = {l: [] for l in layers}
    results_f1 = {l: [] for l in layers}
    
    print("Beginning comprehensive benchmark sweep... (This will take a few minutes)")
    
    for layer in layers:
        print(f"\n[Extracting features for {layer} ...]")
        extractor = HolisticFeatureExtractor(layer_name=layer)
        X_ref_raw = np.array([extractor.extract(f) for f in ref_files])
        X_query_raw = np.array([extractor.extract(f) for f in query_files])
        
        for gamma in gammas:
            W_ref, W_query = post_process_descriptors(X_ref_raw, X_query_raw, gamma)
            S_matrix = compute_similarity(W_query, W_ref)
            
            recall, auc, f1 = evaluate_vpr_metrics(S_matrix, tolerance=2)
            results_recall[layer].append(recall)
            results_auc[layer].append(auc)
            results_f1[layer].append(f1)
            
        # Free up RAM before loading the next massive layer
        del extractor, X_ref_raw, X_query_raw
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # --- PRINT THE PAPER TABLES ---
    def print_table(title, data_dict, format_str):
        print(f"\n=== {title} ===")
        print("Layer   |  0.70  |  0.75  |  0.80  |  0.85  |  0.90  |  0.95")
        print("-" * 62)
        for l in layers:
            row_str = f"{l:<7} | " + " | ".join([format(val, format_str) for val in data_dict[l]])
            print(row_str)

    print_table("TABLE 4: Max Recall at 100% Precision", results_recall, ".2f")
    print_table("TABLE 5: Area Under Curve (AUC)", results_auc, ".2f")
    print_table("TABLE 6: F1-Scores", results_f1, ".2f")