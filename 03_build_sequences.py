"""
03_build_sequences.py
RÔLE : Grouper les images en séquences temporelles pour le LSTM
PRÉREQUIS : Avoir exécuté 02_extract_eyes_mouth.py
ENTRÉE : Images des yeux dans dataset/rois/
SORTIE : Séquences dans dataset/processed/
"""

import os
import cv2
import numpy as np
from sklearn.utils import shuffle

# ==================== CONFIGURATION (CORRIGÉE) ====================
# 👇 CHANGEMENT ICI : Lire depuis rois (yeux extraits)
ROIS_DIR = "dataset/rois"        # ← CHANGÉ : was "dataset/frames"
PROCESSED_DIR = "dataset/processed"
SEQUENCE_LENGTH = 10
TARGET_SIZE = (45, 45)

def load_and_preprocess(img_path):
    """Charge et normalise une image"""
    img = cv2.imread(img_path)
    if img is None:
        return None
    img = cv2.resize(img, TARGET_SIZE)
    img = img.astype('float32') / 255.0
    return img

def create_sequences():
    """Crée les séquences à partir des images"""
    X = []
    y = []
    
    for label_idx, label in enumerate(['alert', 'drowsy']):
        rois_dir = os.path.join(ROIS_DIR, label)
        
        if not os.path.exists(rois_dir):
            print(f"⚠️ Dossier {rois_dir} non trouvé")
            continue
        
        images = sorted([f for f in os.listdir(rois_dir) if f.endswith(('.jpg', '.png', '.jpeg'))])
        
        if len(images) == 0:
            print(f"⚠️ Aucune image trouvée dans {rois_dir}")
            continue
        
        print(f"\n📁 Traitement de {label}: {len(images)} images trouvées")
        
        for i in range(0, len(images) - SEQUENCE_LENGTH + 1, 5):
            sequence = []
            valid = True
            
            for j in range(SEQUENCE_LENGTH):
                img_path = os.path.join(rois_dir, images[i + j])
                img = load_and_preprocess(img_path)
                if img is None:
                    valid = False
                    break
                sequence.append(img)
            
            if valid and len(sequence) == SEQUENCE_LENGTH:
                X.append(sequence)
                y.append(label_idx)
        
        print(f"   ✅ {len(X)} séquences créées pour {label}")
    
    if len(X) == 0:
        print("\n❌ Aucune séquence créée ! Vérifiez vos images.")
        return None, None
    
    X = np.array(X)
    y = np.array(y)
    X, y = shuffle(X, y, random_state=42)
    
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    np.save(os.path.join(PROCESSED_DIR, 'X_sequences.npy'), X)
    np.save(os.path.join(PROCESSED_DIR, 'y_labels.npy'), y)
    
    print(f"\n📊 Statistiques :")
    print(f"   - Séquences : {len(X)}")
    print(f"   - Shape X : {X.shape}")
    print(f"   - Alert : {np.sum(y == 0)}")
    print(f"   - Drowsy : {np.sum(y == 1)}")
    
    return X, y

if __name__ == "__main__":
    print("=" * 50)
    print("03 - CRÉATION DES SÉQUENCES")
    print("=" * 50)
    create_sequences()