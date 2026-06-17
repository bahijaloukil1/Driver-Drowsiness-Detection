"""
02_extract_eyes_mouth.py
RÔLE : Détecter et extraire les yeux des images
ENTRÉE : Images dans dataset/frames/alert/ et dataset/frames/drowsy/
SORTIE : Images des yeux dans dataset/rois/alert/ et dataset/rois/drowsy/
"""

import os
import cv2
import numpy as np

# ==================== CONFIGURATION ====================
# 👉 Lecture depuis frames, écriture vers rois
FRAME_DIR = "dataset/frames"      # ← Source : vos images originales
OUTPUT_DIR = "dataset/rois"       # ← Destination : yeux extraits
TARGET_SIZE = (45, 45)

def load_cascades():
    """Charge les classificateurs Haar Cascade"""
    print("📂 Chargement des classificateurs...")
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
    
    if face_cascade.empty():
        print("❌ Erreur: haarcascade_frontalface_default.xml non chargé")
    if eye_cascade.empty():
        print("❌ Erreur: haarcascade_eye.xml non chargé")
    
    return face_cascade, eye_cascade

def extract_eyes(image, face_cascade, eye_cascade):
    """Extrait les yeux d'une image et les combine"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    if len(faces) == 0:
        return None
    
    # Prendre le premier visage
    (x, y, w, h) = faces[0]
    face_roi = image[y:y+h, x:x+w]
    face_gray = gray[y:y+h, x:x+w]
    
    # Détection des yeux
    eyes = eye_cascade.detectMultiScale(face_gray, 1.1, 10)
    
    if len(eyes) < 2:
        return None
    
    # Trier les yeux (gauche = x plus petit)
    eyes_sorted = sorted(eyes, key=lambda e: e[0])
    
    # Extraire oeil gauche
    (ex, ey, ew, eh) = eyes_sorted[0]
    if ex >= 0 and ey >= 0 and ew > 0 and eh > 0:
        left_eye = face_roi[ey:ey+eh, ex:ex+ew]
        left_eye = cv2.resize(left_eye, TARGET_SIZE)
    else:
        left_eye = np.zeros((TARGET_SIZE[0], TARGET_SIZE[1], 3), dtype=np.uint8)
    
    # Extraire oeil droit
    (ex, ey, ew, eh) = eyes_sorted[1]
    if ex >= 0 and ey >= 0 and ew > 0 and eh > 0:
        right_eye = face_roi[ey:ey+eh, ex:ex+ew]
        right_eye = cv2.resize(right_eye, TARGET_SIZE)
    else:
        right_eye = np.zeros((TARGET_SIZE[0], TARGET_SIZE[1], 3), dtype=np.uint8)
    
    # Combiner les deux yeux
    combined = np.hstack((left_eye, right_eye))
    combined = cv2.resize(combined, TARGET_SIZE)
    
    return combined

def process_all():
    """Traite toutes les images"""
    print("=" * 50)
    print("02 - EXTRACTION DES YEUX")
    print("=" * 50)
    
    # Charger les classificateurs
    face_cascade, eye_cascade = load_cascades()
    
    # Créer le dossier de sortie
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    total_alert = 0
    total_drowsy = 0
    
    for label in ['alert', 'drowsy']:
        input_dir = os.path.join(FRAME_DIR, label)
        output_dir = os.path.join(OUTPUT_DIR, label)
        os.makedirs(output_dir, exist_ok=True)
        
        if not os.path.exists(input_dir):
            print(f"⚠️ Dossier {input_dir} non trouvé")
            continue
        
        # Récupérer toutes les images
        images = [f for f in os.listdir(input_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        
        if len(images) == 0:
            print(f"⚠️ Aucune image trouvée dans {input_dir}")
            continue
        
        print(f"\n📁 Traitement de {label}: {len(images)} images trouvées")
        
        success_count = 0
        for i, img_file in enumerate(images):
            img_path = os.path.join(input_dir, img_file)
            img = cv2.imread(img_path)
            
            if img is None:
                print(f"   ⚠️ Impossible de lire: {img_file}")
                continue
            
            eyes = extract_eyes(img, face_cascade, eye_cascade)
            
            if eyes is not None:
                output_path = os.path.join(output_dir, img_file)
                cv2.imwrite(output_path, eyes)
                success_count += 1
            
            # Afficher la progression
            if (i + 1) % 100 == 0:
                print(f"   Progression: {i+1}/{len(images)}")
        
        print(f"✅ {label} : {success_count}/{len(images)} images traitées avec succès")
        
        if label == 'alert':
            total_alert = success_count
        else:
            total_drowsy = success_count
    
    print(f"\n📊 RÉSUMÉ:")
    print(f"   Alert: {total_alert} images d'yeux extraites")
    print(f"   Drowsy: {total_drowsy} images d'yeux extraites")
    print(f"   Total: {total_alert + total_drowsy} images")
    print("\n🎉 Extraction des yeux terminée !")

if __name__ == "__main__":
    process_all()