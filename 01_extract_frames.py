"""
01_extract_frames.py
RÔLE : Convertir les vidéos brutes en images individuelles
PRÉREQUIS : Avoir des vidéos dans dataset/raw_videos/alert et drowsy
ENTRÉE : Vidéos (.mp4, .avi)
SORTIE : Images (.jpg) dans dataset/frames/alert et drowsy
"""

import os
import cv2

# Configuration
VIDEO_DIR = "dataset/raw_videos"
FRAME_DIR = "dataset/frames"
FRAME_INTERVAL = 5  # Prendre 1 image toutes les 5 frames

def extract_frames():
    """Extrait les frames de toutes les vidéos"""
    os.makedirs(FRAME_DIR, exist_ok=True)
    
    for label in ['alert', 'drowsy']:
        video_path = os.path.join(VIDEO_DIR, label)
        output_dir = os.path.join(FRAME_DIR, label)
        os.makedirs(output_dir, exist_ok=True)
        
        if not os.path.exists(video_path):
            print(f"⚠️ Dossier {video_path} non trouvé - création")
            os.makedirs(video_path, exist_ok=True)
            print(f"   Placez vos vidéos dans : {video_path}")
            continue
        
        video_files = [f for f in os.listdir(video_path) if f.endswith(('.mp4', '.avi', '.mov'))]
        
        if len(video_files) == 0:
            print(f"⚠️ Aucune vidéo trouvée dans {video_path}")
            continue
        
        for video_file in video_files:
            cap = cv2.VideoCapture(os.path.join(video_path, video_file))
            frame_count = 0
            saved_count = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame_count % FRAME_INTERVAL == 0:
                    filename = f"{video_file}_frame_{saved_count:05d}.jpg"
                    cv2.imwrite(os.path.join(output_dir, filename), frame)
                    saved_count += 1
                
                frame_count += 1
            
            cap.release()
            print(f"✅ {video_file} : {saved_count} images extraites")
    
    print(f"\n🎉 Extraction terminée !")

if __name__ == "__main__":
    print("=" * 50)
    print("01 - EXTRACTION DES FRAMES")
    print("=" * 50)
    extract_frames()