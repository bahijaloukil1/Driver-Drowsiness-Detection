"""
camera_detection.py
RÔLE : Détection en temps réel de la somnolence via webcam avec MediaPipe
       Cadres : Vert = Visage, Bleu = Yeux, Rouge = Bouche
"""

import cv2
import numpy as np
import tensorflow as tf
import os
import threading
import time

# Importer MediaPipe
import mediapipe as mp

class RealtimeDrowsinessDetector:
    def __init__(self, model_path):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Modèle introuvable : {model_path}")
    
        self.model = tf.keras.models.load_model(model_path)
        print("✅ Modèle chargé")
        
        self.frame_buffer = []
        self.sequence_length = 10
        self.drowsy_counter = 0
        self.alert_threshold = 15
        
        # ========== INITIALISATION MEDIAPIPE ==========
        # Initialiser Face Mesh pour la détection
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Indices des landmarks MediaPipe
        self.LEFT_EYE_INDICES = [33, 133, 159, 145]      # Points pour l'oeil gauche
        self.RIGHT_EYE_INDICES = [362, 263, 386, 374]    # Points pour l'oeil droit
        self.MOUTH_INDICES = [61, 291, 13, 14]           # Points pour la bouche
        
        print("✅ MediaPipe Face Mesh chargé")
    
    def draw_face_bbox(self, frame, face_landmarks):
        """
        Dessine un rectangle autour du visage complet
        """
        h, w = frame.shape[:2]
        
        # Récupérer tous les points du visage
        x_coords = [int(lm.x * w) for lm in face_landmarks.landmark]
        y_coords = [int(lm.y * h) for lm in face_landmarks.landmark]
        
        if x_coords and y_coords:
            x_min = max(0, min(x_coords) - 10)
            x_max = min(w, max(x_coords) + 10)
            y_min = max(0, min(y_coords) - 10)
            y_max = min(h, max(y_coords) + 10)
            
            # Dessiner le rectangle du visage (VERT)
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
            cv2.putText(frame, "Visage", (x_min, y_min - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            return (x_min, y_min, x_max, y_max)
        return None
    
    def draw_eyes_bbox(self, frame, face_landmarks):
        """
        Dessine des rectangles autour des yeux
        """
        h, w = frame.shape[:2]
        eye_count = 0
        
        # Oeil gauche
        left_eye_points = []
        for idx in self.LEFT_EYE_INDICES:
            landmark = face_landmarks.landmark[idx]
            x, y = int(landmark.x * w), int(landmark.y * h)
            left_eye_points.append((x, y))
        
        if left_eye_points:
            x_min = max(0, min(p[0] for p in left_eye_points) - 5)
            x_max = min(w, max(p[0] for p in left_eye_points) + 5)
            y_min = max(0, min(p[1] for p in left_eye_points) - 5)
            y_max = min(h, max(p[1] for p in left_eye_points) + 5)
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)
            cv2.putText(frame, "OEil G", (x_min, y_min - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
            eye_count += 1
        
        # Oeil droit
        right_eye_points = []
        for idx in self.RIGHT_EYE_INDICES:
            landmark = face_landmarks.landmark[idx]
            x, y = int(landmark.x * w), int(landmark.y * h)
            right_eye_points.append((x, y))
        
        if right_eye_points:
            x_min = max(0, min(p[0] for p in right_eye_points) - 5)
            x_max = min(w, max(p[0] for p in right_eye_points) + 5)
            y_min = max(0, min(p[1] for p in right_eye_points) - 5)
            y_max = min(h, max(p[1] for p in right_eye_points) + 5)
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)
            cv2.putText(frame, "OEil D", (x_min, y_min - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
            eye_count += 1
        
        return eye_count
    
    def draw_mouth_bbox(self, frame, face_landmarks):
        """
        Dessine un rectangle autour de la bouche
        """
        h, w = frame.shape[:2]
        
        mouth_points = []
        for idx in self.MOUTH_INDICES:
            landmark = face_landmarks.landmark[idx]
            x, y = int(landmark.x * w), int(landmark.y * h)
            mouth_points.append((x, y))
        
        if mouth_points:
            x_min = max(0, min(p[0] for p in mouth_points) - 10)
            x_max = min(w, max(p[0] for p in mouth_points) + 10)
            y_min = max(0, min(p[1] for p in mouth_points) - 5)
            y_max = min(h, max(p[1] for p in mouth_points) + 10)
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 0, 255), 2)
            cv2.putText(frame, "Bouche", (x_min, y_min - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            return True
        return False
    
    def extract_eyes_img(self, frame, face_landmarks):
        """
        Extrait les yeux pour le modèle CNN+LSTM
        """
        h, w = frame.shape[:2]
        
        # Extraire l'oeil gauche
        left_eye_points = [(int(face_landmarks.landmark[idx].x * w), 
                           int(face_landmarks.landmark[idx].y * h)) 
                          for idx in [33, 133, 159, 145]]
        
        lx_min = max(0, min(p[0] for p in left_eye_points) - 10)
        lx_max = min(w, max(p[0] for p in left_eye_points) + 10)
        ly_min = max(0, min(p[1] for p in left_eye_points) - 10)
        ly_max = min(h, max(p[1] for p in left_eye_points) + 10)
        
        left_eye = frame[ly_min:ly_max, lx_min:lx_max]
        if left_eye.size > 0:
            left_eye = cv2.resize(left_eye, (45, 45))
        else:
            left_eye = np.zeros((45, 45, 3), dtype=np.uint8)
        
        # Extraire l'oeil droit
        right_eye_points = [(int(face_landmarks.landmark[idx].x * w), 
                            int(face_landmarks.landmark[idx].y * h)) 
                           for idx in [362, 263, 386, 374]]
        
        rx_min = max(0, min(p[0] for p in right_eye_points) - 10)
        rx_max = min(w, max(p[0] for p in right_eye_points) + 10)
        ry_min = max(0, min(p[1] for p in right_eye_points) - 10)
        ry_max = min(h, max(p[1] for p in right_eye_points) + 10)
        
        right_eye = frame[ry_min:ry_max, rx_min:rx_max]
        if right_eye.size > 0:
            right_eye = cv2.resize(right_eye, (45, 45))
        else:
            right_eye = np.zeros((45, 45, 3), dtype=np.uint8)
        
        # Combiner
        combined = np.hstack((left_eye, right_eye))
        combined = cv2.resize(combined, (45, 45))
        
        return combined
    
    def play_alert(self):
        """Joue une alerte sonore"""
        print("\n🚨 ATTENTION ! CONDUCTEUR SOMNOLENT ! 🚨\n")
    
    def run(self):
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Impossible d'ouvrir la webcam !")
            return
        
        print("=" * 50)
        print("🎥 DÉTECTION DE SOMNOLENCE")
        print("=" * 50)
        print("📐 CADRES: Vert=Visage | Bleu=Yeux | Rouge=Bouche")
        print("🔧 Seuil de détection: 0.8")
        print("🚀 Appuyez sur 'q' pour quitter")
        print("=" * 50 + "\n")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convertir BGR en RGB pour MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb_frame)
            
            display_frame = frame.copy()
            eyes_img = None
            eye_count = 0
            
            # Si un visage est détecté
            if results.multi_face_landmarks:
                face_landmarks = results.multi_face_landmarks[0]
                
                # 1. Dessiner le cadre du VISAGE (VERT)
                self.draw_face_bbox(display_frame, face_landmarks)
                
                # 2. Dessiner les cadres des YEUX (BLEU)
                eye_count = self.draw_eyes_bbox(display_frame, face_landmarks)
                
                # 3. Dessiner le cadre de la BOUCHE (ROUGE)
                self.draw_mouth_bbox(display_frame, face_landmarks)
                
                # 4. Extraire les yeux pour le modèle
                eyes_img = self.extract_eyes_img(frame, face_landmarks)
            
            # Traitement du modèle de somnolence
            status = "🔍 Recherche du visage..."
            color = (255, 255, 255)
            prediction = 0
            
            if eyes_img is not None:
                eyes_img = eyes_img.astype('float32') / 255.0
                self.frame_buffer.append(eyes_img)
                
                if len(self.frame_buffer) > self.sequence_length:
                    self.frame_buffer.pop(0)
                
                if len(self.frame_buffer) == self.sequence_length:
                    sequence = np.array([self.frame_buffer])
                    prediction = self.model.predict(sequence, verbose=0)[0][0]
                    
                    if prediction > 0.8:
                        self.drowsy_counter += 1
                        status = f"⚠️ DROWSY ({prediction:.2f})"
                        color = (0, 0, 255)
                        
                        if self.drowsy_counter >= self.alert_threshold:
                            status = "🚨 ALARME ! CONDUCTEUR SOMNOLENT ! 🚨"
                            threading.Thread(target=self.play_alert, daemon=True).start()
                    else:
                        self.drowsy_counter = max(0, self.drowsy_counter - 1)
                        status = f"✅ ALERT ({prediction:.2f})"
                        color = (0, 255, 0)
                    
                    # Afficher les yeux extraits
                    eyes_display = cv2.resize(eyes_img, (90, 45))
                    h, w = display_frame.shape[:2]
                    display_frame[10:55, w-100:w-10] = (eyes_display * 255).astype(np.uint8)
                    cv2.putText(display_frame, "Yeux", (w-100, 65), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            
            # Affichage des informations
            cv2.putText(display_frame, status, (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(display_frame, f"Compteur: {self.drowsy_counter}/{self.alert_threshold}", (10, 110), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(display_frame, f"Detection: {eye_count} yeux", (10, 135), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(display_frame, "q=Quitter", (10, display_frame.shape[0] - 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Afficher
            cv2.imshow("Driver Drowsiness Detection", display_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print("\n👋 Application terminée")

if __name__ == "__main__":
    print("=" * 50)
    print("🚗 DÉTECTION DE SOMNOLENCE")
    print("=" * 50)
    
    MODEL_PATH = "models/cnn_lstm_model.h5"
    
    if not os.path.exists(MODEL_PATH):
        print(f"\n❌ Modèle non trouvé: {MODEL_PATH}")
        print("   Veuillez d'abord exécuter : python src/04_train_model.py")
    else:
        try:
            detector = RealtimeDrowsinessDetector(MODEL_PATH)
            detector.run()
        except Exception as e:
            print(f"\n❌ Erreur : {e}")