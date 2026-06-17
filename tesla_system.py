"""
tesla_system.py - Système complet de détection de somnolence (Version PC/Test)
Sans simulation de vitesse - Adapté pour un test sur ordinateur
"""

import time

class TeslaSafetySystem:
    """Système de sécurité pour la détection de somnolence (Version PC)"""
    
    def __init__(self):
        # Scores
        self.fatigue_score = 0
        self.yawn_count = 0
        self.head_turn_count = 0
        self.eye_closure_frames = 0
        
        # Temps de conduite (simulé pour la démonstration)
        self.start_time = time.time()
        self.driving_minutes = 0
        
        # Paramètres de détection
        self.yawn_threshold = 3
        self.head_turn_threshold = 5
        
        # Alertes
        self.last_alert_time = 0
        self.alert_cooldown = 60  # secondes entre deux alertes email
        
    def update_driving_time(self):
        """Met à jour le temps de conduite en minutes (simulé)"""
        self.driving_minutes = (time.time() - self.start_time) / 60
        return self.driving_minutes
    
    def update_speed(self, speed=None):
        """
        Met à jour la vitesse (uniquement pour compatibilité avec app.py)
        Sur PC, la vitesse n'est pas utilisée donc retourne 0
        """
        # Retourne 0 car la vitesse n'est pas pertinente sur PC
        return 0
    
    def increment_yawn(self):
        """Incrémente le compteur de bâillements"""
        self.yawn_count += 1
        print(f"😴 Bâillement détecté! Total: {self.yawn_count}")
        return self.yawn_count
    
    def increment_head_turn(self):
        """Incrémente le compteur d'inattention"""
        self.head_turn_count += 1
        print(f"👀 Inattention détectée! Total: {self.head_turn_count}")
        return self.head_turn_count
    
    def detect_yawn(self, face_landmarks, frame_shape):
        """
        Détecte un bâillement à partir des landmarks MediaPipe
        Retourne: (yawn_detected, mouth_ratio)
        """
        try:
            h, w = frame_shape[:2]
            
            # Points de la bouche
            top_lip = face_landmarks.landmark[13]      # Lèvre supérieure
            bottom_lip = face_landmarks.landmark[14]   # Lèvre inférieure
            left_mouth = face_landmarks.landmark[61]   # Coin gauche
            right_mouth = face_landmarks.landmark[291] # Coin droit
            
            # Calculer la hauteur et la largeur de la bouche
            mouth_height = abs(top_lip.y - bottom_lip.y) * h
            mouth_width = abs(left_mouth.x - right_mouth.x) * w
            
            if mouth_width > 0:
                mouth_ratio = mouth_height / mouth_width
            else:
                mouth_ratio = 0
            
            # Un bâillement est détecté quand la bouche est grande ouverte
            yawn_detected = mouth_ratio > 0.5
            
            if yawn_detected:
                self.increment_yawn()
            
            return yawn_detected, mouth_ratio
            
        except Exception as e:
            print(f"⚠️ Erreur détection bâillement: {e}")
            return False, 0
    
    def detect_head_pose(self, face_landmarks, frame_shape):
        """
        Détecte la rotation de la tête (inattention)
        Retourne: (looking_away, yaw, pitch)
        """
        try:
            h, w = frame_shape[:2]
            
            # Points de référence
            nose = face_landmarks.landmark[1]           # Nez
            left_eye = face_landmarks.landmark[33]      # Œil gauche
            right_eye = face_landmarks.landmark[263]    # Œil droit
            
            # Calcul du yaw (rotation gauche/droite)
            eye_center_x = (left_eye.x + right_eye.x) / 2
            yaw = (nose.x - eye_center_x) * w
            
            # Seuil pour détecter l'inattention (plus de 40 pixels de déviation)
            looking_away = abs(yaw) > 40
            
            if looking_away:
                self.increment_head_turn()
            
            return looking_away, yaw, 0  # pitch non utilisé pour simplifier
            
        except Exception as e:
            print(f"⚠️ Erreur détection tête: {e}")
            return False, 0, 0
    
    def calculate_fatigue_score(self, eyes_closed, yawning, looking_away):
        """
        Calcule le score de fatigue (0-100)
        Pondération:
        - Yeux fermés: +3 par frame
        - Bâillement: +8
        - Inattention: +2
        - Temps de conduite: bonus après 30 min
        """
        
        # 1. Yeux fermés (principal facteur)
        if eyes_closed:
            self.fatigue_score += 3
            self.eye_closure_frames += 1
        else:
            self.fatigue_score = max(0, self.fatigue_score - 2)
            self.eye_closure_frames = max(0, self.eye_closure_frames - 1)
        
        # 2. Bâillements (facteur important)
        if yawning:
            self.fatigue_score += 8
        
        # 3. Inattention (facteur secondaire)
        if looking_away:
            self.fatigue_score += 2
        
        # 4. Temps de conduite (bonus de fatigue)
        if self.driving_minutes > 30:
            self.fatigue_score += (self.driving_minutes - 30) * 0.5
        
        # 5. Historique des bâillements
        if self.yawn_count > self.yawn_threshold:
            self.fatigue_score += (self.yawn_count - self.yawn_threshold) * 2
        
        # Limiter le score entre 0 et 100
        self.fatigue_score = min(100, max(0, self.fatigue_score))
        
        return self.fatigue_score
    
    def get_status_level(self):
        """Retourne le niveau d'alerte selon le score de fatigue"""
        if self.fatigue_score >= 80:
            return "CRITICAL"
        elif self.fatigue_score >= 60:
            return "HIGH"
        elif self.fatigue_score >= 40:
            return "MEDIUM"
        elif self.fatigue_score >= 20:
            return "LOW"
        else:
            return "NORMAL"
    
    def get_message(self):
        """Retourne le message d'alerte selon le niveau"""
        level = self.get_status_level()
        messages = {
            "CRITICAL": "🚨 ARRÊTEZ-VOUS IMMÉDIATEMENT !",
            "HIGH": "⚠️ FATIGUE SÉVÈRE - Pause urgente",
            "MEDIUM": "⚠️ Fatigue modérée - Pause recommandée",
            "LOW": "💡 Restez vigilant",
            "NORMAL": "✅ Bonne conduite"
        }
        return messages.get(level, "✅ Système actif")
    
    def get_recommendation(self):
        """Retourne une recommandation personnalisée"""
        if self.fatigue_score >= 80:
            return "🛑 Arrêtez-vous immédiatement, prenez 15 minutes de pause"
        elif self.fatigue_score >= 60:
            return "☕ Pause recommandée, hydratez-vous"
        elif self.fatigue_score >= 40:
            return "💧 Hydratez-vous, aérez la pièce"
        elif self.yawn_count > 3:
            return "😴 Pause recommandée"
        elif self.head_turn_count > 5:
            return "👀 Restez concentré sur l'écran"
        else:
            return "✅ Bonne vigilance"
    
    def should_send_email_alert(self):
        """
        Vérifie si on doit envoyer un email d'alerte
        Retourne True seulement si:
        - Score de fatigue >= 60
        - Dernier email envoyé il y a plus de 60 secondes
        """
        current_time = time.time()
        if self.fatigue_score >= 60 and (current_time - self.last_alert_time) > self.alert_cooldown:
            self.last_alert_time = current_time
            return True
        return False
    
    def get_statistics(self):
        """Retourne toutes les statistiques sous forme de dictionnaire"""
        return {
            'fatigue_score': self.fatigue_score,
            'yawn_count': self.yawn_count,
            'head_turn_count': self.head_turn_count,
            'eye_closure_frames': self.eye_closure_frames,
            'driving_minutes': round(self.driving_minutes, 1),
            'status_level': self.get_status_level(),
            'message': self.get_message(),
            'recommendation': self.get_recommendation()
        }