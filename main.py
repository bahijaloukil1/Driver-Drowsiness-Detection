"""
main.py
RÔLE : Point d'entrée principal du projet
PRÉREQUIS : Avoir exécuté 04_train_model.py
"""

import os
import sys
import cv2

# Ajouter le chemin du projet
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from realtime.camera_detection import RealtimeDrowsinessDetector

def check_prerequisites():
    """
    Vérifie que tous les prérequis sont satisfaits
    """
    # Vérifier l'existence du modèle
    if not os.path.exists("models/cnn_lstm_model.h5"):
        print("❌ Modèle introuvable !")
        print("   Veuillez d'abord exécuter : python src/04_train_model.py")
        return False
    
    return True

def main():
    """
    Fonction principale
    """
    print("=" * 60)
    print("🚗 DRIVER DROWSINESS DETECTION SYSTEM 🚗")
    print("=" * 60)
    print("\nArchitecture : CNN + LSTM (Analyse Temporelle)")
    print("Mode : Temps réel avec webcam")
    print("\n" + "=" * 60)
    print("\nCommandes :")
    print("   - Appuyez sur 'q' pour quitter")
    print("   - Appuyez sur 'r' pour réinitialiser\n")
    
    # Vérifier les prérequis
    if not check_prerequisites():
        sys.exit(1)
    
    # Lancer la détection
    try:
        detector = RealtimeDrowsinessDetector("models/cnn_lstm_model.h5")
        detector.run()
    except Exception as e:
        print(f"❌ Erreur : {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()