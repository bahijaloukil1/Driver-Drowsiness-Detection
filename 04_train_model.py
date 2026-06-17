"""
04_train_model.py
RÔLE : Entraîner le modèle CNN + LSTM pour la détection de somnolence
PRÉREQUIS : Avoir exécuté 03_build_sequences.py
ENTRÉE : Séquences dans dataset/processed/
SORTIE : Modèle dans models/cnn_lstm_model.h5
"""

import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

# ==================== CONFIGURATION ====================
PROCESSED_DIR = "dataset/processed"
MODELS_DIR = "models"
SEQUENCE_LENGTH = 10
IMG_HEIGHT = 45
IMG_WIDTH = 45
EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 0.0001
VALIDATION_SPLIT = 0.2
RANDOM_SEED = 42

# ==================== FONCTIONS ====================

def build_model():
    """
    Construit le modèle CNN + LSTM
    - CNN: Extraction des caractéristiques spatiales (yeux ouverts/fermés)
    - LSTM: Analyse temporelle (séquence de frames)
    """
    
    print("\n🏗️ Construction du modèle CNN + LSTM...")
    
    # Entrée: séquence de SEQUENCE_LENGTH images
    inputs = tf.keras.Input(shape=(SEQUENCE_LENGTH, IMG_HEIGHT, IMG_WIDTH, 3), name='input_sequence')
    
    # ===== PARTIE CNN (extraction des features spatiales) =====
    cnn = tf.keras.Sequential([
        # Première couche
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same', name='conv2d_1'),
        tf.keras.layers.BatchNormalization(name='batch_norm_1'),
        tf.keras.layers.MaxPooling2D((2, 2), name='maxpool_1'),
        
        # Deuxième couche
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same', name='conv2d_2'),
        tf.keras.layers.BatchNormalization(name='batch_norm_2'),
        tf.keras.layers.MaxPooling2D((2, 2), name='maxpool_2'),
        
        # Troisième couche
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same', name='conv2d_3'),
        tf.keras.layers.BatchNormalization(name='batch_norm_3'),
        tf.keras.layers.GlobalAveragePooling2D(name='global_avg_pool')
    ], name='feature_extractor')
    
    # Appliquer le CNN à chaque image de la séquence (TimeDistributed)
    features = tf.keras.layers.TimeDistributed(cnn, name='temporal_cnn')(inputs)
    
    # ===== PARTIE LSTM (analyse temporelle) =====
    lstm_out = tf.keras.layers.LSTM(64, return_sequences=False, name='lstm_layer')(features)
    lstm_out = tf.keras.layers.Dropout(0.5, name='dropout')(lstm_out)
    
    # ===== COUCHE DE SORTIE =====
    output = tf.keras.layers.Dense(1, activation='sigmoid', name='output')(lstm_out)
    
    # Créer le modèle
    model = tf.keras.Model(inputs=inputs, outputs=output, name='CNN_LSTM_Drowsiness_Detector')
    
    # Compiler le modèle
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=[
            'accuracy',
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall')
        ]
    )
    
    # Afficher l'architecture du modèle
    model.summary()
    
    return model

def load_data():
    """
    Charge les données pré-traitées
    """
    print("\n📂 Chargement des données...")
    
    X_path = os.path.join(PROCESSED_DIR, 'X_sequences.npy')
    y_path = os.path.join(PROCESSED_DIR, 'y_labels.npy')
    
    # Vérifier l'existence des fichiers
    if not os.path.exists(X_path):
        raise FileNotFoundError(f"❌ Fichier introuvable : {X_path}\n   Exécutez d'abord : python src/03_build_sequences.py")
    
    if not os.path.exists(y_path):
        raise FileNotFoundError(f"❌ Fichier introuvable : {y_path}\n   Exécutez d'abord : python src/03_build_sequences.py")
    
    # Charger les données (ces lignes étaient manquantes !)
    X = np.load(X_path)
    y = np.load(y_path)
    
    print(f"   ✅ Shape de X : {X.shape}")
    print(f"   ✅ Shape de y : {y.shape}")
    print(f"   ✅ Alert (0) : {np.sum(y == 0)}")
    print(f"   ✅ Drowsy (1) : {np.sum(y == 1)}")
    
    return X, y

def create_callbacks():
    """
    Crée les callbacks pour l'entraînement
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    callbacks = [
        # Early stopping: arrête l'entraînement si la perte ne s'améliore plus
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1,
            mode='min'
        ),
        
        # Reduce learning rate: réduit le taux d'apprentissage si la perte stagne
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            verbose=1,
            mode='min',
            min_lr=1e-7
        ),
        
        # Model checkpoint: sauvegarde le meilleur modèle
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(MODELS_DIR, 'cnn_lstm_model_best.h5'),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1,
            mode='max'
        ),
        
        # CSV logger: sauvegarde l'historique
        tf.keras.callbacks.CSVLogger(
            filename=os.path.join(MODELS_DIR, 'training_log.csv'),
            separator=',',
            append=False
        )
    ]
    
    return callbacks

def train_model():
    """
    Fonction principale d'entraînement
    """
    print("=" * 60)
    print("🚗 ENTRAÎNEMENT DU MODÈLE CNN + LSTM")
    print("=" * 60)
    print(f"\n📋 Configuration:")
    print(f"   - Séquence length: {SEQUENCE_LENGTH}")
    print(f"   - Image size: {IMG_HEIGHT}x{IMG_WIDTH}")
    print(f"   - Epochs: {EPOCHS}")
    print(f"   - Batch size: {BATCH_SIZE}")
    print(f"   - Learning rate: {LEARNING_RATE}")
    
    try:
        # 1. Charger les données
        X, y = load_data()
        
        # 2. Séparer en train (80%) et test (20%)
        print("\n📊 Séparation des données...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=VALIDATION_SPLIT, 
            random_state=RANDOM_SEED,
            stratify=y  # Garde la proportion des classes
        )
        
        print(f"   ✅ Train: {len(X_train)} séquences")
        print(f"   ✅ Test: {len(X_test)} séquences")
        print(f"   ✅ Train - Alert: {np.sum(y_train == 0)}, Drowsy: {np.sum(y_train == 1)}")
        print(f"   ✅ Test - Alert: {np.sum(y_test == 0)}, Drowsy: {np.sum(y_test == 1)}")
        
        # 3. Construire le modèle
        model = build_model()
        
        # 4. Créer les callbacks
        callbacks = create_callbacks()
        
        # 5. Entraîner le modèle
        print(f"\n🚀 Début de l'entraînement...")
        print(f"   (Cela peut prendre plusieurs minutes/heures selon la quantité de données)\n")
        
        history = model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=callbacks,
            verbose=1
        )
        
        # 6. Évaluation finale
        print("\n📊 Évaluation du modèle sur les données de test...")
        test_loss, test_acc, test_prec, test_rec = model.evaluate(X_test, y_test, verbose=0)
        
        print("\n" + "=" * 60)
        print("📈 RÉSULTATS FINAUX")
        print("=" * 60)
        print(f"✅ Loss     : {test_loss:.4f}")
        print(f"✅ Accuracy : {test_acc:.4f} ({test_acc*100:.2f}%)")
        print(f"✅ Precision: {test_prec:.4f}")
        print(f"✅ Recall   : {test_rec:.4f}")
        
        # 7. Sauvegarder le modèle final
        final_model_path = os.path.join(MODELS_DIR, 'cnn_lstm_model.h5')
        model.save(final_model_path)
        print(f"\n💾 Modèle sauvegardé dans : {final_model_path}")
        
        # 8. Sauvegarder l'historique d'entraînement
        import pickle
        history_path = os.path.join(MODELS_DIR, 'training_history.pkl')
        with open(history_path, 'wb') as f:
            pickle.dump(history.history, f)
        print(f"💾 Historique sauvegardé dans : {history_path}")
        
        # 9. Afficher un résumé des performances
        print("\n" + "=" * 60)
        print("🎯 RÉSUMÉ DES PERFORMANCES")
        print("=" * 60)
        
        # Déterminer le niveau de performance
        if test_acc >= 0.95:
            performance = "🏆 Excellent !"
        elif test_acc >= 0.90:
            performance = "👍 Très bon !"
        elif test_acc >= 0.80:
            performance = "👌 Correct"
        else:
            performance = "📈 Peut être amélioré avec plus de données"
        
        print(f"   Performance: {performance}")
        
        return model, history
        
    except FileNotFoundError as e:
        print(f"\n❌ {e}")
        return None, None
    except Exception as e:
        print(f"\n❌ Erreur inattendue : {e}")
        return None, None

def plot_training_history(history):
    """
    Affiche les courbes d'entraînement (optionnel)
    """
    try:
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Courbe de la loss
        axes[0].plot(history.history['loss'], label='Train Loss')
        axes[0].plot(history.history['val_loss'], label='Validation Loss')
        axes[0].set_title('Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        # Courbe de l'accuracy
        axes[1].plot(history.history['accuracy'], label='Train Accuracy')
        axes[1].plot(history.history['val_accuracy'], label='Validation Accuracy')
        axes[1].set_title('Accuracy')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(MODELS_DIR, 'training_curves.png'))
        plt.show()
        print(f"📊 Courbes sauvegardées dans : {MODELS_DIR}/training_curves.png")
        
    except ImportError:
        print("⚠️ Matplotlib non installé. Installez-le pour voir les graphiques : pip install matplotlib")
    except Exception as e:
        print(f"⚠️ Impossible d'afficher les graphiques : {e}")

# ==================== MAIN ====================
if __name__ == "__main__":
    # Entraîner le modèle
    model, history = train_model()
    
    # Afficher les graphiques si disponible
    if history is not None:
        try:
            plot_training_history(history)
        except:
            pass
    
    print("\n✅ Script terminé !")