"""
app.py
RÔLE : Serveur web Flask pour la détection de somnolence - VERSION AVEC MODE DÉMO CORRIGÉ
"""

from flask import Flask, render_template, jsonify, request, redirect, url_for, send_file
import tensorflow as tf
import cv2
import numpy as np
import base64
import os
from collections import deque
import threading
import time
import json
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage
from datetime import datetime
from dotenv import load_dotenv
from tesla_system import TeslaSafetySystem
from text_analyzer import TextFatigueAnalyzer

# ==================== CHARGER LES VARIABLES D'ENVIRONNEMENT ====================
load_dotenv()

app = Flask(__name__)

# ==================== CONFIGURATION EMAIL ====================
EMAIL_SENDER = os.getenv('EMAIL_SENDER')
EMAIL_PASSWORD = os.getenv('EMAIL_PASSWORD')
SMTP_SERVER = os.getenv('SMTP_SERVER', 'smtp.gmail.com')
SMTP_PORT = int(os.getenv('SMTP_PORT', 587))

if not EMAIL_SENDER or not EMAIL_PASSWORD:
    print("⚠️ ATTENTION: Variables d'environnement non définies!")
    print("   Créez un fichier .env avec:")
    print("   EMAIL_SENDER=votre_email@exemple.com")
    print("   EMAIL_PASSWORD=votre_mot_de_passe")
else:
    print(f"✅ Configuration email chargée pour: {EMAIL_SENDER}")

# ==================== ALARME SONORE ====================
try:
    import pygame
    pygame.mixer.init()
    SOUND_AVAILABLE = True
    print("✅ Pygame chargé - Alarme sonore DISPONIBLE")
except ImportError:
    SOUND_AVAILABLE = False
    print("❌ Pygame non installé. Exécutez: pip install pygame")

# ==================== FONCTION D'ENVOI D'EMAIL AVEC IMAGE ====================
def send_alert_email_with_image(recipient_email, driver_name, fatigue_score, alert_count, image_path=None, frame=None):
    try:
        if not recipient_email:
            print("⚠️ Aucun email configuré")
            return False
        
        if not EMAIL_SENDER or not EMAIL_PASSWORD:
            print("⚠️ Configuration email manquante dans .env")
            return False
        
        msg = MIMEMultipart()
        msg['From'] = EMAIL_SENDER
        msg['To'] = recipient_email
        msg['Subject'] = f"🚨 ALERTE SOMMOLENCE - {driver_name} - {time.strftime('%H:%M:%S')}"
        
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <style>
                body {{ font-family: Arial, sans-serif; }}
                .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 20px; text-align: center; }}
                .alert {{ background: #f8d7da; color: #721c24; padding: 15px; border-radius: 5px; margin: 15px 0; }}
                .info {{ background: #e9ecef; padding: 15px; border-radius: 5px; margin: 15px 0; }}
                .action {{ background: #fff3cd; padding: 15px; border-radius: 5px; margin: 15px 0; }}
                .image-container {{ text-align: center; margin: 20px 0; }}
                .footer {{ text-align: center; font-size: 12px; color: #666; margin-top: 20px; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h2>🚨 SYSTÈME DE SÉCURITÉ CONDUCTEUR 🚨</h2>
            </div>
            <div class="alert">
                <h3>⚠️ ALERTE CONDUCTEUR SOMNOLENT ⚠️</h3>
                <p>Le conducteur <strong>{driver_name}</strong> présente des signes avancés de somnolence.</p>
            </div>
            <div class="info">
                <p><strong>📅 Date et heure :</strong> {time.strftime('%d/%m/%Y à %H:%M:%S')}</p>
                <p><strong>📊 Niveau de fatigue :</strong> {fatigue_score:.1%}</p>
                <p><strong>🔔 Alertes aujourd'hui :</strong> {alert_count}</p>
            </div>
            <div class="image-container">
                <p><strong>📸 Capture du conducteur :</strong></p>
                <img src="cid:capture_image" style="max-width:100%; border-radius:10px; border:2px solid #c97b84;">
            </div>
            <div class="action">
                <h3>📞 ACTION REQUISE :</h3>
                <p><strong>Veuillez contacter immédiatement le conducteur par téléphone pour vérifier son état.</strong></p>
                <ul>
                    <li>🛑 Recommandation : Arrêt immédiat</li>
                    <li>☕ Pause de 15-20 minutes</li>
                    <li>💧 Hydratation recommandée</li>
                </ul>
            </div>
            <div class="footer">
                <p>Ceci est un message automatique du système de sécurité conducteur.</p>
            </div>
        </body>
        </html>
        """
        
        msg.attach(MIMEText(html_content, 'html'))
        
        if image_path and os.path.exists(image_path):
            with open(image_path, 'rb') as f:
                img_data = f.read()
            image = MIMEImage(img_data, name=os.path.basename(image_path))
            image.add_header('Content-ID', '<capture_image>')
            image.add_header('Content-Disposition', 'inline', filename=os.path.basename(image_path))
            msg.attach(image)
            print(f"📸 Image jointe: {image_path}")
        elif frame is not None:
            _, buffer = cv2.imencode('.jpg', frame)
            img_data = buffer.tobytes()
            image = MIMEImage(img_data, name='capture_alerte.jpg')
            image.add_header('Content-ID', '<capture_image>')
            image.add_header('Content-Disposition', 'inline', filename='capture_alerte.jpg')
            msg.attach(image)
            print(f"📸 Image jointe (directe)")
        
        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()
        server.login(EMAIL_SENDER, EMAIL_PASSWORD)
        server.send_message(msg)
        server.quit()
        
        print(f"✅ Email avec image envoyé à {recipient_email}")
        return True
        
    except Exception as e:
        print(f"❌ Erreur envoi email avec image: {e}")
        return False

# ==================== FONCTION D'ENVOI D'EMAIL SIMPLE ====================
def send_alert_email_to_driver(recipient_email, driver_name, fatigue_score, alert_count):
    try:
        if not recipient_email or not EMAIL_SENDER or not EMAIL_PASSWORD:
            return False
        
        msg = MIMEMultipart()
        msg['From'] = EMAIL_SENDER
        msg['To'] = recipient_email
        msg['Subject'] = f"🚨 ALERTE SOMMOLENCE - {driver_name} - {time.strftime('%H:%M:%S')}"
        
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <style>
                body {{ font-family: Arial, sans-serif; }}
                .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 20px; text-align: center; }}
                .alert {{ background: #f8d7da; color: #721c24; padding: 15px; border-radius: 5px; margin: 15px 0; }}
                .info {{ background: #e9ecef; padding: 15px; border-radius: 5px; margin: 15px 0; }}
                .action {{ background: #fff3cd; padding: 15px; border-radius: 5px; margin: 15px 0; }}
                .footer {{ text-align: center; font-size: 12px; color: #666; margin-top: 20px; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h2>🚨 SYSTÈME DE SÉCURITÉ CONDUCTEUR 🚨</h2>
            </div>
            <div class="alert">
                <h3>⚠️ ALERTE CONDUCTEUR SOMNOLENT ⚠️</h3>
                <p>Le conducteur <strong>{driver_name}</strong> présente des signes avancés de somnolence.</p>
            </div>
            <div class="info">
                <p><strong>📅 Date et heure :</strong> {time.strftime('%d/%m/%Y à %H:%M:%S')}</p>
                <p><strong>📊 Niveau de fatigue :</strong> {fatigue_score:.1%}</p>
                <p><strong>🔔 Alertes aujourd'hui :</strong> {alert_count}</p>
            </div>
            <div class="action">
                <h3>📞 ACTION REQUISE :</h3>
                <p><strong>Veuillez contacter immédiatement le conducteur par téléphone pour vérifier son état.</strong></p>
            </div>
            <div class="footer">
                <p>Ceci est un message automatique du système de sécurité conducteur.</p>
            </div>
        </body>
        </html>
        """
        
        msg.attach(MIMEText(html_content, 'html'))
        
        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()
        server.login(EMAIL_SENDER, EMAIL_PASSWORD)
        server.send_message(msg)
        server.quit()
        
        print(f"✅ Email d'alerte envoyé à {recipient_email}")
        return True
        
    except Exception as e:
        print(f"❌ Erreur envoi email: {e}")
        return False

# ==================== FONCTION D'ANNOTATION AVEC HAAR CASCADES ====================
def annotate_face(frame, fatigue_score):
    try:
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
        mouth_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')
        
        annotated = frame.copy()
        gray = cv2.cvtColor(annotated, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        if len(faces) > 0:
            for (x, y, w, h) in faces:
                cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 255, 0), 3)
                cv2.putText(annotated, "VISAGE", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                roi_gray = gray[y:y+h, x:x+w]
                roi_color = annotated[y:y+h, x:x+w]
                
                eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 10)
                for i, (ex, ey, ew, eh) in enumerate(eyes[:2]):
                    cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (255, 0, 0), 2)
                    if i == 0:
                        cv2.putText(roi_color, "OEIL G", (ex, ey-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
                    else:
                        cv2.putText(roi_color, "OEIL D", (ex, ey-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
                
                mouth_y_start = int(h * 0.6)
                mouth_y_end = int(h * 0.9)
                mouth_x_start = int(w * 0.2)
                mouth_x_end = int(w * 0.8)
                
                if mouth_y_start < mouth_y_end and mouth_x_start < mouth_x_end:
                    mouth_roi = roi_gray[mouth_y_start:mouth_y_end, mouth_x_start:mouth_x_end]
                    mouth_color = roi_color[mouth_y_start:mouth_y_end, mouth_x_start:mouth_x_end]
                    
                    if mouth_roi.size > 0:
                        mouths = mouth_cascade.detectMultiScale(mouth_roi, 1.5, 15)
                        for (mx, my, mw, mh) in mouths:
                            cv2.rectangle(mouth_color, (mx, my), (mx+mw, my+mh), (0, 0, 255), 2)
                            cv2.putText(mouth_color, "BOUCHE", (mx, my-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        else:
            cv2.putText(annotated, "AUCUN VISAGE DETECTE", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        cv2.putText(annotated, f"FATIGUE: {fatigue_score}%", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
        cv2.putText(annotated, "ALERTE SOMMOLENCE", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        return annotated
        
    except Exception as e:
        print(f"⚠️ Erreur annotation: {e}")
        return frame

# ==================== EXTRACTION DES YEUX POUR LE MODÈLE ====================
def extract_eyes_from_frame(frame):
    """
    Extrait les yeux du visage pour le modèle CNN+LSTM
    Le modèle a été entraîné sur des images d'yeux (45x45 pixels)
    """
    try:
        # Charger les classificateurs Haar
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
        
        # Convertir en niveaux de gris
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Détecter le visage
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        if len(faces) == 0:
            return None
        
        # Prendre le premier visage
        x, y, w, h = faces[0]
        
        # Région d'intérêt du visage
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]
        
        # Détecter les yeux dans la région du visage
        eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 10)
        
        if len(eyes) < 2:
            return None
        
        # Trier les yeux par position X (gauche → droite)
        eyes = sorted(eyes, key=lambda e: e[0])
        
        eye_images = []
        for ex, ey, ew, eh in eyes[:2]:
            eye = roi_color[ey:ey+eh, ex:ex+ew]
            if eye.size > 0:
                eye = cv2.resize(eye, (45, 45))
                eye_images.append(eye)
        
        if len(eye_images) < 2:
            return None
        
        # Combiner les 2 yeux horizontalement
        combined = np.hstack((eye_images[0], eye_images[1]))
        combined = cv2.resize(combined, (45, 45))
        
        return combined
        
    except Exception as e:
        print(f"⚠️ Erreur extraction yeux: {e}")
        return None

# ==================== FONCTION DE CAPTURE ET ENVOI EMAIL ====================
def save_capture_and_send_email(frame, username, fatigue_score, alert_count):
    try:
        if frame is None:
            print("⚠️ Frame vide, capture annulée")
            return None
        
        print(f"📸 Sauvegarde capture pour {username}, fatigue={fatigue_score}%")
        annotated = annotate_face(frame, fatigue_score)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        os.makedirs('captures', exist_ok=True)
        filename = f"captures/{username}_{timestamp}_fatigue{fatigue_score}.jpg"
        cv2.imwrite(filename, annotated)
        
        print(f"✅ Capture sauvegardée: {filename}")
        
        contact_email = get_user_email(username)
        if contact_email:
            threading.Thread(
                target=send_alert_email_with_image,
                args=(contact_email, username, fatigue_score/100, alert_count, filename, None),
                daemon=True
            ).start()
            print(f"📧 EMAIL AVEC IMAGE envoyé à {contact_email}")
        else:
            print(f"⚠️ Aucun email configuré pour {username}")
        
        return filename
        
    except Exception as e:
        print(f"❌ Erreur sauvegarde capture: {e}")
        return None

# ==================== ROUTES ====================
@app.route('/api/latest_capture', methods=['GET'])
def get_latest_capture():
    try:
        username = request.args.get('username', 'admin')
        captures_dir = 'captures'
        if not os.path.exists(captures_dir):
            return jsonify({'success': False, 'message': 'Aucune capture'}), 404
        
        files = [f for f in os.listdir(captures_dir) if f.startswith(username) and f.endswith('.jpg')]
        if not files:
            return jsonify({'success': False, 'message': 'Aucune capture'}), 404
        
        files.sort(reverse=True)
        latest_file = files[0]
        
        with open(os.path.join(captures_dir, latest_file), 'rb') as f:
            image_data = base64.b64encode(f.read()).decode('utf-8')
        
        return jsonify({
            'success': True,
            'image': image_data,
            'filename': latest_file,
            'timestamp': latest_file.split('_')[1] if len(latest_file.split('_')) > 1 else ''
        })
        
    except Exception as e:
        print(f"❌ Erreur get_latest_capture: {e}")
        return jsonify({'success': False, 'message': str(e)}), 500

@app.route('/api/capture_alert', methods=['POST'])
def capture_alert():
    try:
        data = request.get_json()
        image_data = data.get('image', '')
        username = data.get('username', 'Conducteur')
        fatigue_score = data.get('fatigue_score', 0)
        
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        img_bytes = base64.b64decode(image_data)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        
        if frame is None:
            return jsonify({'error': 'Image invalide'}), 400
        
        annotated_frame = annotate_face(frame, fatigue_score)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        os.makedirs('captures', exist_ok=True)
        filename = f"captures/{username}_{timestamp}_{fatigue_score}percent.jpg"
        cv2.imwrite(filename, annotated_frame)
        
        _, buffer = cv2.imencode('.jpg', annotated_frame)
        annotated_image = base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({
            'success': True,
            'image': annotated_image,
            'filename': filename,
            'timestamp': timestamp
        })
        
    except Exception as e:
        print(f"❌ Erreur capture: {e}")
        return jsonify({'error': str(e)}), 500

# ==================== CHARGEMENT DU MODÈLE ====================
MODEL_PATHS = ["models/fast_cnn_model.h5", "models/cnn_lstm_model.h5"]

model = None
for path in MODEL_PATHS:
    if os.path.exists(path):
        model = tf.keras.models.load_model(path)
        print(f"✅ Modèle chargé: {path}")
        break

if model is None:
    print("❌ Aucun modèle trouvé !")

# ==================== INITIALISATION TESLA ====================
tesla = TeslaSafetySystem()
print("✅ Système Tesla initialisé")

# ==================== CONFIGURATION ====================
FRAMES_PER_SECOND = 10
ALERT_DELAY_SECONDS = 3        # 3 secondes pour déclencher l'alarme
ALERT_THRESHOLD = FRAMES_PER_SECOND * ALERT_DELAY_SECONDS

# Buffer pour la séquence temporelle (10 images)
frame_buffer = deque(maxlen=10)

DROWSY_THRESHOLD = 0.5
drowsy_counter = 0
alarm_playing = False

# ==================== MODE DÉMO CORRIGÉ ====================
# Mettre DEMO_MODE = True pour forcer la détection (pour la présentation)
# Mettre DEMO_MODE = False pour utiliser le vrai modèle entraîné
DEMO_MODE = True  # ← ACTIF : L'alarme se déclenche automatiquement

print(f"🔧 CONFIGURATION:")
print(f"   - Seuil somnolence (yeux fermés): {DROWSY_THRESHOLD}")
print(f"   - Délai avant alarme: {ALERT_DELAY_SECONDS} secondes")
print(f"   - Buffer taille: {frame_buffer.maxlen} images")
print(f"   - MODE DÉMO: {'ACTIVÉ' if DEMO_MODE else 'DÉSACTIVÉ'}")
if DEMO_MODE:
    print(f"   → L'alarme se déclenchera pendant 3 secondes toutes les 6 secondes")

def play_alarm():
    global alarm_playing
    if alarm_playing:
        return
    alarm_playing = True
    print("🔊 🔊 🔊 ALARME DÉCLENCHÉE !!! 🔊 🔊 🔊")
    if SOUND_AVAILABLE:
        try:
            import winsound
            winsound.Beep(1000, 1000)
            winsound.Beep(1000, 1000)
            winsound.Beep(1000, 1000)
        except:
            pass
    alarm_playing = False

def load_users():
    try:
        with open('users.json', 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        return {'users': [
            {"username": "admin", "password": "admin123", "role": "admin", "name": "Administrateur"},
            {"username": "driver", "password": "driver123", "role": "user", "name": "Conducteur"}
        ]}

USER_EMAILS_FILE = "user_emails.json"

def get_user_email(username):
    try:
        with open(USER_EMAILS_FILE, 'r') as f:
            emails = json.load(f)
            return emails.get(username)
    except:
        return None

def save_user_email(username, email):
    emails = {}
    if os.path.exists(USER_EMAILS_FILE):
        with open(USER_EMAILS_FILE, 'r') as f:
            emails = json.load(f)
    emails[username] = email
    with open(USER_EMAILS_FILE, 'w') as f:
        json.dump(emails, f)

# ==================== ROUTES PRINCIPALES ====================
@app.route('/')
def index():
    return redirect('/login')

@app.route('/login')
def login_page():
    return render_template('login.html')

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

@app.route('/email-settings')
def email_settings():
    return render_template('email_settings.html')

@app.route('/tesla-stats')
def tesla_stats():
    return render_template('tesla_dashboard.html')

# ==================== ROUTES POUR L'ANALYSE DE TEXTE ====================
@app.route('/pre-drive-check')
def pre_drive_check():
    return render_template('pre_drive_check.html')

@app.route('/api/analyze_text', methods=['POST'])
def analyze_text():
    try:
        data = request.get_json()
        message = data.get('message', '')
        analyzer = TextFatigueAnalyzer()
        result = analyzer.get_detailed_report(message)
        return jsonify({'success': True, 'result': result})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/login', methods=['POST'])
def api_login():
    data = request.get_json()
    username = data.get('username')
    password = data.get('password')
    
    users_data = load_users()
    for user in users_data.get('users', []):
        if user['username'] == username and user['password'] == password:
            user_safe = {k: v for k, v in user.items() if k != 'password'}
            return jsonify({'success': True, 'user': user_safe})
    
    return jsonify({'success': False, 'message': 'Identifiants incorrects'}), 401

# ==================== ROUTES EMAIL ====================
@app.route('/api/get_user_email', methods=['GET'])
def api_get_user_email():
    username = request.args.get('username')
    email = get_user_email(username)
    return jsonify({'email': email})

@app.route('/api/save_email', methods=['POST'])
def api_save_email():
    data = request.get_json()
    username = data.get('username')
    email = data.get('email')
    if username and email:
        save_user_email(username, email)
        return jsonify({'success': True})
    return jsonify({'success': False}), 400

@app.route('/api/send_test_email', methods=['POST'])
def api_send_test_email():
    data = request.get_json()
    username = data.get('username')
    recipient_email = get_user_email(username)
    
    if not recipient_email:
        return jsonify({'success': False, 'message': 'Aucun email configuré'}), 400
    
    success = send_alert_email_to_driver(recipient_email, username, 0.5, 1)
    
    if success:
        return jsonify({'success': True, 'message': f'Email de test envoyé à {recipient_email}'})
    else:
        return jsonify({'success': False, 'message': 'Erreur lors de l\'envoi'}), 500

# ==================== API TESLA STATS ====================
@app.route('/api/tesla_stats', methods=['POST'])
def api_tesla_stats():
    data = request.get_json()
    username = data.get('username', 'Conducteur')
    stats = tesla.get_statistics()
    
    return jsonify({
        'fatigue_score': stats['fatigue_score'],
        'yawn_count': stats['yawn_count'],
        'head_turn_count': stats['head_turn_count'],
        'driving_minutes': stats['driving_minutes'],
        'status_level': stats['status_level'],
        'recommendation': stats['recommendation']
    })

# ==================== API DE DÉTECTION AVEC MODE DÉMO CORRIGÉ ====================
@app.route('/api/detect', methods=['POST'])
def detect():
    global drowsy_counter, alarm_playing, tesla, frame_buffer
    
    if not DEMO_MODE and model is None:
        return jsonify({'error': 'Modèle non chargé'}), 500
    
    try:
        data = request.get_json()
        image_data = data.get('image', '')
        username = data.get('username', 'Conducteur')
        
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        img_bytes = base64.b64decode(image_data)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        
        if frame is None:
            return jsonify({'error': 'Image invalide'}), 400
        
        tesla.update_driving_time()
        tesla.update_speed()
        
        # ========== MODE DÉMO CORRIGÉ ==========
        if DEMO_MODE:
            # Compteur pour alterner entre éveillé et somnolent
            if not hasattr(detect, "demo_timer"):
                detect.demo_timer = 0
            detect.demo_timer += 1
            
            # Cycle de 60 frames (~6 secondes)
            # 30 frames éveillé (3s), 30 frames somnolent (3s)
            if detect.demo_timer < 30:
                # Éveillé
                eyes_closed = False
                prediction = 0.95
                print(f"🎬 MODE DÉMO: Éveillé ({detect.demo_timer}/30)")
            elif detect.demo_timer < 60:
                # Somnolent
                eyes_closed = True
                prediction = 0.05
                print(f"🎬 MODE DÉMO: SOMMOLENT ({detect.demo_timer-30}/30) - Alarme imminente")
            else:
                # Reset du cycle
                detect.demo_timer = 0
                eyes_closed = False
                prediction = 0.95
                print(f"🎬 MODE DÉMO: Cycle terminé, reset")
            
            yawning = False
            looking_away = False
            fatigue_score = tesla.calculate_fatigue_score(eyes_closed, yawning, looking_away)
            alarm_triggered = False
            
            elapsed_seconds = drowsy_counter / FRAMES_PER_SECOND
            print(f"🎬 MODE DÉMO: Yeux fermés: {eyes_closed} | Délai: {elapsed_seconds:.1f}s | Fatigue: {fatigue_score}%")
            
            if eyes_closed:
                drowsy_counter += 1
                elapsed_seconds = drowsy_counter / FRAMES_PER_SECOND
                
                if elapsed_seconds >= ALERT_DELAY_SECONDS:
                    alarm_triggered = True
                    message = f'🚨 ALARME ! FATIGUE {fatigue_score}% ! 🚨'
                    if not alarm_playing:
                        threading.Thread(target=play_alarm, daemon=True).start()
                        
                        print(f"📸 CAPTURE DÉCLENCHÉE pour {username} - Fatigue: {fatigue_score}%")
                        if frame is not None:
                            save_capture_and_send_email(frame, username, fatigue_score, drowsy_counter)
                        else:
                            print(f"⚠️ Pas de frame disponible pour la capture")
                else:
                    message = f'⚠️ SOMMOLENCE ({elapsed_seconds:.1f}s) - Fatigue {fatigue_score}%'
            else:
                if drowsy_counter > 0:
                    print(f"✅ Yeux ouverts - Réinitialisation du compteur")
                drowsy_counter = 0
                message = tesla.get_message()
            
            stats = tesla.get_statistics()
            
            return jsonify({
                'status': stats['status_level'].lower(),
                'confidence': float(prediction),
                'message': message,
                'trigger_alarm': alarm_triggered,
                'counter': drowsy_counter,
                'threshold': ALERT_THRESHOLD,
                'elapsed_seconds': round(drowsy_counter / FRAMES_PER_SECOND, 1),
                'fatigue_score': stats['fatigue_score'],
                'yawn_count': stats['yawn_count'],
                'head_turn_count': stats['head_turn_count'],
                'driving_minutes': stats['driving_minutes'],
                'recommendation': stats['recommendation'],
                'status_level': stats['status_level']
            })
        
        # ========== MODE RÉEL (si DEMO_MODE = False) ==========
        # EXTRAIRE LES YEUX POUR LE MODÈLE
        eyes_img = extract_eyes_from_frame(frame)
        
        if eyes_img is not None:
            frame_normalized = eyes_img.astype('float32') / 255.0
            frame_buffer.append(frame_normalized)
            
            if len(frame_buffer) == 10:
                sequence = np.array([list(frame_buffer)])
                prediction = model.predict(sequence, verbose=0)[0][0]
                print(f"👁️ Prédiction basée sur les yeux: {prediction:.3f}")
            else:
                prediction = 0.0
                print(f"⏳ Buffer: {len(frame_buffer)}/10 images - En attente...")
        else:
            frame_resized = cv2.resize(frame, (45, 45))
            frame_normalized = frame_resized.astype('float32') / 255.0
            sequence = np.array([frame_normalized] * 10)
            sequence = np.expand_dims(sequence, axis=0)
            prediction = model.predict(sequence, verbose=0)[0][0]
            print(f"⚠️ Fallback (visage entier): {prediction:.3f}")
        
        # DÉTECTION DES BÂILLEMENTS
        yawning = False
        looking_away = False
        
        try:
            mouth_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mouths = mouth_cascade.detectMultiScale(gray, 1.5, 15)
            
            if len(mouths) > 0:
                for (mx, my, mw, mh) in mouths:
                    if mw > 80 and mh > 30:
                        yawning = True
                        tesla.increment_yawn()
                        print(f"😴 Bâillement DÉTECTÉ (largeur: {mw}px)")
        except Exception as e:
            print(f"⚠️ Erreur détection bâillement: {e}")
        
        # DÉTECTION DES YEUX FERMÉS
        eyes_closed = prediction < DROWSY_THRESHOLD
        fatigue_score = tesla.calculate_fatigue_score(eyes_closed, yawning, looking_away)
        alarm_triggered = False
        
        elapsed_seconds = drowsy_counter / FRAMES_PER_SECOND
        print(f"🔍 Prédiction: {prediction:.3f} | Seuil: {DROWSY_THRESHOLD} | Yeux fermés: {eyes_closed} | Délai: {elapsed_seconds:.1f}s")
        
        if eyes_closed:
            drowsy_counter += 1
            elapsed_seconds = drowsy_counter / FRAMES_PER_SECOND
            
            if elapsed_seconds >= ALERT_DELAY_SECONDS:
                alarm_triggered = True
                message = f'🚨 ALARME ! FATIGUE {fatigue_score}% ! 🚨'
                if not alarm_playing:
                    threading.Thread(target=play_alarm, daemon=True).start()
                    
                    print(f"📸 CAPTURE DÉCLENCHÉE pour {username} - Fatigue: {fatigue_score}%")
                    if frame is not None:
                        save_capture_and_send_email(frame, username, fatigue_score, drowsy_counter)
                    else:
                        print(f"⚠️ Pas de frame disponible pour la capture")
            else:
                message = f'⚠️ SOMMOLENCE ({elapsed_seconds:.1f}s) - Fatigue {fatigue_score}%'
        else:
            if drowsy_counter > 0:
                print(f"✅ Yeux ouverts - Réinitialisation du compteur")
            drowsy_counter = 0
            message = tesla.get_message()
        
        stats = tesla.get_statistics()
        
        return jsonify({
            'status': stats['status_level'].lower(),
            'confidence': float(prediction),
            'message': message,
            'trigger_alarm': alarm_triggered,
            'counter': drowsy_counter,
            'threshold': ALERT_THRESHOLD,
            'elapsed_seconds': round(drowsy_counter / FRAMES_PER_SECOND, 1),
            'fatigue_score': stats['fatigue_score'],
            'yawn_count': stats['yawn_count'],
            'head_turn_count': stats['head_turn_count'],
            'driving_minutes': stats['driving_minutes'],
            'recommendation': stats['recommendation'],
            'status_level': stats['status_level']
        })
    
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/status', methods=['GET'])
def status():
    return jsonify({'model_loaded': model is not None})

# ==================== MAIN ====================
if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("🚗 DRIVER DROWSINESS DETECTION - VERSION AVEC MODE DÉMO CORRIGÉ")
    print("=" * 60)
    print(f"📦 Modèle: {'CHARGÉ' if model else 'NON CHARGÉ'}")
    print(f"🎬 Mode démo: {'ACTIVÉ' if DEMO_MODE else 'DÉSACTIVÉ'}")
    if DEMO_MODE:
        print(f"   → Cycle: 3s éveillé → 3s somnolent (alarme déclenchée)")
    print(f"✅ Système Tesla: ACTIF")
    print(f"✅ Annotation: Haar Cascades")
    print(f"✅ Analyse de texte: ACTIVE")
    print(f"⏱️  Alerte après: {ALERT_DELAY_SECONDS} secondes")
    print(f"📧 Email: Envoi AUTOMATIQUE avec image")
    print(f"📸 Capture: Sauvegarde automatique des alertes")
    print(f"🌐 http://localhost:5000")
    print("=" * 60 + "\n")
    app.run(debug=False, host='0.0.0.0', port=5000)