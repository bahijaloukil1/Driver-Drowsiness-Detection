"""
text_analyzer.py - Analyse de texte optimisée
Fonctionne immédiatement - Sans téléchargement de modèles lourds
"""

import re

class TextFatigueAnalyzer:
    """Analyseur de fatigue - Version optimisée (rapide et fiable)"""
    
    def __init__(self):
        print("✅ Analyseur de texte chargé (mode optimisé)")
        
        # Dictionnaire étendu de mots-clés de fatigue
        self.fatigue_keywords = [
            'fatigue', 'fatiguee', 'epuise', 'somnolent', 'sommeil', 
            'dormir', 'nuit blanche', 'pas dormi', 'creve', 'lasse',
            'harasse', 'vide', 'trop tard', 'epuisement', 'fatigant',
            'claque', 'k.o', 'naze', 'lessive', 'rince', 'vide',
            'coup de barre', 'coup de mou', 'éreinté', 'exténué'
        ]
        
        # Mots-clés de bonne forme
        self.good_keywords = [
            'bien', 'repose', 'forme', 'energique', 'eveille', 
            'attentif', 'detendu', 'bonne nuit', 'pleine forme',
            'super forme', 'bien dormi', 'repose', 'en pleine forme'
        ]
        
        # Négations
        self.negations = ['pas', 'ne', 'jamais', 'aucun', 'aucune', 'ni']
        
        # Intensifieurs
        self.intensifiers = ['tres', 'trop', 'beaucoup', 'extremement', 'vraiment']
        
        # Mots communs pour validation
        self.common_words = ['je', 'suis', 'fatigue', 'bien', 'tres', 'peu', 'ce', 'mais', 'donc', 'car', 'aujourdhui', 'forme', 'dormi', 'nuit']
    
    def is_random_text(self, text):
        """Détecte si le texte est aléatoire ou sans signification"""
        text = text.lower()
        words = text.split()
        
        # 1. Message trop court (< 3 mots)
        if len(words) < 3:
            return True
        
        # 2. Vérifier la présence de mots français courants
        has_common = any(word in text for word in self.common_words)
        if not has_common:
            return True
        
        # 3. Vérifier le ratio voyelles/consonnes
        vowels = 'aeiouy'
        vowel_count = sum(1 for c in text if c in vowels)
        cons_count = sum(1 for c in text if c.isalpha() and c not in vowels)
        if cons_count > 0 and vowel_count / cons_count < 0.2:
            return True
        
        return False
    
    def analyze(self, text):
        """Analyse complète du texte"""
        if not text or len(text.strip()) < 5:
            return 70, ["Message trop court - Prudence recommandée"]
        
        # Détecter les messages aléatoires
        if self.is_random_text(text):
            return 0, ["❌ Message non valide. Veuillez écrire une phrase complète."]
        
        text = text.lower()
        score = 50
        reasons = []
        
        has_negation = any(neg in text for neg in self.negations)
        
        # Compter les mots de fatigue
        fatigue_count = 0
        for kw in self.fatigue_keywords:
            if kw in text:
                fatigue_count += 1
                if kw not in reasons:
                    reasons.append(f"🔴 Mot détecté: {kw}")
        
        # Compter les mots positifs
        good_count = 0
        for kw in self.good_keywords:
            if kw in text:
                good_count += 1
                if kw not in reasons:
                    reasons.append(f"🟢 Mot positif: {kw}")
        
        intensifier_count = sum(1 for i in self.intensifiers if i in text)
        
        score += fatigue_count * 12
        score -= good_count * 10
        
        if intensifier_count > 0 and fatigue_count > 0:
            score += intensifier_count * 8
            reasons.append(f"⚡ Intensifieurs détectés ({intensifier_count})")
        
        if has_negation and fatigue_count > 0:
            score -= fatigue_count * 6
            reasons.append(f"🔁 Négation détectée")
        
        word_count = len(text.split())
        if word_count < 8:
            score += 10
            reasons.append(f"📝 Message court ({word_count} mots)")
        elif word_count > 50:
            score -= 10
            reasons.append(f"📝 Message détaillé ({word_count} mots)")
        
        score = max(0, min(100, int(score)))
        reasons = reasons[:4]
        
        return score, reasons
    
    def get_fatigue_level(self, score):
        if score == 0:
            return "INVALIDE", "❌ Message non valide"
        elif score >= 70:
            return "CRITICAL", "🔴 ALERTE : Fatigue sévère détectée"
        elif score >= 50:
            return "HIGH", "🟠 ATTENTION : Fatigue modérée"
        elif score >= 30:
            return "MEDIUM", "🟡 Signes de fatigue légère"
        elif score >= 15:
            return "LOW", "🟢 Légère fatigue"
        else:
            return "NORMAL", "✅ État normal"
    
    def get_recommendation(self, score):
        if score == 0:
            return "❌ Veuillez écrire un message compréhensible (ex: Je me sens bien aujourd'hui)"
        elif score >= 70:
            return "🛑 ARRÊT IMMÉDIAT recommandé ! Reposez-vous avant de continuer."
        elif score >= 50:
            return "☕ Pause obligatoire de 15 minutes. Café ou sieste recommandé."
        elif score >= 30:
            return "💧 Hydratez-vous et aérez la pièce. Restez vigilant."
        elif score >= 15:
            return "👀 Surveillez les signes de fatigue. Pause recommandée sous 30 min."
        else:
            return "✅ État normal. Bonne route et restez vigilant !"
    
    def get_detailed_report(self, text, typing_time=None):
        score, reasons = self.analyze(text)
        level, level_message = self.get_fatigue_level(score)
        recommendation = self.get_recommendation(score)
        
        return {
            'score': score,
            'level': level,
            'level_message': level_message,
            'recommendation': recommendation,
            'reasons': reasons,
            'text_length': len(text),
            'word_count': len(text.split()),
            'model_used': 'Analyse avancée (règles optimisées)'
        }


if __name__ == '__main__':
    print("=" * 60)
    print("TEST DU MODULE ANALYSEUR DE FATIGUE")
    print("=" * 60)
    
    a = TextFatigueAnalyzer()
    
    tests = [
        ("Message valide", "Je suis en pleine forme aujourd'hui"),
        ("Message correct", "Je suis un peu fatigué"),
        ("Message aléatoire", "hfdhhhddzb"),
        ("Message vide", ""),
    ]
    
    for name, msg in tests:
        print(f"\n📝 {name}: {msg}")
        r = a.get_detailed_report(msg)
        print(f"   Score: {r['score']}% - {r['level']}")