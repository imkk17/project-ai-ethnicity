import os
import numpy as np
import tensorflow as tf
from PIL import Image
from flask import Flask, render_template, request, redirect

app = Flask(__name__)


MODEL_PATH = "fairface_model_70_percent.keras"
IMG_SIZE = 128
categories = ['White', 'Black', 'Latino_Hispanic', 'East Asian', 'Southeast Asian', 'Indian', 'Middle Eastern']

print("🧠 Chargement du modèle IA...")
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Modèle chargé et prêt !")

def generer_analyse_detaillee(ethnie, score):
    interpretations = {
        'Indian': "L'analyse suggère des caractéristiques morphologiques fréquemment observées chez les populations d'Asie du Sud. La structure du visage et les traits détectés sont corrélés avec les données de cette région.",
        'East Asian': "Les marqueurs détectés par l'IA (structure osseuse, pommettes) correspondent aux profils types des populations d'Asie de l'Est.",
        'Southeast Asian': "Le modèle a identifié des traits faciaux caractéristiques des populations d'Asie du Sud-Est, notamment au niveau de la structure cutanée et faciale.",
        'White': "Les paramètres morphologiques extraits par le modèle correspondent aux traits statistiquement associés aux populations d'origine européenne.",
        'Black': "L'IA a relevé des caractéristiques faciales et une pigmentation cutanée souvent associées aux populations d'ascendance africaine.",
        'Latino_Hispanic': "Le modèle détecte une combinaison de traits morphologiques fréquemment rencontrés dans les populations latino-américaines.",
        'Middle Eastern': "L'analyse met en évidence des structures faciales, notamment la forme du nez et des yeux, typiques des populations du Moyen-Orient."
    }
    base_text = interpretations.get(ethnie, "Analyse basée sur les marqueurs morphologiques globaux détectés par le modèle.")
    return f"Detailed Analysis\nAnalysis completed successfully\n{base_text}"

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/analyze', methods=['GET', 'POST'])
def analyze():
    if request.method == 'POST':
        file = request.files.get('file')
        if not file or file.filename == '':
            return redirect(request.url)

        
        img = Image.open(file.stream).convert("RGB")
        img_resized = img.resize((IMG_SIZE, IMG_SIZE))
        img_array = np.array(img_resized, dtype=np.float32)
        img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
        img_array = np.expand_dims(img_array, axis=0)

        predictions = model.predict(img_array, verbose=0)
        scores = predictions[0]

        liste_brute = list(zip(categories, scores))
        liste_brute.sort(key=lambda x: x[1], reverse=True)

        meilleure_ethnie, meilleur_score = liste_brute[0]
        confiance = meilleur_score * 100
        
        analyse_complete = generer_analyse_detaillee(meilleure_ethnie, confiance)
        details = [{"nom": c, "pourcentage": f"{s*100:.2f}"} for c, s in liste_brute]

        return render_template('analyze.html', 
                               detecte=meilleure_ethnie, 
                               confiance=f"{confiance:.2f}",
                               analyse_complete=analyse_complete,
                               details=details)

    return render_template('analyze.html', detecte=None)

if __name__ == '__main__':
    app.run(debug=True)