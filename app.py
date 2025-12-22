# Library imports
import pandas as pd
import numpy as np
import tensorflow as tf
import re
from numpy import array
import os
import nltk

# IMPORTANT: Vérifier si les stopwords sont déjà téléchargés
try:
    nltk.data.find('corpora/stopwords')
    print("✓ Stopwords déjà disponibles")
except LookupError:
    print("Téléchargement des stopwords...")
    nltk.download('stopwords', quiet=True)

from keras.preprocessing.text import one_hot, Tokenizer
from keras.models import Sequential, load_model
from keras.layers import LSTM
from keras.layers.core import Activation, Dropout, Dense
from keras.layers import Flatten, GlobalMaxPooling1D, Embedding, Conv1D, LSTM
from sklearn.model_selection import train_test_split
from flask import Flask, request, jsonify, render_template
from keras_preprocessing.sequence import pad_sequences
from nltk.corpus import stopwords
from keras_preprocessing.text import tokenizer_from_json
import io
import json

# IMPORT DÉPLACÉ ICI (après les imports de base)
from b2_preprocessing_function import CustomPreprocess

stopwords_list = set(stopwords.words('english'))
maxlen = 100

# ================= CHARGEMENT DU MODÈLE (CORRIGÉ) =================
import os

# Utilisez le chemin absolu
current_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(current_dir, 'c1_lstm_model_acc_0.864.h5')

print(f"📁 Recherche du modèle à: {model_path}")
print(f"📦 Le fichier existe: {os.path.exists(model_path)}")

try:
    pretrained_lstm_model = load_model(model_path)
    print("✅ Modèle chargé avec succès")
except Exception as e:
    print(f"❌ Erreur de chargement du modèle: {e}")
    pretrained_lstm_model = None

# ================= CHARGEMENT DU TOKENIZER =================
try:
    tokenizer_path = os.path.join(current_dir, 'b3_tokenizer.json')
    with open(tokenizer_path, 'r') as f:
        data = json.load(f)
        loaded_tokenizer = tokenizer_from_json(data)
    print("✅ Tokenizer chargé avec succès")
except Exception as e:
    print(f"❌ Erreur de chargement du tokenizer: {e}")
    loaded_tokenizer = None

# Create the app object
app = Flask(__name__)

# Initialisation déplacée ici
custom = CustomPreprocess()

# Define predict function
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/health')
def health_check():
    """Route pour vérifier que tout fonctionne"""
    checks = {
        'app': 'running',
        'model_loaded': pretrained_lstm_model is not None,
        'tokenizer_loaded': loaded_tokenizer is not None,
        'model_exists': os.path.exists(model_path),
        'tokenizer_exists': os.path.exists(os.path.join(current_dir, 'b3_tokenizer.json')),
        'preprocessing_available': True
    }
    return jsonify(checks)

@app.route('/predict',methods=['POST'])
def predict():
    if pretrained_lstm_model is None or loaded_tokenizer is None:
        return render_template('index.html', 
                             prediction_text="❌ Erreur: Le modèle n'est pas chargé. Vérifiez les logs.")
    
    query_asis = [str(x) for x in request.form.values()]
    
    # Preprocess review text with earlier defined preprocess_text function
    query_processed_list = []
    for query in query_asis:
        query_processed = custom.preprocess_text(query)
        query_processed_list.append(query_processed)
        
    # Tokenising instance with earlier trained tokeniser
    query_tokenized = loaded_tokenizer.texts_to_sequences(query_processed_list)
    
    # Pooling instance to have maxlength of 100 tokens
    query_padded = pad_sequences(query_tokenized, padding='post', maxlen=maxlen)
    
    # Passing tokenised instance to the LSTM model for predictions
    query_sentiments = pretrained_lstm_model.predict(query_padded)
    
    if query_sentiments[0][0]>0.5:
        return render_template('index.html', 
                             prediction_text=f"✅ Positive Review with probable IMDb rating as: {np.round(query_sentiments[0][0]*10,1)}")
    else:
        return render_template('index.html', 
                             prediction_text=f"🔻 Negative Review with probable IMDb rating as: {np.round(query_sentiments[0][0]*10,1)}")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"🚀 Démarrage de l'application sur le port {port}")
    app.run(host="0.0.0.0", port=port, debug=False)