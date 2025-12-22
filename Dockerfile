# Image de base
FROM python:3.9-slim

# Variables d'environnement
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV NLTK_DATA=/app/nltk_data

WORKDIR /app

# Installation des dépendances
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Téléchargement des stopwords (NLTK)
RUN mkdir -p /app/nltk_data && \
    python -m nltk.downloader -d /app/nltk_data stopwords

# Copie du reste des fichiers
COPY . .

# --- CHANGEMENT POUR HUGGING FACE ---
# Hugging Face attend obligatoirement le port 7860
EXPOSE 7860

# Commande de lancement modifiée pour le port 7860
CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "1", "--threads", "8", "--timeout", "0", "app:app"]