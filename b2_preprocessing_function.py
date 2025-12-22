import re
import nltk
from nltk.corpus import stopwords

# NLTK trouvera les données grâce à la variable d'environnement du Dockerfile
stopwords_list = set(stopwords.words('english'))

TAG_RE = re.compile(r'<[^>]+>')

def remove_tags(text):
    return TAG_RE.sub('', text)

class CustomPreprocess():
    def __init__(self):
        pass

    def preprocess_text(self, sen):
        sen = sen.lower()
        sentence = remove_tags(sen)
        sentence = re.sub('[^a-zA-Z]', ' ', sentence)
        sentence = re.sub(r"\s+[a-zA-Z]\s+", ' ', sentence)
        sentence = re.sub(r'\s+', ' ', sentence)
        
        pattern = re.compile(r'\b(' + r'|'.join(stopwords_list) + r')\b\s*')
        sentence = pattern.sub('', sentence)
        
        return sentence