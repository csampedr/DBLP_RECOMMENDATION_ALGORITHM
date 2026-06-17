import nltk

# Lista de recursos que tu proyecto necesita
resources = [
    "punkt",                         # Tokenización
    "averaged_perceptron_tagger_eng",# POS tagging (nuevo nombre en NLTK)
    "wordnet",                       # Lematización
    "stopwords"                      # Stopwords
]

for res in resources:
    try:
        nltk.data.find(res if "/" in res else f"corpora/{res}")
        print(f"✔ Recurso '{res}' ya disponible")
    except LookupError:
        print(f"⬇ Descargando recurso faltante: {res}")
        nltk.download(res)

print("✅ Todos los recursos NLTK están listos")
