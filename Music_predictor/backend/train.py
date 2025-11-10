from extractor import audio_to_embedding
from torchvggish import vggish
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import joblib
import numpy as np
import os

DATA_PATH = r"C:\Users\darkr\OneDrive\Documentos\Prog_web\Proyecto_IA\Music_predictor\data\genres_original"
MODEL_PATH = "genre_classifier.pkl"

X, y = [], []

for genre in os.listdir(DATA_PATH):
    genre_path = os.path.join(DATA_PATH, genre)
    if os.path.isdir(genre_path):
        for file in os.listdir(genre_path):
            if file.endswith((".wav", ".mp3")):
                audio_path = os.path.join(genre_path, file)
                try:
                    emb = audio_to_embedding(audio_path)
                    X.append(emb)
                    y.append(genre)
                except Exception as e:
                    print(f"Error con {file}: {e}")

print(f"✅ Total audios cargados: {len(X)}")
print(f"🎵 Géneros detectados: {set(y)}")


X = np.array(X)
label_encoder = LabelEncoder()
y_enc = label_encoder.fit_transform(y)

# Dividir en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(X, y_enc, test_size=0.2, random_state=42)

# Entrenar clasificador
clf = RandomForestClassifier(n_estimators=100)
clf.fit(X_train, y_train)

print(f"✅ Precisión de entrenamiento: {clf.score(X_test, y_test):.2f}")

# Guardar modelo y encoder
joblib.dump(clf, MODEL_PATH)
print(f"💾 Modelo guardado en {MODEL_PATH}")
joblib.dump(label_encoder, "label_encoder.pkl")
print("💾 Codificador de etiquetas guardado en label_encoder.pkl")

