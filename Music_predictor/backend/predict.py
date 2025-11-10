import os
import torch
import joblib
import numpy as np
import librosa
from torchvggish import vggish
from torchvggish import vggish, vggish_input


# Rutas base
UPLOAD_FOLDER = os.path.join("..", "backend", "static", "uploads")

# Cargar el modelo entrenado
model = joblib.load("genre_classifier.pkl")
label_encoder = joblib.load("label_encoder.pkl")


# Inicializar VGGish
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
vgg = vggish()
vgg.eval().to(device)

# Función para extraer embeddings
def extraer_embeddings(fragmento, sr):
    mel = vggish_input.waveform_to_examples(fragmento, sr)
    with torch.no_grad():
        emb = vgg(mel.to(device))
    return emb.cpu().numpy()

# Fragmentar audios largos (por ejemplo 10 segundos)
def fragmentar_audio(path, duracion_fragmento=10):
    audio, sr = librosa.load(path, sr=16000)
    total_duracion = len(audio) / sr
    fragmentos = []
    for i in range(0, int(total_duracion), duracion_fragmento):
        start = i * sr
        end = start + duracion_fragmento * sr
        fragmentos.append(audio[start:end])
    return fragmentos, sr

# Función principal de predicción
def predecir_genero(nombre_archivo, top_k=3):
    ruta_audio = os.path.join(UPLOAD_FOLDER, nombre_archivo)

    if not os.path.exists(ruta_audio):
        print(f"⚠️ El archivo {ruta_audio} no existe.")
        return None

    fragmentos, sr = fragmentar_audio(ruta_audio)
    embeddings_totales = []

    print(f"🎧 Procesando {len(fragmentos)} fragmentos de {nombre_archivo}...")

    for frag in fragmentos:
        emb = extraer_embeddings(frag, sr)
        embeddings_totales.append(np.mean(emb, axis=0))

    if not embeddings_totales:
        print("⚠️ No se pudieron extraer fragmentos válidos.")
        return None

    X = np.mean(embeddings_totales, axis=0).reshape(1, -1)
    probs = model.predict_proba(X)[0]
    indices_top = np.argsort(probs)[::-1][:top_k]

    resultados = [
        {"genero": label_encoder.classes_[i], "probabilidad": float(probs[i])}
        for i in indices_top
    ]

    print("\n🎵 Resultados:")
    for r in resultados:
        print(f" - {r['genero']}: {r['probabilidad']*100:.2f}%")

    return resultados

# Ejemplo de prueba directa
if __name__ == "__main__":
    # Busca el último archivo subido
    archivos = sorted(os.listdir(UPLOAD_FOLDER), key=lambda x: os.path.getmtime(os.path.join(UPLOAD_FOLDER, x)), reverse=True)
    if archivos:
        ultimo = archivos[0]
        print(f"🎶 Último archivo encontrado: {ultimo}")
        resultados = predecir_genero(ultimo)
        if resultados:
            print(f"\n✅ Género más probable: {resultados[0]['genero']}")
    else:
        print("⚠️ No hay archivos en static/uploads/")
