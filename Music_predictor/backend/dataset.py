import os
import zipfile
import shutil

# Dataset de géneros musicales (versión de Andrada Olteanu)
DATASET = "andradaolteanu/gtzan-dataset-music-genre-classification"

DATA_PATH = r"C:\Users\darkr\OneDrive\Documentos\Prog_web\Proyecto_IA\Music_predictor\data"
ZIP_PATH = os.path.join(DATA_PATH, "gtzan-dataset-music-genre-classification.zip")

# Crear carpeta base si no existe
os.makedirs(DATA_PATH, exist_ok=True)

# Descargar dataset desde Kaggle
print("⬇️ Descargando dataset desde Kaggle...")
os.system(f'kaggle datasets download -d {DATASET} -p "{DATA_PATH}"')

# Extraer el archivo ZIP
print("📦 Extrayendo dataset...")
with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
    zip_ref.extractall(DATA_PATH)

# Buscar automáticamente la carpeta 'genres_original'
EXTRACTED_PATH = None
for root, dirs, _ in os.walk(DATA_PATH):
    if "genres_original" in dirs:
        EXTRACTED_PATH = os.path.join(root, "genres_original")
        break

if not EXTRACTED_PATH:
    raise FileNotFoundError("❌ No se encontró la carpeta 'genres_original' dentro del dataset extraído.")

# Filtrar géneros
print("🎵 Filtrar generos por: blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock")
filtered_genres = ["blues", "classical", "country", "disco", "hiphop", "jazz", "metal", "pop", "reggae", "rock"]

for genre_folder in os.listdir(EXTRACTED_PATH):
    genre_path = os.path.join(EXTRACTED_PATH, genre_folder)
    if os.path.isdir(genre_path) and genre_folder not in filtered_genres:
        shutil.rmtree(genre_path)

print("✅ Dataset ligero listo en:", EXTRACTED_PATH)
