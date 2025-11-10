

import torch
from torchvggish import vggish, vggish_input
import numpy as np
import soundfile as sf

# Inicializa el modelo
embedding_model = vggish()
embedding_model.eval()

def audio_to_embedding(path_or_file, sr=16000):
    # si es un path
    if isinstance(path_or_file, str):
        wav_path = path_or_file
    else:
        wav_path = path_or_file

    # convierte WAV a ejemplos para VGGish
    examples = vggish_input.wavfile_to_examples(wav_path)
    with torch.no_grad():
        embeddings = embedding_model(examples)
    # podrías promediar los embeddings o usar otra agregación
    emb_np = embeddings.mean(dim=0).cpu().numpy()
    return emb_np
