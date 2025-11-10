from flask import Flask, jsonify, render_template, request
import os
from predict import predecir_genero

#Inicializar la aplicación Flask
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(
    __name__,
    static_folder=os.path.join(BASE_DIR, "static"),
    template_folder=os.path.join(BASE_DIR, "templates")
)


UPLOAD_FOLDER = os.path.join(app.static_folder, 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'Archivo de audio no enviado'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Archivo vacio'}), 400

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)
    
    resultados = predecir_genero(file.filename)
    if resultados:
        return jsonify({'resultados': resultados})
    else:
        return jsonify({'error': 'No se pudo predecir el género'}), 500
    
    
print("Rutas registradas en Flask:", [str(r) for r in app.url_map.iter_rules()])

if __name__ == '__main__':
    app.run(debug=True)