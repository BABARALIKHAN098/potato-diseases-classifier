import os
from flask import Flask, render_template, request, url_for, send_from_directory
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image
from werkzeug.utils import secure_filename

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'potatoes.h5')
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

MODEL = load_model(MODEL_PATH, compile=False)
CLASS_NAMES = ['Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy']


def preprocess_image(file_storage):
    img = Image.open(file_storage).convert('RGB')
    img = img.resize((256, 256))
    arr = np.array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr


@app.route('/', methods=['GET'])
def home():
    return render_template('home.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files or request.files['file'].filename == '':
        return render_template('home.html', error='Please upload an image first.')

    file_storage = request.files['file']
    filename = secure_filename(file_storage.filename)
    save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file_storage.save(save_path)

    image_array = preprocess_image(file_storage)
    prediction = MODEL.predict(image_array, verbose=0)[0]
    predicted_idx = int(np.argmax(prediction))
    confidence = float(prediction[predicted_idx]) * 100

    label = CLASS_NAMES[predicted_idx]
    if label == 'Potato___Early_blight':
        result_text = 'The leaf shows signs of Early Blight.'
    elif label == 'Potato___Late_blight':
        result_text = 'The leaf shows signs of Late Blight.'
    else:
        result_text = 'The leaf looks healthy.'

    return render_template(
        'home.html',
        prediction=label,
        result_text=result_text,
        confidence=f'{confidence:.2f}%',
        image_path=url_for('uploaded_file', filename=filename),
    )


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


if __name__ == '__main__':
    app.run(debug=True)
