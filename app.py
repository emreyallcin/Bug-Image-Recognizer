from flask import Flask, render_template, request, jsonify
import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
import io
import base64

app = Flask(__name__)

model = None
try:
    model = keras.models.load_model('bug_classifier_final.keras')
except:
    try:
        model = keras.models.load_model('bug_classifier_final.h5')
    except Exception as e:
        print(f"Error loading model: {e}")

class_names = ['Aedes', 'Ixodes_Ricinus', 'Not_Both']

def preprocess_image(image, target_size=(224, 224)):
    """Preprocess image for model prediction"""
    image = image.resize(target_size)
    img_array = np.array(image)

    if len(img_array.shape) == 2:
        img_array = np.stack([img_array] * 3, axis=-1)
    elif img_array.shape[2] == 4:
        img_array = img_array[:, :, :3]
    
    img_array = img_array.astype('float32') / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    if 'image' not in request.files:
        return jsonify({'error': 'No image file'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    try:
        image = Image.open(io.BytesIO(file.read()))
        img_array = preprocess_image(image)
        
        predictions = model.predict(img_array, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        predicted_class = class_names[predicted_class_idx]
        
        # Format class name: replace underscore with space
        predicted_class = predicted_class.replace('_', ' ')
        
        img_buffer = io.BytesIO()
        image.save(img_buffer, format='PNG')
        img_str = base64.b64encode(img_buffer.getvalue()).decode()
        
        return jsonify({
            'predicted_class': predicted_class,
            'image': img_str
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)

