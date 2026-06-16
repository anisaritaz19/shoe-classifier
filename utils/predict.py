import numpy as np
from PIL import Image
import tensorflow as tf
import os

CLASS_NAMES = ['Boot', 'Sandal', 'Shoe']
IMG_SIZE = (224, 224)

_model = None


def load_model():
    """Load model once and cache it."""
    global _model
    if _model is None:
        model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'model', 'shoe_classifier.keras')
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found at {model_path}. "
                "Please run train_model.py first to train and save the model."
            )
        _model = tf.keras.models.load_model(model_path)
    return _model


def preprocess_image(image_path: str) -> np.ndarray:
    """Load and preprocess image for prediction."""
    img = Image.open(image_path).convert('RGB')
    img = img.resize(IMG_SIZE)
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def predict_image(image_path: str) -> dict:
    """
    Predict the class of a shoe image.

    Returns:
        dict with keys: class_name, confidence, all_scores
    """
    model = load_model()
    img_array = preprocess_image(image_path)
    predictions = model.predict(img_array, verbose=0)
    probabilities = predictions[0]

    predicted_idx = int(np.argmax(probabilities))
    predicted_class = CLASS_NAMES[predicted_idx]
    confidence = float(probabilities[predicted_idx]) * 100

    all_scores = {
        CLASS_NAMES[i]: round(float(probabilities[i]) * 100, 2)
        for i in range(len(CLASS_NAMES))
    }

    return {
        'class_name': predicted_class,
        'confidence': round(confidence, 2),
        'all_scores': all_scores,
    }
