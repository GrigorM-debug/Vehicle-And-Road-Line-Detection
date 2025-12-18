import tensorflow_hub as hub

MobileNet_V2_MODEL_URL = "https://tfhub.dev/tensorflow/ssd_mobilenet_v2/2"
EfficientDet_D0_MODEL_URL = "https://tfhub.dev/tensorflow/efficientdet/d0/1"

def load_model():
    try:
        detector = hub.load(EfficientDet_D0_MODEL_URL)
        print("Model successfully loaded.")
        return detector
    except Exception as e:
        print(f"Error loading model: {e}")