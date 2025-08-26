# TensorFlow Serving Compatible Flask API

To use the TensorFlow Camel components with your Flask API, you need to modify your Flask code to mimic TensorFlow Serving endpoints and data formats.

## Required Flask API Changes

Replace your current Flask code with this TensorFlow Serving-compatible version:

```python
from flask import Flask, request, jsonify
from pyngrok import ngrok
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np
import json
from tensorflow.keras.preprocessing.text import Tokenizer
from sklearn.preprocessing import LabelEncoder
import threading
import time

# Load the trained model (same as before)
model_save_path = 'text_classification_model.h5'
model = tf.keras.models.load_model(model_save_path)

# Setup tokenizer and label encoder (same as before)
data = {'text': ["The stock market is soaring today.",
                 "Latest updates on the football match.",
                 "New discovery in space exploration.",
                 "Government announces new policy.",
                 "Team wins championship title.",
                 "Inflation rates are on the rise.",
                 "Scientists discover new planet.",
                 "Election results are in.",
                 "Player scores winning goal.",
                 "Economy shows signs of recovery."],
        'category': ["Finance", "Sports", "Science", "Politics", "Sports",
                     "Finance", "Science", "Politics", "Sports", "Finance"]}

tokenizer = Tokenizer(num_words=1000, oov_token="<OOV>")
tokenizer.fit_on_texts(data['text'])

label_encoder = LabelEncoder()
label_encoder.fit_transform(data['category'])

app = Flask(__name__)

# TensorFlow Serving compatible endpoints
@app.route("/")
def home():
    return "TensorFlow Serving compatible API is running."

# TensorFlow Serving format: /v1/models/{model_name}:predict
@app.route("/v1/models/<model_name>:predict", methods=["POST"])
def predict_tensorflow_serving(model_name):
    try:
        data = request.get_json(force=True)
        
        # TensorFlow Serving expects 'instances' in the request
        if 'instances' not in data:
            return jsonify({'error': 'Missing instances in request'}), 400
            
        instances = data['instances']
        predictions_list = []
        
        for instance in instances:
            # For text classification, we expect the instance to be text or preprocessed data
            if isinstance(instance, str):
                # If it's a string, preprocess it
                text = instance
                new_sequences = tokenizer.texts_to_sequences([text])
                maxlen = model.input_shape[1] if model.input_shape else 50
                new_padded_sequences = pad_sequences(new_sequences, maxlen=maxlen, padding='post')
                
                # Make prediction
                predictions = model.predict(new_padded_sequences, verbose=0)
                predicted_class_index = np.argmax(predictions, axis=1)
                predicted_category = label_encoder.inverse_transform(predicted_class_index)
                
                predictions_list.append({
                    'prediction': predicted_category[0],
                    'confidence': float(np.max(predictions)),
                    'probabilities': predictions[0].tolist()
                })
            elif isinstance(instance, list):
                # If it's already preprocessed data (list of numbers)
                instance_array = np.array([instance])
                predictions = model.predict(instance_array, verbose=0)
                predicted_class_index = np.argmax(predictions, axis=1)
                predicted_category = label_encoder.inverse_transform(predicted_class_index)
                
                predictions_list.append({
                    'prediction': predicted_category[0],
                    'confidence': float(np.max(predictions)),
                    'probabilities': predictions[0].tolist()
                })
        
        # TensorFlow Serving response format
        return jsonify({'predictions': predictions_list})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# TensorFlow Serving format: /v1/models/{model_name}/metadata
@app.route("/v1/models/<model_name>/metadata", methods=["GET"])
def get_metadata(model_name):
    try:
        metadata = {
            'model_spec': {
                'name': model_name,
                'signature_name': 'serving_default',
                'version': '1'
            },
            'metadata': {
                'signature_def': {
                    'serving_default': {
                        'inputs': {
                            'input': {
                                'dtype': 'DT_STRING',
                                'tensor_shape': {
                                    'dim': [{'size': -1, 'name': 'batch_size'}]
                                }
                            }
                        },
                        'outputs': {
                            'prediction': {
                                'dtype': 'DT_STRING',
                                'tensor_shape': {
                                    'dim': [{'size': -1, 'name': 'batch_size'}]
                                }
                            }
                        }
                    }
                }
            }
        }
        return jsonify(metadata)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# Compatibility endpoint for your existing /predict
@app.route("/predict", methods=["POST"])
def predict_legacy():
    data = request.get_json(force=True)
    text = data['text']
    
    # Convert to TensorFlow Serving format
    tf_serving_request = {"instances": [text]}
    
    # Process through TensorFlow Serving endpoint
    with app.test_request_context('/v1/models/text_classifier:predict', 
                                  method='POST', 
                                  json=tf_serving_request):
        response = predict_tensorflow_serving('text_classifier')
        if isinstance(response.data, bytes):
            result = json.loads(response.data.decode())
        else:
            result = response.get_json()
        
        # Return in your original format
        if 'predictions' in result and len(result['predictions']) > 0:
            return jsonify({'prediction': result['predictions'][0]['prediction']})
        else:
            return jsonify({'error': 'Prediction failed'}), 500

# Start ngrok tunnel
ngrok.set_auth_token("30bm4rtSIIVygiI0VGJyhwFeVUw_7sdxXMJag6UmiwZPbYUZo")
public_url = ngrok.connect(5000).public_url
print(f" * ngrok tunnel started at {public_url}")

# Run the Flask app
if __name__ == '__main__':
    threading.Thread(target=lambda: app.run(port=5000, use_reloader=False)).start()
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("Flask app stopped.")
        ngrok.disconnect(public_url)
        print("ngrok tunnel closed.")
```

## Key Changes Made:

1. **Added TensorFlow Serving endpoints**:
   - `/v1/models/{model_name}:predict` - For predictions
   - `/v1/models/{model_name}/metadata` - For model metadata

2. **TensorFlow Serving data format**:
   - Input: `{"instances": ["text to classify"]}`
   - Output: `{"predictions": [{"prediction": "category", "confidence": 0.95}]}`

3. **Kept backward compatibility**:
   - Your original `/predict` endpoint still works
   - Internally converts to TensorFlow Serving format

## Testing the Updated API:

### TensorFlow Serving format:
```bash
curl -X POST https://your-ngrok-url.ngrok-free.app/v1/models/text_classifier:predict \
  -H "Content-Type: application/json" \
  -d '{"instances": ["The stock market is doing well today"]}'
```

### Metadata:
```bash
curl https://your-ngrok-url.ngrok-free.app/v1/models/text_classifier/metadata
```

### Legacy format (still works):
```bash
curl -X POST https://your-ngrok-url.ngrok-free.app/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "The stock market is doing well today"}'
```

## Update Your Camel Configuration:

Update your `application.properties`:
```properties
tensorflow.serving.model.name=text_classifier
```

Now your Camel TensorFlow Serving component will work correctly with your Flask API!
