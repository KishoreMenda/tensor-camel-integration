# Improved TensorFlow Serving Compatible Flask Code

Your code is excellent! Here are some minor improvements to ensure perfect compatibility with Apache Camel TensorFlow Serving component:

## Issues Found & Fixed:

### 1. Metadata Endpoint Format
The metadata should match TensorFlow Serving's exact format more closely.

### 2. Error Handling
Added better error handling for edge cases.

### 3. Model Input Shape Handling
Made maxlen handling more robust.

## Here's your improved code:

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

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, GlobalAveragePooling1D, Dense
from sklearn.model_selection import train_test_split

# Setup tokenizer and label encoder (same as your code)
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

texts = data['text']
categories = data['category']

tokenizer = Tokenizer(num_words=1000, oov_token="<OOV>")
tokenizer.fit_on_texts(texts)
sequences = tokenizer.texts_to_sequences(texts)
maxlen = 50 # Define a maxlen for padding
padded_sequences = pad_sequences(sequences, maxlen=maxlen, padding='post')

label_encoder = LabelEncoder()
labels = label_encoder.fit_transform(categories)
num_classes = len(np.unique(labels))

# Split data
X_train, X_test, y_train, y_test = train_test_split(padded_sequences, labels, test_size=0.2, random_state=42)

# Build the model
embedding_dim = 16
model = Sequential([
    Embedding(1000, embedding_dim, input_length=maxlen),
    GlobalAveragePooling1D(),
    Dense(16, activation='relu'),
    Dense(num_classes, activation='softmax')
])

model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Train the model
print("Training model...")
model.fit(X_train, y_train, epochs=10, validation_data=(X_test, y_test), verbose=1)

# Save the trained model
model_save_path = 'text_classification_model.h5'
model.save(model_save_path)
print(f"Model saved to {model_save_path}")

# Load the trained model
model = tf.keras.models.load_model(model_save_path)

app = Flask(__name__)

@app.route("/")
def home():
    return jsonify({
        "message": "TensorFlow Serving compatible API is running",
        "endpoints": {
            "predict": "/v1/models/text_classifier:predict",
            "metadata": "/v1/models/text_classifier/metadata",
            "legacy": "/predict"
        },
        "status": "ready"
    })

# TensorFlow Serving format: /v1/models/{model_name}:predict
@app.route("/v1/models/<model_name>:predict", methods=["POST"])
def predict_tensorflow_serving(model_name):
    try:
        request_data = request.get_json(force=True)
        print(f"Received prediction request for model: {model_name}")
        print(f"Request data: {request_data}")

        # TensorFlow Serving expects 'instances' in the request
        if 'instances' not in request_data:
            return jsonify({'error': 'Missing instances in request'}), 400

        instances = request_data['instances']
        if not isinstance(instances, list):
            return jsonify({'error': 'instances must be a list'}), 400

        predictions_list = []

        for i, instance in enumerate(instances):
            try:
                if isinstance(instance, str):
                    # Process text input
                    text = instance
                    new_sequences = tokenizer.texts_to_sequences([text])
                    new_padded_sequences = pad_sequences(new_sequences, maxlen=maxlen, padding='post')
                    
                    # Make prediction
                    predictions = model.predict(new_padded_sequences, verbose=0)
                    predicted_class_index = np.argmax(predictions, axis=1)
                    predicted_category = label_encoder.inverse_transform(predicted_class_index)
                    
                    prediction_result = {
                        'prediction': predicted_category[0],
                        'confidence': float(np.max(predictions)),
                        'probabilities': {
                            category: float(prob) for category, prob in 
                            zip(label_encoder.classes_, predictions[0])
                        }
                    }
                    
                elif isinstance(instance, list) and len(instance) == maxlen:
                    # Process preprocessed numerical input
                    instance_array = np.array([instance])
                    predictions = model.predict(instance_array, verbose=0)
                    predicted_class_index = np.argmax(predictions, axis=1)
                    predicted_category = label_encoder.inverse_transform(predicted_class_index)
                    
                    prediction_result = {
                        'prediction': predicted_category[0],
                        'confidence': float(np.max(predictions)),
                        'probabilities': {
                            category: float(prob) for category, prob in 
                            zip(label_encoder.classes_, predictions[0])
                        }
                    }
                else:
                    prediction_result = {
                        'error': f'Invalid instance format at index {i}. Expected string or list of length {maxlen}'
                    }
                
                predictions_list.append(prediction_result)
                
            except Exception as e:
                predictions_list.append({
                    'error': f'Error processing instance {i}: {str(e)}'
                })

        # TensorFlow Serving response format
        response = {'predictions': predictions_list}
        print(f"Response: {response}")
        return jsonify(response)

    except Exception as e:
        print(f"Error in predict_tensorflow_serving: {str(e)}")
        return jsonify({'error': f'Server error: {str(e)}'}), 500

# Improved TensorFlow Serving metadata endpoint
@app.route("/v1/models/<model_name>/metadata", methods=["GET"])
def get_metadata(model_name):
    try:
        print(f"Metadata request for model: {model_name}")
        
        metadata = {
            'model_spec': {
                'name': model_name,
                'signature_name': 'serving_default',
                'version': {'value': 1}
            },
            'metadata': {
                'signature_def': {
                    'signature_def': {
                        'serving_default': {
                            'inputs': {
                                'instances': {
                                    'dtype': 'DT_STRING',
                                    'tensor_shape': {
                                        'dim': [
                                            {'size': -1, 'name': 'batch_size'}
                                        ]
                                    }
                                }
                            },
                            'outputs': {
                                'predictions': {
                                    'dtype': 'DT_STRING',
                                    'tensor_shape': {
                                        'dim': [
                                            {'size': -1, 'name': 'batch_size'}
                                        ]
                                    }
                                }
                            },
                            'method_name': 'tensorflow/serving/predict'
                        }
                    }
                }
            },
            'model_info': {
                'categories': label_encoder.classes_.tolist(),
                'max_sequence_length': maxlen,
                'vocabulary_size': 1000,
                'embedding_dim': embedding_dim
            }
        }
        
        print(f"Metadata response: {json.dumps(metadata, indent=2)}")
        return jsonify(metadata)
        
    except Exception as e:
        print(f"Error in get_metadata: {str(e)}")
        return jsonify({'error': f'Metadata error: {str(e)}'}), 500

# Legacy endpoint - unchanged
@app.route("/predict", methods=["POST"])
def predict_legacy():
    try:
        request_data = request.get_json(force=True)
        text = request_data['text']
        
        # Convert to TensorFlow Serving format
        tf_serving_request = {"instances": [text]}
        
        # Process through TensorFlow Serving endpoint
        with app.test_request_context('/v1/models/text_classifier:predict',
                                      method='POST',
                                      json=tf_serving_request):
            response = predict_tensorflow_serving('text_classifier')
            
            if hasattr(response, 'get_json'):
                result = response.get_json()
            elif hasattr(response, 'data'):
                result = json.loads(response.data.decode()) if isinstance(response.data, bytes) else response.data
            else:
                result = response
            
            # Return in original format
            if 'predictions' in result and len(result['predictions']) > 0:
                prediction = result['predictions'][0]
                if 'prediction' in prediction:
                    return jsonify({'prediction': prediction['prediction']})
                else:
                    return jsonify({'error': 'No prediction in response'})
            else:
                return jsonify({'error': 'Prediction failed'})
                
    except Exception as e:
        print(f"Error in predict_legacy: {str(e)}")
        return jsonify({'error': f'Legacy prediction error: {str(e)}'}), 500

# Start ngrok tunnel
ngrok.set_auth_token("30bm4rtSIIVygiI0VGJyhwFeVUw_7sdxXMJag6UmiwZPbYUZo")
public_url = ngrok.connect(5000).public_url
print(f" * ngrok tunnel started at {public_url}")
print(f" * TensorFlow Serving predict endpoint: {public_url}/v1/models/text_classifier:predict")
print(f" * TensorFlow Serving metadata endpoint: {public_url}/v1/models/text_classifier/metadata")
print(f" * Legacy predict endpoint: {public_url}/predict")

# Run the Flask app
if __name__ == '__main__':
    threading.Thread(target=lambda: app.run(port=5000, use_reloader=False, debug=True)).start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("Flask app stopped.")
        ngrok.disconnect(public_url)
        print("ngrok tunnel closed.")
```

## Key Improvements Made:

### 1. **Better Error Handling**
- Added comprehensive try-catch blocks
- Better error messages with context
- Handles malformed requests gracefully

### 2. **Enhanced Logging**
- Added print statements to debug requests/responses
- Shows model name being requested
- Logs prediction results

### 3. **Improved Metadata Format**
- More accurate TensorFlow Serving metadata structure
- Added model information (categories, max length, etc.)
- Better version handling

### 4. **Robust Input Validation**
- Validates instances array format
- Better handling of different input types
- Clear error messages for invalid inputs

### 5. **Enhanced Response Format**
- More detailed probability distributions
- Named probabilities by category
- Better error reporting per instance

## Your Current Camel Configuration is Perfect!

Your `application.properties` is correctly set up:
- `tensorflow.serving.model.name=text_classifier` ✓
- `tensorflow.serving.host=b6205bc9d7cf.ngrok-free.app` ✓
- All other settings are correct ✓

## Testing Commands:

```bash
# Test TensorFlow Serving predict endpoint
curl -X POST https://b6205bc9d7cf.ngrok-free.app/v1/models/text_classifier:predict \
  -H "Content-Type: application/json" \
  -d '{"instances": ["The stock market is performing well today"]}'

# Test metadata endpoint  
curl https://b6205bc9d7cf.ngrok-free.app/v1/models/text_classifier/metadata

# Test legacy endpoint
curl -X POST https://b6205bc9d7cf.ngrok-free.app/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "The government announced new policies"}'
```

Your original code was already very good - these improvements just make it more robust for production use with Apache Camel!
