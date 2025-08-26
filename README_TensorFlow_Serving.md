# Camel TensorFlow Serving Integration

This project demonstrates how to use Apache Camel's TensorFlow Serving component to integrate with TensorFlow models via ngrok.

## Features

- **Periodic Model Predictions**: Automatically sends sample data to your TensorFlow Serving model every 15 seconds
- **Model Metadata Retrieval**: Fetches model metadata every 60 seconds for monitoring
- **REST API**: Provides POST endpoint for custom predictions at `http://localhost:8080/predict`
- **Health Check**: Health monitoring endpoint at `http://localhost:8080/health`
- **Error Handling**: Global exception handling with proper logging

## TensorFlow Serving Component Configuration

The project uses the following TensorFlow Serving component features:

### Supported Operations

1. **Predict**: `tensorflow-serving:predict`
   - Sends prediction requests to your TensorFlow model
   - Supports JSON input format: `{"instances": [[data]]}`

2. **Metadata**: `tensorflow-serving:metadata`
   - Retrieves model metadata including input/output specifications
   - Useful for model introspection and validation

### Configuration Options

- `modelName`: Name of the TensorFlow model (default: "my_model")
- `modelVersion`: Version of the model (default: "1")
- `host`: TensorFlow Serving host (configured via ngrok)
- `port`: TensorFlow Serving port (443 for HTTPS)
- `useHttps`: Enable HTTPS connection (true for ngrok)

## Application Properties

Configure your TensorFlow Serving connection in `application.properties`:

```properties
# TensorFlow Serving Configuration
tensorflow.serving.host=your-ngrok-url.ngrok-free.app
tensorflow.serving.port=443
tensorflow.serving.model.name=your_model_name
tensorflow.serving.model.version=1
tensorflow.serving.use.https=true
```

## API Endpoints

### 1. Prediction Endpoint
- **URL**: `POST http://localhost:8080/predict`
- **Content-Type**: `application/json`
- **Body Example**:
```json
{
  "instances": [
    [1.0, 2.0, 3.0, 4.0]
  ]
}
```

### 2. Health Check
- **URL**: `GET http://localhost:8080/health`
- **Response**:
```json
{
  "status": "UP",
  "service": "camel-tensorflow-serving"
}
```

## Testing with curl

### Send a prediction request:
```bash
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{"instances": [[1.0, 2.0, 3.0, 4.0]]}'
```

### Check health:
```bash
curl http://localhost:8080/health
```

## Dependencies

The project includes the following Camel components:

- `camel-tensorflow-serving-starter`: Core TensorFlow Serving integration
- `camel-jetty-starter`: HTTP server for REST endpoints
- `camel-http-starter`: HTTP client capabilities

## Routes Overview

1. **Timer-based Prediction Route**: Automatically calls TensorFlow Serving every 15 seconds
2. **Metadata Route**: Retrieves model metadata every 60 seconds
3. **REST Prediction Route**: Accepts POST requests for custom predictions
4. **Health Check Route**: Simple health monitoring endpoint

## Running the Application

1. Ensure your TensorFlow Serving model is accessible via ngrok
2. Update `application.properties` with your ngrok URL and model details
3. Run the Spring Boot application:
```bash
./mvnw spring-boot:run
```

## Logs

The application provides comprehensive logging with emojis for easy identification:

- 🚀 Starting predictions
- 🤖 TensorFlow responses
- 📊 Metadata requests
- 📈 Metadata responses
- 📝 Incoming requests
- ✅ Successful predictions
- ❌ Error messages
- 💚 Health checks

## TensorFlow Serving Component Reference

For more detailed information about the TensorFlow Serving component, visit:
https://camel.apache.org/components/4.10.x/tensorflow-serving-component.html
