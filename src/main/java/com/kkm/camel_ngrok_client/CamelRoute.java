package com.kkm.camel_ngrok_client;

import org.apache.camel.builder.RouteBuilder;
import org.springframework.stereotype.Component;

@Component
public class CamelRoute extends RouteBuilder {
    @Override
    public void configure() {
        // Route 1: Using TensorFlow Serving for prediction with sample data
        from("timer:tfServingCaller?period=10000") // every 10 seconds
            .log("🚀 Starting TensorFlow Serving prediction...")
            .setBody(constant("{\"instances\": [[1.0, 2.0, 3.0, 4.0]]}")) // Sample input data
            .setHeader("Content-Type", constant("application/json"))
            .to("tensorflow-serving:predict?modelName=my_model&modelVersion=1&host=adaff192bf02.ngrok-free.app&port=443&useHttps=true")
            .log("🤖 TensorFlow Serving Response: ${body}")
            .end();

        // Route 2: Alternative route for model metadata retrieval
        from("timer:tfMetadata?period=30000") // every 30 seconds
            .log("📊 Fetching model metadata...")
            .to("tensorflow-serving:metadata?modelName=my_model&host=adaff192bf02.ngrok-free.app&port=443&useHttps=true")
            .log("📈 Model Metadata: ${body}")
            .end();

        // Route 3: HTTP endpoint to trigger predictions with custom data
        from("jetty:http://0.0.0.0:8080/predict")
            .log("� Received prediction request: ${body}")
            .to("tensorflow-serving:predict?modelName=my_model&modelVersion=1&host=adaff192bf02.ngrok-free.app&port=443&useHttps=true")
            .log("✅ Prediction result: ${body}")
            .end();
    }
}
