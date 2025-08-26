package com.kkm.camel_ngrok_client;

import org.apache.camel.builder.RouteBuilder;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;

@Component
public class CamelRouteImproved extends RouteBuilder {
    
    @Value("${tensorflow.serving.host:2a8691c53145.ngrok-free.app}")
    private String tfServingHost;
    
    @Value("${tensorflow.serving.port:443}")
    private String tfServingPort;
    
    @Value("${tensorflow.serving.model.name:my_model}")
    private String modelName;
    
    @Value("${tensorflow.serving.model.version:1}")
    private String modelVersion;
    
    @Override
    public void configure() {
        // Global exception handling
        onException(Exception.class)
            .handled(true)
            .log("❌ Error occurred: ${exception.message}")
            .setBody(constant("Error in processing"))
            .end();
        
        // Route 1: Periodic TensorFlow Serving prediction calls
        from("timer:tfServingCaller?period=15000") // every 15 seconds
            .log("🚀 Starting TensorFlow Serving prediction...")
            .setBody(constant("{\"instances\": [\"The stock market is performing well today.\"]}")) // Sample text data
            .setHeader("Content-Type", constant("application/json"))
            .toF("tensorflow-serving:predict?modelName=%s&modelVersion=%s&host=%s&port=%s&useHttps=true", 
                 modelName, modelVersion, tfServingHost, tfServingPort)
            .log("🤖 TensorFlow Serving Response: ${body}")
            .end();

        // Route 2: Model metadata retrieval
        from("timer:tfMetadata?period=60000") // every 60 seconds
            .log("📊 Fetching model metadata...")
            .toF("tensorflow-serving:metadata?modelName=%s&host=%s&port=%s&useHttps=true", 
                 modelName, tfServingHost, tfServingPort)
            .log("📈 Model Metadata: ${body}")
            .end();

        // Route 3: REST endpoint for custom predictions
        from("jetty:http://0.0.0.0:8080/predict?httpMethodRestrict=POST")
            .log("📝 Received prediction request: ${body}")
            .choice()
                .when(body().isNull())
                    .setBody(constant("{\"error\": \"Request body is required\"}"))
                    .setHeader("Content-Type", constant("application/json"))
                .when(body().isEqualTo(""))
                    .setBody(constant("{\"error\": \"Request body cannot be empty\"}"))
                    .setHeader("Content-Type", constant("application/json"))
                .otherwise()
                    .toF("tensorflow-serving:predict?modelName=%s&modelVersion=%s&host=%s&port=%s&useHttps=true", 
                         modelName, modelVersion, tfServingHost, tfServingPort)
                    .log("✅ Prediction result: ${body}")
            .end();
            
        // Route 4: Health check endpoint
        from("jetty:http://0.0.0.0:8080/health")
            .setBody(constant("{\"status\": \"UP\", \"service\": \"camel-tensorflow-serving\"}"))
            .setHeader("Content-Type", constant("application/json"))
            .log("💚 Health check requested");
    }
}
