#ifndef MODEL_SETUP_H
#define MODEL_SETUP_H

//#include <tensorflowlite.h>
#include <Chirale_TensorFlowLite.h> // apparently this is the tflite official implementation on the Arduino IDE

#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/micro/micro_mutable_op_resolver.h>
#include <tensorflow/lite/schema/schema_generated.h>
//#include <tensorflow/lite/version.h>

#include "autoencoder_model.h"
#include "classifier_model.h"

// ================================================
// SPECIFY OPS YOU'RE USING WITH OpResolver
// ================================================
// Only FullyConnected and Relu - saves RAM

namespace {
// Tensor arenas - pre-allocated memory for intermediate tensors
constexpr int kAutoencoderArenaSize = 20000;  // Adjust if AllocateTensors fails
constexpr int kClassifierArenaSize = 20000;

uint8_t autoencoder_arena[kAutoencoderArenaSize];
uint8_t classifier_arena[kClassifierArenaSize];

// Interpreter and tensor pointers
tflite::MicroInterpreter* autoencoder_interpreter = nullptr;
TfLiteTensor* autoencoder_input = nullptr;
TfLiteTensor* autoencoder_output = nullptr;

tflite::MicroInterpreter* classifier_interpreter = nullptr;
TfLiteTensor* classifier_input = nullptr;
TfLiteTensor* classifier_output = nullptr;
}  // namespace

// ================================================
// LOAD A MODEL INTO AN INTERPRETER
// ================================================
inline bool setupModels() {
    Serial.println("\n[Step 2] Specify ops you're using with OpResolver");
    Serial.println("  Using only: FullyConnected, Relu");
    
    // Autoencoder setup
    static tflite::MicroMutableOpResolver<2> autoencoder_resolver;
    autoencoder_resolver.AddFullyConnected();
    autoencoder_resolver.AddRelu();
    
    Serial.println("\n[Step 3] Load a model into an Interpreter");
    Serial.println("  Loading autoencoder...");
    
    static tflite::MicroInterpreter static_autoencoder(
        tflite::GetModel(autoencoder_model),
        autoencoder_resolver,
        autoencoder_arena,
        kAutoencoderArenaSize
    );
    autoencoder_interpreter = &static_autoencoder;
    
    if (autoencoder_interpreter->AllocateTensors() != kTfLiteOk) {
        Serial.println("ERROR: Autoencoder AllocateTensors() failed!");
        Serial.print("  Current arena size: ");
        Serial.print(kAutoencoderArenaSize);
        Serial.println(" bytes - try increasing it");
        return false;
    }
    autoencoder_input = autoencoder_interpreter->input(0);
    autoencoder_output = autoencoder_interpreter->output(0);
    Serial.println("  Autoencoder loaded successfully");
    
    // Classifier setup
    Serial.println("  Classifier: FullyConnected, Relu, Softmax");
    static tflite::MicroMutableOpResolver<3> classifier_resolver;
    classifier_resolver.AddFullyConnected();
    classifier_resolver.AddRelu();
    classifier_resolver.AddSoftmax();
    
    Serial.println("  Loading classifier...");
    
    static tflite::MicroInterpreter static_classifier(
        tflite::GetModel(classifier_model),
        classifier_resolver,
        classifier_arena,
        kClassifierArenaSize
    );
    classifier_interpreter = &static_classifier;
    
    if (classifier_interpreter->AllocateTensors() != kTfLiteOk) {
        Serial.println("ERROR: Classifier AllocateTensors() failed!");
        Serial.print("  Current arena size: ");
        Serial.print(kClassifierArenaSize);
        Serial.println(" bytes - try increasing it");
        return false;
    }
    classifier_input = classifier_interpreter->input(0);
    classifier_output = classifier_interpreter->output(0);
    Serial.println("  Classifier loaded successfully");
    
    return true;
}

#endif
