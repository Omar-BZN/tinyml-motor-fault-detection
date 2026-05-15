#ifndef MULTI_CLASS_CLASSIFIER_H
#define MULTI_CLASS_CLASSIFIER_H

#include "model_setup.h"

// ── Class labels ─────────────────────────────────────────────────────────────
// CHANGED: removed HeavyLoad; now 4 trained classes + 1 pre-inference sentinel.
// Index -1 (MOTOR_OFF) is handled before the model runs, not by the model.
const char* CLASS_NAMES[] = {"Imbalance", "Looseness", "Misalignment"};
const int   N_CLASSES     = 3;

namespace {
unsigned long classifierTotalTime = 0;
int           classifierCount     = 0;
}  // namespace

// ================================================
// INITIALIZATION
// ================================================
inline bool initializeClassifier() {
    if (classifier_input == nullptr || classifier_output == nullptr) {
        Serial.println("ERROR: Classifier not initialized!");
        return false;
    }
    return true;
}

// ================================================
// INVOKE() - Run classification inference
// ================================================
// Returns predicted class index (0–3), or -1 on error.
inline int runClassification(float* features, float* probabilities) {
    for (int i = 0; i < TOTAL_FEATURES; i++) {
        classifier_input->data.f[i] = features[i];
    }

    unsigned long start   = micros();
    TfLiteStatus  status  = classifier_interpreter->Invoke();
    unsigned long elapsed = micros() - start;

    classifierTotalTime += elapsed;
    classifierCount++;

    if (status != kTfLiteOk) {
        Serial.println("ERROR: Classification Invoke() failed!");
        return -1;
    }

    int   maxClass = 0;
    float maxProb  = 0.0f;
    for (int i = 0; i < N_CLASSES; i++) {
        probabilities[i] = classifier_output->data.f[i];
        if (probabilities[i] > maxProb) {
            maxProb  = probabilities[i];
            maxClass = i;
        }
    }

    return maxClass;
}

// ================================================
// ACTION - Display classification result
// ================================================
// faultClass == -2 signals MOTOR_OFF (pre-inference gate).
// faultClass == -1 signals inference error.
inline void performClassificationAction(int faultClass, float* probabilities) {
    Serial.print("Output | Action: ");

    if (faultClass == -2) {
        // Motor-off sentinel — model was never invoked
        Serial.println("MOTOR OFF (below RMS gate)");
        digitalWrite(LED_BUILTIN, LOW);
        return;
    }

    if (faultClass < 0 || faultClass >= N_CLASSES) {
        Serial.println("ERROR / UNKNOWN");
        return;
    }

    Serial.print(CLASS_NAMES[faultClass]);
    Serial.print(" (");
    Serial.print(probabilities[faultClass] * 100, 1);
    Serial.println("%)");

    // LED: off = Normal, on = any fault
    digitalWrite(LED_BUILTIN, faultClass == 0 ? LOW : HIGH);
}

inline float getClassifierLatency() {
    return classifierCount > 0
               ? classifierTotalTime / (float)classifierCount
               : 0.0f;
}

#endif  // MULTI_CLASS_CLASSIFIER_H
