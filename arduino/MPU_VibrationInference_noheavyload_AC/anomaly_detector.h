#ifndef ANOMALY_DETECTOR_H
#define ANOMALY_DETECTOR_H

#include "model_setup.h"
#include "multi_class_classifier.h"

// ── Thresholds ────────────────────────────────────────────────────────────────
// CHANGED: updated from old 95th-pct value (0.917831) to new 99th-pct value
// from retrained model (no heavyload, reversed normal split).
// Replace ANOMALY_THRESHOLD with the value printed at the end of your training
// run ("Threshold (99th pct): X.XXXXXX").
const float ANOMALY_THRESHOLD = 1200.0f;   // ← paste your new 99th-pct value here
const float ACSTD_THRESHOLD = 0.7f;

// Motor-off RMS gate (g).  Computed BEFORE any model inference.
// If sqrt(mean(ax²+ay²+az²)) over the window < this → motor is off.
// Value matches motor_off_threshold.txt exported by the training script.
const float MOTOR_OFF_RMS_G   = 0.03f;

// Majority-voting: require this many consecutive anomalous windows before
// raising an alert.  Eliminates single-window noise spikes.
const int   MAJORITY_VOTE_N   = 3;

namespace {
unsigned long anomalyTotalTime    = 0;
int           anomalyCount        = 0;
int           consecutiveAnomalies = 0;   // majority-vote counter
}  // namespace

// ================================================
// INITIALIZATION
// ================================================
inline bool initializeAnomalyDetector() {
    if (autoencoder_input == nullptr || autoencoder_output == nullptr) {
        Serial.println("ERROR: Anomaly detector not initialized!");
        return false;
    }
    return true;
}

// ================================================
// MOTOR-OFF GATE
// ================================================
// Call this BEFORE runAnomalyDetection().
// features[] is the raw (pre-scaled) feature array.
// Returns true if the motor appears to be off.
//
// We use RMS of the first 3 features (rms_x, rms_y, rms_z — indices 0, 15, 30
// in the 45-feature layout: 15 features × 3 axes) as a fast energy proxy.
// The features are already StandardScaler-normalized at this point, so we
// check the raw window RMS separately in the .ino before calling features.
// This flag is therefore passed in from the .ino (see isMotorOff()).
inline bool isMotorOff(float windowRmsG) {
    return windowRmsG < MOTOR_OFF_RMS_G;
}

// ================================================
// INVOKE() - Run anomaly detection inference
// ================================================
// Returns reconstruction MSE, or -1.0 on error.
inline float runAnomalyDetection(float* features) {
    for (int i = 0; i < TOTAL_FEATURES; i++) {
        autoencoder_input->data.f[i] = features[i];
    }

    unsigned long start   = micros();
    TfLiteStatus  status  = autoencoder_interpreter->Invoke();
    unsigned long elapsed = micros() - start;

    anomalyTotalTime += elapsed;
    anomalyCount++;

    if (status != kTfLiteOk) {
        Serial.println("ERROR: Anomaly detection Invoke() failed!");
        consecutiveAnomalies = 0;   // reset vote on error
        return -1.0f;
    }

    float mse = 0.0f;
    for (int i = 0; i < TOTAL_FEATURES; i++) {
        float diff = features[i] - autoencoder_output->data.f[i];
        mse += diff * diff;
    }
    mse /= TOTAL_FEATURES;

    return mse;
}

// ================================================
// ACTION - Determine if anomaly (with majority voting)
// ================================================
// Returns true if a sustained anomaly alert should be raised.
inline bool performAnomalyAction(float score, float acStd, float* features, bool motorOff) {
    Serial.println("[Step 6] Output | ");

    if (motorOff) {
        Serial.println("MOTOR OFF (below RMS gate)");
        digitalWrite(LED_BUILTIN, LOW);
        consecutiveAnomalies = 0;
        return false;
    }

    if (score < 0.0f) {
        // Inference error — already printed inside runAnomalyDetection()
        consecutiveAnomalies = 0;
        return false;
    }

    Serial.print("Anomaly Score: ");
    Serial.print(score);
    Serial.print(" | Threshold: ");
    Serial.println(ANOMALY_THRESHOLD);

    Serial.print("AC STD: ");
    Serial.print(acStd);
    Serial.print(" | Threshold: ");
    Serial.println(ACSTD_THRESHOLD);
    Serial.print(" | Vote: ");

    bool isAnomaly = (score > ANOMALY_THRESHOLD) || (acStd > ACSTD_THRESHOLD);

    if (isAnomaly) {
        consecutiveAnomalies++;
    } else {
        consecutiveAnomalies = 0;   // reset on any normal window
    }

    Serial.print(consecutiveAnomalies);
    Serial.print("/");
    Serial.print(MAJORITY_VOTE_N);

    bool alert = (consecutiveAnomalies >= MAJORITY_VOTE_N);

    if (alert) {
        Serial.println(" → ANOMALY ALERT!");
        digitalWrite(LED_BUILTIN, HIGH);
        Serial.println("ANOMALY DETECTED, RUNNNG CLASSIFIER TO DETERMINE FAULT");
        Serial.println("Invoke() — classification");
        float probabilities[N_CLASSES];
        int   faultClass = runClassification(features, probabilities);

        
        performClassificationAction(faultClass, probabilities);

        // Print full probability vector for debugging
        Serial.print("  Probs: ");
        for (int i = 0; i < N_CLASSES; i++) {
            Serial.print(CLASS_NAMES[i]);
            Serial.print("=");
            Serial.print(probabilities[i] * 100.0f, 1);
            Serial.print("%  ");
        }
        Serial.println();
            
    } else if (isAnomaly) {
        Serial.println(" → anomalous (waiting for majority)");
        // Don't change LED yet
    } else {
        Serial.println(" → Normal");
        digitalWrite(LED_BUILTIN, LOW);
    }

    return alert;
}

inline float getAnomalyLatency() {
    return anomalyCount > 0
               ? anomalyTotalTime / (float)anomalyCount
               : 0.0f;
}

#endif  // ANOMALY_DETECTOR_H
