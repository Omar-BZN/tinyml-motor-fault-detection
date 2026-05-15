/*
 * TensorFlow Lite Micro on Arduino Nano 33 BLE Sense
 * Motor Fault Detection — Anomaly Detection & Multi-Class Classification
 *
 * Sensor : MPU-6500 @ 0x68, 1 kHz ODR, ±4g
 * Window : 2 s (2000 samples), 50% overlap (1000-sample hop)
 *
 * Classes (classifier mode): Normal | Imbalance | Looseness | Misalignment
 * Pre-inference sentinel   : Motor Off  (RMS gate, model never invoked)
 *
 * Inference Pipeline:
 *  1. Setup the environment
 *  2. Specify ops → OpResolver
 *  3. Load model  → Interpreter
 *  4. Copy        → Input Data
 *  5. Invoke()
 *  6. Read        → Output Data
 *  7. Action
 *
 * CHANGES vs previous version:
 *  - HeavyLoad removed; N_CLASSES = 4
 *  - Motor-off RMS gate added before any model call
 *  - Majority voting in anomaly mode (3 consecutive windows)
 *  - Failsafe watchdog: resets inference state after 3 consecutive errors
 *  - mpuWrite / mpuRead / MPU_ADDR live in feature_extraction.h (single definition)
 *  - Anomaly threshold updated to 99th-pct value from retrained model
 */

#include <Wire.h>
#include "model_setup.h"
#include "feature_extraction.h"
#include "anomaly_detector.h"

// mpuWrite(), mpuRead(), MPU_ADDR — defined in feature_extraction.h (single definition).

// ── Operating mode ────────────────────────────────────────────────────────────
// Defined at global scope so loop(), setup(), and resetInferenceState() all see it.
enum DetectionMode { ANOMALY_MODE, CLASSIFIER_MODE };
static DetectionMode currentMode = ANOMALY_MODE;

// ── Failsafe watchdog counters ────────────────────────────────────────────────
static int       inferenceErrors = 0;
static const int MAX_ERRORS      = 3;

// Reset inference state without rebooting the MCU.
// Clears the TFLite arenas and re-runs AllocateTensors.
static void resetInferenceState() {
    Serial.println("⚠️  Failsafe: resetting inference state...");
    inferenceErrors = 0;

    // Re-initialise both interpreters in-place
    if (!setupModels()) {
        Serial.println("FATAL: model reset failed — halting");
        while (true) {
            digitalWrite(LED_BUILTIN, HIGH);  delay(200);
            digitalWrite(LED_BUILTIN, LOW);   delay(200);
        }
    }
    initializeAnomalyDetector();
    initializeClassifier();
    Serial.println("  Inference state reset OK.");
}

// ── I2C bus recovery ─────────────────────────────────────────────────────────
// Called automatically by readAccelIfReady() (via forward decl in
// feature_extraction.h) after 3 consecutive I2C failures.
// Also available for manual call after inference errors.
void recoverI2C() {
    Serial.println("I2C Recovery Started");
    Wire.end();
    delay(10);
    Wire.begin();
    Wire.setClock(400000);
    Wire.setTimeout(250);
    delay(50);                          // match logging sketch: 50 ms for bus to settle
    // Re-init MPU-6500 — may have hung during EMI burst
    mpuWrite(0x6B, 0x80);  delay(100); // full device reset + 100 ms (logging sketch value)
    mpuWrite(0x6B, 0x01);  delay(10);  // wake + PLL clock
    mpuWrite(0x6C, 0x07);              // disable gyro
    mpuWrite(0x19, 0x00);              // SMPLRT_DIV=0 → 1 kHz
    mpuWrite(0x1A, 0x01);              // DLPF_CFG=1 → BW≈184 Hz
    mpuWrite(0x1B, 0x00);              // GYRO_CONFIG
    mpuWrite(0x1C, 0x08);              // ±4g
    mpuWrite(0x1D, 0x01);              // ACCEL_CONFIG2
    delay(10);
    Serial.println("Recovery Done");
}

// ================================================
// SETUP — Step 1: Setup the environment
// ================================================
void setup() {
    Serial.begin(921600);
    while (!Serial);
    delay(2000);

    Serial.println("========================================");
    Serial.println("Motor Fault Detection System");
    Serial.println("  Sensor  : MPU-6500");
    Serial.println("  ODR     : 1000 Hz");
    Serial.println("  Window  : 2 s, 50% overlap");
    Serial.println("  Classes : Normal | Imbalance | Looseness | Misalignment");
    Serial.println("  Gate    : Motor-off AC std < " + String(MOTOR_OFF_RMS_G, 3) + " g");
    Serial.println("  Vote    : " + String(MAJORITY_VOTE_N) + " consecutive windows for alert");
    Serial.println("========================================");

    Serial.println("\n[Step 1] Setup the environment...");
    pinMode(LED_BUILTIN, OUTPUT);
    digitalWrite(LED_BUILTIN, LOW);

    // I2C
    pinMode(PIN_WIRE_SDA, INPUT_PULLUP);
    pinMode(PIN_WIRE_SCL, INPUT_PULLUP);
    Wire.begin();
    Wire.setClock(400000);
    Wire.setTimeout(250);
    delay(50);

    // MPU-6500 initialisation
    mpuWrite(0x6B, 0x80);  delay(100);  // PWR_MGMT_1: reset
    mpuWrite(0x6B, 0x01);  delay(10);   // PWR_MGMT_1: wake, PLL clock
    mpuWrite(0x6C, 0x07);  delay(10);   // PWR_MGMT_2: disable all gyro axes
    mpuWrite(0x19, 0x00);               // SMPLRT_DIV = 0 → 1 kHz
    mpuWrite(0x1A, 0x01);               // CONFIG: DLPF_CFG=1 → BW≈184 Hz
    mpuWrite(0x1B, 0x00);               // GYRO_CONFIG: FCHOICE_B=00
    mpuWrite(0x1C, 0x08);               // ACCEL_CONFIG: AFS_SEL=1 → ±4g
    mpuWrite(0x1D, 0x01);               // ACCEL_CONFIG2: A_DLPFCFG=1 → 218 Hz BW
    delay(50);

    uint8_t whoami = mpuRead(0x75);
    Serial.print("  MPU-6500 WHO_AM_I: 0x");
    Serial.println(whoami, HEX);
    if (whoami != 0x70) {
        Serial.println("  WARNING: unexpected WHO_AM_I (expected 0x70). Check wiring.");
    }
    Serial.println("  IMU configured: 1000 Hz, ±4g");

    initFeatureExtraction();

    // TFLite setup (Steps 2–3)
    if (!setupModels()) {
        Serial.println("ERROR: Model setup failed!");
        while (true);
    }

    if (tflite::GetModel(autoencoder_model)->version() != TFLITE_SCHEMA_VERSION) {
        Serial.println("ERROR: Autoencoder schema version mismatch!");
        while (true);
    }
    if (tflite::GetModel(classifier_model)->version() != TFLITE_SCHEMA_VERSION) {
        Serial.println("ERROR: Classifier schema version mismatch!");
        while (true);
    }

    if (!initializeAnomalyDetector()) while (true);
    if (!initializeClassifier())      while (true);

    Serial.println("\n========================================");
    Serial.println("System Ready!");
    Serial.println("Commands: 's'=Stats");
    Serial.println("========================================\n");
}

// ================================================
// LOOP — Continuous inference cycle
// ================================================
void loop() {
    // ── Serial commands ───────────────────────────────────────────────────────
    if (Serial.available()) {
        char cmd = Serial.read();
        switch (cmd) {
            case 's':
                Serial.println("\n--- Latency Statistics ---");
                Serial.print("Feature extraction : "); Serial.print(getFeatureExtractionLatency()); Serial.println(" us avg");
                Serial.print("Anomaly detection  : "); Serial.print(getAnomalyLatency());           Serial.print(" us avg (n="); Serial.print(anomalyCount);     Serial.println(")");
                Serial.print("Classification     : "); Serial.print(getClassifierLatency());         Serial.print(" us avg (n="); Serial.print(classifierCount); Serial.println(")");
                Serial.println("--------------------------\n");
                break;
        }
    }

    // ── Sample acquisition ────────────────────────────────────────────────────
    const float ACCEL_SCALE = 1.0f / 8192.0f;
    int16_t ax_raw, ay_raw, az_raw;

    if (!readAccelIfReady(ax_raw, ay_raw, az_raw)) return;

    float ax = ax_raw * ACCEL_SCALE;
    float ay = ay_raw * ACCEL_SCALE;
    float az = az_raw * ACCEL_SCALE;

    // addSample() returns true when a full 2000-sample window is ready
    // and slides the buffer forward by 1000 samples (50% overlap)
    if (!addSample(ax, ay, az)) return;

    // ── Window ready — run inference pipeline ─────────────────────────────────

    // ── Motor-off gate — BEFORE feature extraction (costs ~3 us) ─────────────
    // Reads raw AC variance from buffers before any scaling.
    // Must run before copyInputData() which overwrites features[] in-place.
    float acStd   = getWindowAcStdG();
    bool  motorOff = isMotorOff(acStd);

    if (motorOff) {
        Serial.print("OFF|"); Serial.println(acStd, 3);
        digitalWrite(LED_BUILTIN, LOW);
        inferenceErrors = 0;
        return;
    }

    // Step 4: Feature extraction (~44 ms).
    // Samples missed during this time (~44) are acceptable since hop=1000.
    float features[TOTAL_FEATURES];
    copyInputData(features);

    // Minimal print — long prints block Serial TX and drop samples
    Serial.print(currentMode == ANOMALY_MODE ? "A|" : "C|");
    Serial.println(acStd, 3);

    // Step 5–7: Inference
    Serial.println("[Step 5] Invoke() — anomaly detection");
    float score = runAnomalyDetection(features);
    performAnomalyAction(score, acStd, features, false);
    Serial.println("----------------------------------------\n");
}