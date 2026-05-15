#ifndef FEATURE_EXTRACTION_H
#define FEATURE_EXTRACTION_H

#include <Arduino.h>
#include <Wire.h>

// CMSIS-DSP real FFT (available on the Mbed-based Nano 33 BLE Sense)
#define ARM_MATH_CM4
#include <arm_math.h>

#include "scaler_params.h"

// ================================================
// CONFIGURATION - MUST MATCH NOTEBOOK EXACTLY
// ================================================
// MPU-6500 runs at 1000 Hz ODR.
// Window: 2 s → 2000 samples, 50% overlap → hop of 1000 samples.
// FFT is computed on a 1024-point frame (zero-padded / truncated from centre
// of the 2000-sample window so N_FFT stays a power-of-two).
const float    FS             = 1000.0f;
const float    WINDOW_SECONDS = 2.0f;
const int      WINDOW_SAMPLES = 2000;   // FS * WINDOW_SECONDS
const int      HOP_SAMPLES    = 1000;   // 50% overlap
const int      N_FFT          = 1024;   // must be power-of-two for CMSIS-DSP
const int      FEATURES_PER_AXIS = 15;
const int      TOTAL_FEATURES    = 45;

// Frequency bands (Hz) — keep identical to training notebook
const float BANDS[4][2] = {
    {  0.0f,  62.5f},
    { 62.5f, 125.0f},
    {125.0f, 250.0f},
    {250.0f, 500.0f}
};

// ================================================
// MPU-6500  I2C HELPERS  (Wire, address 0x68)
// Single definition lives here. Do NOT redefine in the .ino.
// ================================================
static constexpr uint8_t MPU_ADDR = 0x68;

inline void mpuWrite(uint8_t reg, uint8_t val) {
    Wire.beginTransmission(MPU_ADDR);
    Wire.write(reg);
    Wire.write(val);
    Wire.endTransmission();
}

inline uint8_t mpuRead(uint8_t reg) {
    Wire.beginTransmission(MPU_ADDR);
    Wire.write(reg);
    Wire.endTransmission(false);
    Wire.requestFrom(MPU_ADDR, (uint8_t)1);
    return Wire.available() ? Wire.read() : 0xFF;
}

// I2C failure counter — incremented on bus errors, reset on success.
// Exposed so the caller (.ino) can monitor bus health.
static uint8_t i2cConsecutiveFailures = 0;

// Forward declaration — defined in the .ino so it has access to Wire setup.
// Called automatically by readAccelIfReady() after 10 consecutive I2C failures.
void recoverI2C();

// Returns true if a new accel sample was available and successfully read.
// MPU-6500: INT_STATUS register = 0x3A, bit 0 = DATA_RDY_INT.
// Accel data starts at ACCEL_XOUT_H = 0x3B (big-endian, X-Y-Z order).
//
// EMI ROBUSTNESS: combines the status-check and data-read into a single
// I2C transaction (one fewer bus START/STOP = fewer EMI exposure windows).
// Calls recoverI2C() automatically after 10 consecutive failures so the
// .ino loop() does not need to manage bus recovery manually.
inline bool readAccelIfReady(int16_t &ax, int16_t &ay, int16_t &az) {
    // Fast status check — single-byte read of INT_STATUS
    uint8_t status = mpuRead(0x3A);
    if (!(status & 0x01)) return false;      // data not ready yet

    // Read 6 accel bytes starting at ACCEL_XOUT_H
    Wire.beginTransmission(MPU_ADDR);
    Wire.write(0x3B);
    if (Wire.endTransmission(false) != 0) {
        i2cConsecutiveFailures++;
        if (i2cConsecutiveFailures >= 10) {
            recoverI2C();
            delay(1000);
            i2cConsecutiveFailures = 0;
        }
        return false;
    }

    Wire.requestFrom(MPU_ADDR, (uint8_t)6);
    if (Wire.available() < 6) {
        i2cConsecutiveFailures++;
        if (i2cConsecutiveFailures >= 10) {
            recoverI2C();
            delay(1000);
            i2cConsecutiveFailures = 0;
        }
        return false;
    }

    uint8_t xh = Wire.read(), xl = Wire.read();
    uint8_t yh = Wire.read(), yl = Wire.read();
    uint8_t zh = Wire.read(), zl = Wire.read();

    ax = (int16_t)((xh << 8) | xl);
    ay = (int16_t)((yh << 8) | yl);
    az = (int16_t)((zh << 8) | zl);

    i2cConsecutiveFailures = 0;   // successful read resets counter
    return true;
}

// ================================================
// MODULE-LEVEL STORAGE
// ================================================
namespace {

float ax_buffer[WINDOW_SAMPLES];
float ay_buffer[WINDOW_SAMPLES];
float az_buffer[WINDOW_SAMPLES];
int   bufferIndex = 0;

// CMSIS-DSP FFT instance — initialised once in initFeatureExtraction()
arm_rfft_fast_instance_f32 fft_inst;
bool fft_ready = false;

// Scratch buffers reused every feature-extraction call
float32_t fft_in[N_FFT];       // windowed / zero-padded signal
float32_t fft_out[N_FFT];      // complex output from arm_rfft_fast_f32
float32_t magnitude[N_FFT/2];  // magnitude spectrum

// Timing
unsigned long featureExtractionTotalTime = 0;
int           featureExtractionCount     = 0;

}  // namespace

// ================================================
// ONE-TIME FFT INITIALISATION
// Call from setup() before the first inference.
// ================================================
inline bool initFeatureExtraction() {
    arm_status s = arm_rfft_fast_init_f32(&fft_inst, N_FFT);
    fft_ready = (s == ARM_MATH_SUCCESS);
    if (!fft_ready) {
        Serial.print("[FFT] arm_rfft_fast_init_f32 failed, status=");
        Serial.println(s);
    }
    return fft_ready;
}

// ================================================
// CMSIS-DSP SPECTRUM COMPUTATION
// Fills magnitude[0..N_FFT/2-1] from signal[0..signalLen-1].
// Uses a rectangular window on the first N_FFT samples
// (or zero-pads if signalLen < N_FFT).
// ================================================
static void computeSpectrum(const float* signal, int signalLen) {
    // Copy signal into FFT input buffer (zero-pad or truncate to N_FFT)
    int copyLen = (signalLen < N_FFT) ? signalLen : N_FFT;
    for (int i = 0; i < copyLen; i++) fft_in[i] = signal[i];
    for (int i = copyLen; i < N_FFT; i++) fft_in[i] = 0.0f;

    // Forward real FFT — output is packed complex [re0, re_Nyquist, re1,im1, ...]
    arm_rfft_fast_f32(&fft_inst, fft_in, fft_out, 0);

    // Compute magnitudes for bins 0 … N_FFT/2-1
    // arm_cmplx_mag_f32 expects interleaved [re, im] pairs and needs N_FFT/2 pairs
    arm_cmplx_mag_f32(fft_out, magnitude, N_FFT / 2);

    // Normalise so amplitudes are independent of FFT size
    float32_t normFactor = 1.0f / N_FFT;
    arm_scale_f32(magnitude, normFactor, magnitude, N_FFT / 2);
}

// ================================================
// SPECTRAL FEATURES from magnitude[]
// ================================================
static void extractSpectralFeatures(float* bandEnergies,
                                    float* dominantFreq,
                                    float* centroid,
                                    float* spread,
                                    float* entropy) {
    // FIX: use N_FFT/2 (all bins up to Nyquist = 500 Hz) to match Python
    // which computes over spectrum[:n_fft//2] = 512 bins.
    // Previous value of 476 Hz cut off the top of the last band.
    const int maxBin = N_FFT / 2;

    // ── Band energies ─────────────────────────────────────────────────
    for (int b = 0; b < 4; b++) {
        int lo = (int)(BANDS[b][0] * N_FFT / FS);
        int hi = (int)(BANDS[b][1] * N_FFT / FS);
        if (hi > N_FFT / 2) hi = N_FFT / 2;
        float32_t energy = 0.0f;
        arm_power_f32(magnitude + lo, hi - lo, &energy);
        bandEnergies[b] = energy;
    }

    // ── Dominant frequency ────────────────────────────────────────────
    float32_t peak_val;
    uint32_t  peak_idx;
    arm_max_f32(magnitude + 1, maxBin - 1, &peak_val, &peak_idx);
    peak_idx += 1;  // offset for skipped DC bin
    *dominantFreq = (float)peak_idx * FS / N_FFT;

    // ── Spectral centroid & spread ────────────────────────────────────
    float centNum = 0.0f, centDen = 0.0f;
    for (int i = 0; i < maxBin; i++) {
        float freq = i * FS / N_FFT;
        centNum += freq * magnitude[i];
        centDen += magnitude[i];
    }
    *centroid = (centDen > 1e-10f) ? centNum / centDen : 0.0f;

    float spreadNum = 0.0f;
    for (int i = 0; i < maxBin; i++) {
        float diff = (i * FS / N_FFT) - *centroid;
        spreadNum += diff * diff * magnitude[i];
    }
    *spread = (centDen > 1e-10f) ? sqrtf(spreadNum / centDen) : 0.0f;

    // ── Spectral entropy ──────────────────────────────────────────────
    // FIX: use log2f to match Python's np.log2() in training
    float ent = 0.0f;
    for (int i = 0; i < maxBin; i++) {
        if (magnitude[i] > 1e-10f) {
            float prob = magnitude[i] / (centDen + 1e-10f);
            ent -= prob * log2f(prob + 1e-10f);
        }
    }
    *entropy = ent;
}

// ================================================
// EXTRACT 15 FEATURES FROM A SINGLE AXIS WINDOW
// ================================================
static void extractAxisFeatures(const float* window, int windowLen, float* features) {
    // ── Time-domain features (7) ──────────────────────────────────────
    float sum = 0.0f, sumSq = 0.0f;
    float minVal = window[0], maxVal = window[0];
    int   zeroCrossings = 0;
    float diffSum = 0.0f;

    for (int i = 0; i < windowLen; i++) {
        float v = window[i];
        sum   += v;
        sumSq += v * v;
        if (v < minVal) minVal = v;
        if (v > maxVal) maxVal = v;
        if (i > 0) {
            diffSum += fabsf(v - window[i-1]);
            if ((v >= 0.0f) != (window[i-1] >= 0.0f)) zeroCrossings++;
        }
    }

    float mean = sum / windowLen;
    float rms  = sqrtf(sumSq / windowLen);
    float p2p  = maxVal - minVal;
    float crestFactor = p2p / (rms + 1e-10f);

    float m3 = 0.0f, m4 = 0.0f, variance = 0.0f;
    for (int i = 0; i < windowLen; i++) {
        float d = window[i] - mean;
        float d2 = d * d;
        variance += d2;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    variance /= windowLen;
    float stdDev = sqrtf(variance);
    float skew = (stdDev > 1e-10f) ? (m3 / windowLen) / (stdDev * stdDev * stdDev) : 0.0f;
    float kurt = (stdDev > 1e-10f) ? (m4 / windowLen) / (variance * variance) - 3.0f : 0.0f;

    features[0] = rms;
    features[1] = p2p;
    features[2] = crestFactor;
    features[3] = kurt;
    features[4] = skew;
    features[5] = zeroCrossings / (2.0f * windowLen);
    features[6] = diffSum;

    // ── Frequency-domain features (8) via CMSIS-DSP FFT ──────────────
    // FIX: use offset=0 (first N_FFT samples) to match Python's
    // scipy.fft.fft(window, n=1024) which truncates to the first 1024
    // samples when len(window) > n.  Previous code used centre offset
    // (sample 488 onward) which computed FFT on a different part of the
    // window than training — causing a systematic frequency-feature mismatch.
    computeSpectrum(window, windowLen);

    float bandEnergies[4];
    float domFreq, cent, sprd, ent;
    extractSpectralFeatures(bandEnergies, &domFreq, &cent, &sprd, &ent);

    features[7]  = bandEnergies[0];
    features[8]  = bandEnergies[1];
    features[9]  = bandEnergies[2];
    features[10] = bandEnergies[3];
    features[11] = domFreq;
    features[12] = cent;
    features[13] = sprd;
    features[14] = ent;
}

// ================================================
// MOTOR-OFF VIBRATION GATE HELPER
// Returns mean per-axis AC standard deviation (g) over the window.
// Gravity is a DC offset -- subtracting the window mean removes it,
// leaving only the vibration (AC) component. Motor off = near zero,
// regardless of sensor orientation or gravitational loading.
// Total RMS including gravity is always ~1 g when stationary and
// cannot distinguish motor-off from running -- do NOT use it here.
// Call AFTER addSample() returns true but BEFORE copyInputData().
// ================================================
inline float getWindowAcStdG() {
    float stdSum = 0.0f;
    const float* bufs[3] = { ax_buffer, ay_buffer, az_buffer };

    for (int axis = 0; axis < 3; axis++) {
        float mean = 0.0f;
        for (int i = 0; i < WINDOW_SAMPLES; i++) mean += bufs[axis][i];
        mean /= WINDOW_SAMPLES;

        float var = 0.0f;
        for (int i = 0; i < WINDOW_SAMPLES; i++) {
            float d = bufs[axis][i] - mean;
            var += d * d;
        }
        stdSum += sqrtf(var / WINDOW_SAMPLES);
    }

    return stdSum / 3.0f;   // mean AC std dev across 3 axes
}

// ================================================
// COPY INPUT DATA INTO MODEL FEATURE VECTOR
// ================================================
inline void copyInputData(float* features) {
    unsigned long start = micros();

    float axisFeatures[FEATURES_PER_AXIS];

    extractAxisFeatures(ax_buffer, WINDOW_SAMPLES, axisFeatures);
    memcpy(features,                        axisFeatures, FEATURES_PER_AXIS * sizeof(float));

    extractAxisFeatures(ay_buffer, WINDOW_SAMPLES, axisFeatures);
    memcpy(features + FEATURES_PER_AXIS,    axisFeatures, FEATURES_PER_AXIS * sizeof(float));

    extractAxisFeatures(az_buffer, WINDOW_SAMPLES, axisFeatures);
    memcpy(features + 2*FEATURES_PER_AXIS,  axisFeatures, FEATURES_PER_AXIS * sizeof(float));

    // ── Debug print (first call only) ────────────────────────────────
    static bool debugPrinted = false;
    if (!debugPrinted) {
        Serial.println("\n--- Debug: First Feature Extraction ---");
        Serial.print("Before scaling (first 3): ");
        Serial.print(features[0], 6); Serial.print(", ");
        Serial.print(features[1], 6); Serial.print(", ");
        Serial.println(features[2], 6);

        // Apply scaling
        for (int i = 0; i < TOTAL_FEATURES; i++)
            features[i] = (features[i] - scaler_mean[i]) / scaler_scale[i];

        Serial.print("After scaling (first 3):  ");
        Serial.print(features[0], 6); Serial.print(", ");
        Serial.print(features[1], 6); Serial.print(", ");
        Serial.println(features[2], 6);
        Serial.print("Scaler mean[0]: "); Serial.print(scaler_mean[0], 6);
        Serial.print("  scale[0]: ");    Serial.println(scaler_scale[0], 6);
        Serial.println("-----------------------------------\n");
        debugPrinted = true;
    } else {
        for (int i = 0; i < TOTAL_FEATURES; i++)
            features[i] = (features[i] - scaler_mean[i]) / scaler_scale[i];
    }

    unsigned long elapsed = micros() - start;
    featureExtractionTotalTime += elapsed;
    featureExtractionCount++;
    // Timing is available via getFeatureExtractionLatency() — not printed
    // every window to avoid blocking Serial TX during sample acquisition.
}

inline float getFeatureExtractionLatency() {
    return (featureExtractionCount > 0)
           ? (float)featureExtractionTotalTime / featureExtractionCount
           : 0.0f;
}

// ================================================
// SLIDING WINDOW MANAGEMENT
// Returns true when a full 2000-sample window is ready.
// After that the buffer is slid forward by HOP_SAMPLES (1000),
// giving 50% overlap between successive windows.
// ================================================
inline bool addSample(float ax, float ay, float az) {
    ax_buffer[bufferIndex] = ax;
    ay_buffer[bufferIndex] = ay;
    az_buffer[bufferIndex] = az;
    bufferIndex++;

    if (bufferIndex >= WINDOW_SAMPLES) {
        // Slide buffer: keep the most recent (WINDOW_SAMPLES - HOP_SAMPLES) samples
        bufferIndex = WINDOW_SAMPLES - HOP_SAMPLES;
        memmove(ax_buffer, ax_buffer + HOP_SAMPLES, bufferIndex * sizeof(float));
        memmove(ay_buffer, ay_buffer + HOP_SAMPLES, bufferIndex * sizeof(float));
        memmove(az_buffer, az_buffer + HOP_SAMPLES, bufferIndex * sizeof(float));
        return true;
    }
    return false;
}

#endif  // FEATURE_EXTRACTION_H