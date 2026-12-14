# TinyML Vibration-Based Motor Fault Detection

On-device fault detection for a brushed DC motor, running entirely on an Arduino Nano 33 BLE Sense Rev2 (Arm Cortex-M4F) with TensorFlow Lite for Microcontrollers. The board samples vibration at 1 kHz, extracts 45 time- and frequency-domain features per 2-second window, and runs a two-stage pipeline: an autoencoder decides whether the motor is faulty, and only then a classifier names the fault (imbalance, looseness or misalignment). No network connection is needed.

![Test rig](results/rig.jpg)
*775 DC motor belt-coupled to a generator; MPU-6500 epoxied to the motor housing; Nano 33 BLE Sense Rev2 on a Grove shield; PWM speed controller; power resistors as generator load.*

## Results at a glance

| Metric | Value |
|---|---|
| Offline fault detection (held-out test set, 608 windows) | 100%, AUC 0.99+ |
| Offline 3-class classification | 100% |
| On-device false-positive rate on Normal | 7.4% |
| On-device alert precision | 89% |
| On-device imbalance detection at 5 V | 96.1% (74 of 77 windows) |
| On-device looseness precision when the gate fires | 84–100% |
| On-device 4-class accuracy (all voltages) | 41.9% |
| Model size (autoencoder + classifier, float32) | 18.5 KB |
| End-to-end latency (sense → features → inference → output) | ~49 ms |
| Flash / RAM | 289 KB (29%) / 121 KB (46%) |

**Why on-device numbers are lower than offline.** The detector is deliberately tuned to avoid false alarms, so it misses faint faults. Imbalance only becomes physically visible at 5 V (~5,000 RPM). Below that, its vibration is indistinguishable from Normal. Misalignment (5 mm offset) overlaps Normal at every speed. Looseness is detected reliably across voltages. The full analysis, including robustness tests (cold start, 6 Ω heavy load, unseen 3.5 V supply), is in `report/`.

## Hardware

- Arduino Nano 33 BLE Sense Rev2 (nRF52840, Arm Cortex-M4F)
- MPU-6500 6-axis IMU over I2C, accelerometer at 1 kHz, ±4 g, epoxied to the motor housing
- 775 brushed DC motor driving a generator load, run at 4–5 V

## Pipeline

```
MPU-6500 (I2C, 1 kHz)
  → 2 s sliding window, 50% overlap
  → 15 features per axis × 3 axes = 45
      time domain: RMS, peak-to-peak, crest factor, kurtosis, skewness, ZCR, waveform length
      frequency domain (CMSIS-DSP 1024-point real FFT): 4 band energies, dominant frequency,
      spectral centroid, spread, entropy
  → StandardScaler
  → gate: AC std > 0.7 g  OR  autoencoder reconstruction MSE > threshold
  → if gate opens: classifier (imbalance / looseness / misalignment), else Normal
  → serial output
```

- **Autoencoder:** 45 → 24 → 12 → 24 → 45, trained on Normal only (13.7 KB)
- **Classifier:** frozen 12-d encoder output → 24 → 12 → softmax(3) (4.8 KB)

## Engineering highlights

- **Custom MPU-6500 driver.** The onboard IMU library could not sample at 1 kHz, so I wrote an MPU-6500 driver from raw register writes against the datasheet, polling `INT_STATUS` for new samples.
- **FFT from 34 s to under 1 ms.** An earlier hand-written FFT took 34.2 s per window. Switching to the Arm CMSIS-DSP real FFT, which uses the Cortex-M4F hardware FPU, cut it to under 1 ms and restored all frequency features.
- **Dual-threshold gate.** Reconstruction error alone was blind to imbalance, so I added an AC-standard-deviation gate that also doubles as a motor-off detector.
- **I2C recovery under motor EMI.** Two-tier recovery: a 250 ms per-transaction timeout, plus a full bus and sensor reset after 10 consecutive failures. Serial output was raised to 921,600 baud because prints at 115,200 were blocking I2C reads.

## Known issues

Brushed-motor EMI couples into the unshielded I2C lines. The recovery mechanism reduces drop-outs, but the bus can still deadlock and needs a manual board reset. For production, the next steps would be a shielded sensor cable and a hardware watchdog.

## Repository structure

- `arduino/`: Arduino sketch, including the exported TFLite models
- `data/`: manually collected vibration recordings (.bin), 130 minutes in total
- `notebooks/`: training, evaluation and TFLite conversion
- `report/`: final report
- `results/`: figures

## Reproduce

1. Install the Python requirements: `pip install -r requirements.txt`
2. Copy the `.bin` files to your Google Drive and run the notebook cells in order. This trains the autoencoder and classifier and exports `autoencoder_model.h`, `classifier_model.h` and `scaler_params.h` (already included in the sketch).
3. Install the Arduino libraries: `Arduino_CMSIS-DSP` 5.7.0 and `Chirale_TensorFlowLite` 2.0.0.
4. Upload the sketch. If uploading hangs, double-press the reset button to enter bootloader mode (the orange LED pulses).
5. Open the serial monitor at 921,600 baud. Send `a` or `c` to switch between the autoencoder and classifier at runtime.

### Sample output

```
Anomaly Score: 825.09 | Threshold: 1200.00
AC STD: 1.44 | Threshold: 0.70
 | Vote: 3/3 → ANOMALY ALERT!
ANOMALY DETECTED, RUNNING CLASSIFIER TO DETERMINE FAULT
Output | Action: Misalignment (100.0%)
  Probs: Imbalance=0.0%  Looseness=0.0%  Misalignment=100.0%
```
