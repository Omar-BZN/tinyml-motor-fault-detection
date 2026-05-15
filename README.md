### TinyML Vibration/Acoustic Motor Fault Detection
### Omar Naqaweh b00093401

This project aims to detect faults in dc motors using TFlite Micro deployed on an Arduino Nano Sense kit. Anomaly detection is used to differentiate normal operating conditions of the motor from various faults (e.g. loose mount, imbalanced weight, misalignment). Multiclass classification is also a long term task.

### Structure of repo
1. arduino: contains arduino sketch AND tflite model files inside the sketch
2. data: contains the bin files for vibration data manually collected
3. notebooks: contains the training, evaluating, and conversion code
4. report: contains the final report
5. results: contains figures used in the report

### Collected data (.bin) files are in repo
download the data file and move them to your google drive, IMPORTANT: do not put the data folder as is in your google drive, instead, copy the bin files inside and and paste them in your google drive

### Run notebooks

required libraries are in requirements.txt, run:

pip install -r requirements.txt

Just run the cells one by one to go from training autoencoder and classifier to exporting everything (including scaler parameters) as .h

download the generated .h files:
autoencoder_model.h
classifier_model.h
scaler_params.h

and put them in the Arduino Sketch file (already done in the repo)

### Required Arduino libraries

Arduino_CMSIS-DSP, version=5.7.0
Chirale_TensorFlowLite, version=2.0.0


### Flash the firmware
Connect the Arduino Nano BLE sense Lite, double press on the onboard push button to make it enter bootloader mode (indicated by blinking orange led, this is not required but is useful to do when flashing lags indefinitely). Upload the sketch.

You can enter 'a' or 'c' to serial monitor to make the Nano switch between autoencoder and classifier models during runtime.

The VibrationInference.ino is for frequency+time domain inference, takes about 35 seconds per inference
The VibrationInference__timedomain_attempt2.ino is for time domain inference, takes about 11 ms per inference


### Current Status
Milestone 4 submitted. Removed training on the public dataset because the manually collected data has become significantly larger. Use a two-stage inference pipeline by running the anomaly detector first, and ONLY running the classifier if there is an anomaly.

### Sample output

A|1.543
[Step 5] Invoke() — anomaly detection
[Step 6] Output | 
Anomaly Score: 1223.63 | Threshold: 1200.00
AC STD: 1.54 | Threshold: 0.70
 | Vote: 1/3 → anomalous (waiting for majority)
----------------------------------------

A|1.241
[Step 5] Invoke() — anomaly detection
[Step 6] Output | 
Anomaly Score: 729.47 | Threshold: 1200.00
AC STD: 1.24 | Threshold: 0.70
 | Vote: 2/3 → anomalous (waiting for majority)
----------------------------------------

A|1.436
[Step 5] Invoke() — anomaly detection
[Step 6] Output | 
Anomaly Score: 825.09 | Threshold: 1200.00
AC STD: 1.44 | Threshold: 0.70
 | Vote: 3/3 → ANOMALY ALERT!
ANOMALY DETECTED, RUNNNG CLASSIFIER TO DETERMINE FAULT
Invoke() — classification
Output | Action: Misalignment (100.0%)
  Probs: Imbalance=0.0%  Looseness=0.0%  Misalignment=100.0%  
----------------------------------------

### Key results summary
Final accuracy: 41.9%
model size: 18.5 KB
end-to-end latency: ~50 ms

### Known issues
I2C connection faces issues due to electromagnetic interference from motor I believe. There is a recovery mechanism in the arduino sketch, but a deadlock can happen --> Reset the board manually if so.







