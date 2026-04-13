# HandSpeak - Real-time Sign Language to Text Converter

HandSpeak is a Python project that uses your laptop webcam to convert Sign Language into text in real-time. It uses MediaPipe to detect hand landmarks and a Machine Learning model (Random Forest) to predict the American Sign Language (ASL) letter. 

## Setup Instructions

1. **Install requirements:**
   Make sure you have Python installed, then run the following command to install required libraries:
   ```bash
   pip install -r requirements.txt
   ```

## Demo
*(Placeholder for Demo GIF)*

## How to use

### 1. Collect Data (`src/collect_data.py`)
This script uses your webcam to collect data for training the model.
- Run the script:
  ```bash
  python src/collect_data.py
  ```
- Hold your hand up to the camera in the shape of a sign.
- Press the corresponding letter key (A-Z) to record 100 frames of that gesture.
- The data is saved into `data/landmarks.csv`.
- Press `Q` to exit when you're done collecting data.

### 2. Train Model (`src/train_model.py`)
This script trains a Random Forest classifier using the data you've collected.
- Run the script:
  ```bash
  python src/train_model.py
  ```
- The trained model will be saved to `model/sign_model.pkl` and its accuracy will be printed to the console.

### 3. Run Detection (`src/detect.py`)
This script runs the live HandSpeak application!
- Run the script:
  ```bash
  python src/detect.py
  ```
- Make gestures to the webcam. The app predicts the letter you are signing.
- Hold a gesture for 30 frames to append it to the word string shown on screen.
- Press `Q` to exit.
