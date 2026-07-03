# Real-Time Face Recognition

A real-time facial recognition system built with Python and OpenCV, using Haar Cascade
face detection and an LBPH (Local Binary Patterns Histograms) recognizer. Detects faces
via webcam, trains on custom-collected face data, and recognizes enrolled people in
real time with confidence-based thresholding to reject unknown faces.

## How it works

The pipeline has three stages:

1. **Data collection** (`collect_faces.py`) — captures ~50 cropped, grayscale face
   images per person via webcam, saved to `dataset/<id>_<name>/`.
2. **Training** (`train_model.py`) — loads all collected images and trains an LBPH
   recognizer, which learns a numeric "fingerprint" for each enrolled person. Saves
   the trained model (`trainer/model.yml`) and an ID-to-name mapping
   (`trainer/id_to_name.json`).
3. **Recognition** (`recognize.py`) — runs live face detection on webcam frames, then
   passes each detected face to the trained model for prediction. If the match
   confidence (distance score) is below a threshold, it displays the person's name in
   a green box; otherwise it labels the face "Unknown" in a red box.

`detect_faces.py` is an earlier, standalone script showing plain face detection
(no recognition) using the same Haar Cascade approach.

## Tech stack

- Python 3.12
- OpenCV (`opencv-contrib-python`) — Haar Cascade for face detection, LBPH for recognition
- NumPy

## Setup

```bash
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # Mac/Linux

pip install -r requirements.txt
```

## Usage

Run in order:

```bash
python collect_faces.py   # enroll a person - repeat once per person
python train_model.py     # train the recognizer on everyone collected
python recognize.py       # live recognition via webcam, press 'q' to quit
```

## Key concepts demonstrated

- **Face detection vs. face recognition** — detection locates a face; recognition
  identifies whose face it is against previously learned data.
- **Haar Cascade classifiers** — a classic, fast object-detection algorithm that scans
  an image for light/dark contrast patterns characteristic of faces.
- **LBPH (Local Binary Patterns Histograms)** — encodes local brightness patterns
  around each pixel into a histogram, then compares histograms between a new face and
  known faces to find the closest match.
- **Confidence thresholding** — the recognizer always returns a "closest match," even
  for a stranger, so a distance threshold is used to reject low-confidence matches
  instead of blindly trusting every prediction.

## A note on responsible use

This project processes biometric data (face images). `dataset/` and `trainer/`
(containing face photos and the trained model) are excluded from version control via
`.gitignore` and never uploaded. Only enroll people who've given clear consent, and be
aware that using facial recognition beyond a personal learning project may be subject
to biometric privacy laws (e.g. Illinois' BIPA, the EU's GDPR) depending on where it's
deployed.