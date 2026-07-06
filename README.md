# Potato Leaf Disease Classifier

A web-based deep learning project that identifies potato leaf diseases from uploaded images. The application uses a trained TensorFlow/Keras convolutional neural network to classify leaf images into three categories:

- Early Blight
- Late Blight
- Healthy

The project includes both a model training notebook and a Flask web application for real-time predictions from user-uploaded images.

## Features

- Upload a potato leaf image through a clean web interface
- Preview the uploaded image on the results page
- Predict whether the leaf is healthy or affected by disease
- Display prediction confidence and a human-readable result message
- Uses a pre-trained model saved in the model folder

## Demo Screenshots

![Homepage Screenshot](images/Screenshot%202026-07-06%20103341.png)

![Prediction Result Screenshot](images/Screenshot%202026-07-06%201033532.png)

## Project Overview

This project was built to demonstrate how computer vision and deep learning can be used for plant disease detection. Potato disease identification is important in agriculture because early detection helps reduce crop loss and improves farm management decisions.

The workflow is simple:

1. A user uploads an image of a potato leaf.
2. The Flask app preprocesses the image.
3. The trained model predicts the class.
4. The result is shown on the page with the uploaded image and confidence score.

## Model Information

- Framework: TensorFlow / Keras
- Model file: model/potatoes.h5
- Input size: 256 x 256 pixels
- Output classes:
  - Potato___Early_blight
  - Potato___Late_blight
  - Potato___healthy

## Tech Stack

- Python
- Flask
- TensorFlow
- Keras
- NumPy
- Pillow
- HTML/CSS
- Jupyter Notebook

## Project Structure

```text
potato-images-classifier/
├── dataset/                     # Original dataset folders
├── processed_dataset/           # Processed train/val/test folders
├── images/                      # Project screenshots
├── model/                       # Trained model file
├── notebook/                    # Training notebook
├── static/                      # CSS styles
├── templates/                   # HTML templates
├── uploads/                     # Uploaded images from the web app
├── main.py                      # Flask application
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation
```

## Installation

1. Clone the repository:

```bash
git clone <repository-url>
cd potato-images-classifier
```

2. Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the App

Start the Flask application:

```bash
python main.py
```

Then open your browser and visit:

```text
http://127.0.0.1:5000/
```

## Usage

- Open the homepage.
- Upload a potato leaf image.
- Click Predict.
- View the uploaded image and the predicted disease status.

## Dataset

The project uses potato leaf images organized into folders for:

- Early Blight
- Late Blight
- Healthy leaves

The data is stored under the dataset and processed_dataset folders.

## Notes

- The model expects input images resized to 256 x 256.
- Predictions are based on the trained model saved in the model folder.
- The application saves uploaded images temporarily in the uploads folder for display.

## Future Improvements

Possible enhancements for this project include:

- Add image preview before upload
- Improve the UI with a modern design
- Add disease severity estimation
- Add multi-language support
- Deploy the app online

## License

This project is intended for educational and demonstration purposes.

