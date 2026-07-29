# Deepfake Detection Tool using Machine Learning

## Project Overview

Deepfake technology uses Artificial Intelligence and Machine Learning techniques to create manipulated or synthetic media that can appear realistic. The increasing availability of deepfake content creates a need for automated tools that can help identify whether a face image is real or artificially manipulated.

This project develops a Machine Learning-based Deepfake Detection Tool that analyzes face images and classifies them as either **Real** or **Fake**.

The system uses image processing and Machine Learning techniques to load and preprocess face images, extract useful image features, train a classification model, evaluate model performance, and provide predictions for new input images.

The project also includes an interactive Streamlit dashboard that allows users to upload a face image and receive a prediction indicating whether the image is likely to be Real or Fake, along with the prediction confidence.

---

## Project Objectives

- Detect whether a face image is Real or Fake.
- Load and preprocess the deepfake face image dataset.
- Analyze Real and Fake image distributions.
- Perform image preprocessing and feature extraction.
- Train a Machine Learning classification model.
- Evaluate the performance of the trained model.
- Compare actual and predicted classes.
- Analyze model performance using evaluation metrics.
- Save the trained Deepfake Detection model.
- Develop an interactive Streamlit dashboard.
- Allow users to upload a face image for prediction.
- Display the predicted class as Real or Fake.
- Display the prediction confidence score.
- Provide a simple and user-friendly interface for deepfake detection.

---

## Project Workflow

The project follows the following Machine Learning workflow:

1. Dataset Collection
2. Dataset Organization
3. Image Loading
4. Image Preprocessing
5. Image Resizing
6. Image Labeling
7. Feature Extraction
8. Exploratory Data Analysis
9. Data Visualization
10. Train-Test Data Splitting
11. Machine Learning Model Training
12. Model Evaluation
13. Performance Analysis
14. Model Saving
15. New Image Prediction
16. Streamlit Dashboard Development
17. Real/Fake Image Classification

---

## Deepfake Detection Process

The Deepfake Detection Tool follows these steps:

1. The dataset containing Real and Fake face images is loaded.
2. Each image is resized to a fixed size for consistent processing.
3. Images are converted into numerical feature representations.
4. Each image is assigned a label:
   - `Real` → Genuine face image
   - `Fake` → Deepfake or manipulated face image
5. The processed dataset is divided into training and testing sets.
6. A Machine Learning classification model is trained using the training images.
7. The trained model is evaluated using the test dataset.
8. The trained model is saved for future predictions.
9. A user can upload a new face image through the Streamlit dashboard.
10. The model analyzes the uploaded image.
11. The system predicts whether the image is Real or Fake.
12. The prediction result and confidence score are displayed on the dashboard.

---

## Machine Learning Model

The project uses Machine Learning techniques for binary image classification.

The classification task consists of two classes:

- **Real**
- **Fake**

The model is trained to identify patterns and visual characteristics that help distinguish real face images from deepfake face images.

The trained model is evaluated using the following performance metrics:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

These evaluation metrics help measure how effectively the model identifies Real and Fake face images.

---

## Data Analysis and Visualization

The project includes data analysis and visualizations for:

- Real and Fake image distribution
- Dataset class distribution
- Sample Real images
- Sample Fake images
- Image preprocessing results
- Model performance
- Confusion Matrix
- Classification performance
- Prediction results

The generated visualizations are stored in the `images` folder.

These visualizations help understand the dataset and analyze the performance of the Deepfake Detection model.

---

## Dataset

This project uses a face image dataset containing two classes:

- `fake`
- `real`

The dataset is used to train and evaluate the Deepfake Detection Tool.

The images in the dataset are organized into separate folders based on their class labels.

### Dataset Classes

- `Real` → Represents genuine or authentic face images.
- `Fake` → Represents deepfake or manipulated face images.

### Dataset Source

**Deepfake Detection Challenge Dataset - Face Images – Kaggle**

https://www.kaggle.com/datasets/vijaydevane/deepfake-detection-challenge-dataset-face-images

The dataset page provides the face images organized into `fake` and `real` folders.

The dataset contains 1,530 files and is listed with an Apache 2.0 license on Kaggle. :contentReference[oaicite:1]{index=1}

### Dataset Folder Structure

The expected dataset structure is:

```text
data/
│
├── fake/
│   ├── fake_image_1.jpg
│   ├── fake_image_2.jpg
│   └── ...
│
└── real/
    ├── real_image_1.jpg
    ├── real_image_2.jpg
    └── ...
````

The dataset is not included directly in this GitHub repository because large datasets can increase repository size.

Users can download the dataset from the Kaggle link provided above and place the extracted `fake` and `real` folders inside the `data` directory.

---

## Interactive Dashboard

A Streamlit dashboard is developed to provide an interactive interface for the Deepfake Detection Tool.

The dashboard allows users to:

* View project information.
* View Deepfake Detection system information.
* View dataset statistics.
* View the number of Real images.
* View the number of Fake images.
* View Real and Fake image distribution.
* Explore sample images.
* Upload a face image.
* Analyze the uploaded image.
* Predict whether the uploaded image is Real or Fake.
* View the prediction result.
* View the prediction confidence score.
* Display detection results in an easy-to-understand format.

The dashboard can be launched using:

```bash
streamlit run dashboard.py
```

The dashboard will open in the web browser.

---

## Technologies Used

* Python
* Pandas
* NumPy
* OpenCV
* Pillow
* Matplotlib
* Seaborn
* Scikit-learn
* Scikit-image
* Joblib
* Streamlit
* Jupyter Notebook
* Visual Studio Code
* Git
* GitHub

---

## Project Structure

```text
Deepfake_Detection_Tool/
│
├── data/
│   ├── fake/
│   │   └── fake face images
│   │
│   └── real/
│       └── real face images
│
├── images/
│   ├── class_distribution.png
│   ├── sample_real_images.png
│   ├── sample_fake_images.png
│   ├── confusion_matrix.png
│   └── model_evaluation.png
│
├── models/
│   └── deepfake_detection_model.pkl
│
├── deepfake_detection.py
├── dashboard.py
├── README.md
└── requirements.txt
```

---

## Installation

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_LINK
```

### 2. Navigate to the Project Directory

```bash
cd Deepfake_Detection_Tool
```

### 3. Install the Required Libraries

```bash
pip install -r requirements.txt
```

### 4. Download the Dataset

Download the dataset from Kaggle:

[https://www.kaggle.com/datasets/vijaydevane/deepfake-detection-challenge-dataset-face-images](https://www.kaggle.com/datasets/vijaydevane/deepfake-detection-challenge-dataset-face-images)

Extract the downloaded dataset and place the `fake` and `real` folders inside the `data` directory.

The expected structure is:

```text
data/
├── fake/
└── real/
```

---

## Running the Project

### Run the Deepfake Detection Model

```bash
python deepfake_detection.py
```

The `deepfake_detection.py` script performs:

* Dataset loading
* Image loading
* Image preprocessing
* Image resizing
* Image labeling
* Feature extraction
* Exploratory Data Analysis
* Data visualization
* Train-test data splitting
* Machine Learning model training
* Model evaluation
* Accuracy calculation
* Precision calculation
* Recall calculation
* F1-Score calculation
* Confusion Matrix generation
* Model saving
* Sample image prediction

---

### Run the Streamlit Dashboard

```bash
streamlit run dashboard.py
```

The dashboard will open in your web browser.

Users can upload a face image through the dashboard and the trained model will predict whether the image is likely to be Real or Fake.

---

## Project Output

The project generates:

* Dataset analysis results
* Real and Fake image distribution
* Sample Real image visualization
* Sample Fake image visualization
* Image preprocessing results
* Model evaluation results
* Accuracy score
* Precision score
* Recall score
* F1-Score
* Confusion Matrix
* Saved Deepfake Detection model
* Real/Fake image prediction
* Prediction confidence score
* Interactive Streamlit dashboard

---

## Model Prediction

The Deepfake Detection Tool performs binary classification.

### Real Image

If the model predicts the uploaded image as **Real**, the image is classified as a genuine face image based on the patterns learned during model training.

### Fake Image

If the model predicts the uploaded image as **Fake**, the image is classified as a potentially manipulated or deepfake face image based on the patterns learned during model training.

The system provides a confidence score along with the prediction result.

> Note: The prediction is a Machine Learning-based classification result and should not be considered absolute proof that an image is genuine or manipulated.

---

## Future Enhancements

* Improve deepfake detection accuracy using Deep Learning.
* Implement Convolutional Neural Networks (CNNs).
* Use transfer learning with pretrained models such as ResNet, EfficientNet, or Xception.
* Add video-based deepfake detection.
* Extract and analyze video frames.
* Add face detection and face alignment.
* Implement real-time deepfake detection.
* Add explainable AI techniques for prediction interpretation.
* Display visual explanations for model predictions.
* Improve detection performance on unseen deepfake generation techniques.
* Add support for multiple image formats.
* Add batch image prediction.
* Deploy the Streamlit dashboard online.
* Integrate the tool with social media monitoring systems.
* Add advanced image forensic analysis.
* Improve model robustness against image compression and resizing.
* Add user authentication and prediction history.
* Develop an API for integrating the detection model with other applications.

---

## Limitations

* The model performance depends on the quality and diversity of the training dataset.
* The system may not correctly identify new types of deepfake generation techniques that were not present in the training data.
* Image compression, resizing, lighting, and image quality may affect prediction performance.
* A Machine Learning prediction cannot guarantee that an image is genuinely Real or Fake.
* The current system focuses on face images and does not directly analyze complete videos.

---

## Developed By

**S.K. Aishwarya Krishthee**

---

## License

This project is developed for educational and project purposes.

The dataset is obtained from Kaggle and users should refer to the dataset source page for the applicable dataset license and usage terms.

```

