import os
import cv2
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from skimage.feature import hog

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

DATA_DIR = "data"
REAL_DIR = os.path.join(DATA_DIR, "real")
FAKE_DIR = os.path.join(DATA_DIR, "fake")

IMAGE_SIZE = (128, 128)

MODEL_DIR = "models"
IMAGE_DIR = "images"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(IMAGE_DIR, exist_ok=True)


# ============================================================
# 2. LOAD IMAGE DATASET
# ============================================================

print("=" * 70)
print("DEEPFAKE DETECTION USING MACHINE LEARNING")
print("=" * 70)

print("\nLoading dataset...")

X = []
y = []

valid_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def extract_features(image_path):
    """
    Read an image, resize it and extract HOG features.
    """

    image = cv2.imread(image_path)

    if image is None:
        return None

    image = cv2.resize(image, IMAGE_SIZE)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    return features


# ============================================================
# 3. LOAD REAL IMAGES
# ============================================================

if os.path.exists(REAL_DIR):

    for filename in os.listdir(REAL_DIR):

        if filename.lower().endswith(valid_extensions):

            image_path = os.path.join(REAL_DIR, filename)

            features = extract_features(image_path)

            if features is not None:
                X.append(features)
                y.append(0)


# ============================================================
# 4. LOAD FAKE IMAGES
# ============================================================

if os.path.exists(FAKE_DIR):

    for filename in os.listdir(FAKE_DIR):

        if filename.lower().endswith(valid_extensions):

            image_path = os.path.join(FAKE_DIR, filename)

            features = extract_features(image_path)

            if features is not None:
                X.append(features)
                y.append(1)


# ============================================================
# 5. CHECK DATASET
# ============================================================

if len(X) == 0:

    print("\nERROR: No images found.")

    print("\nPlease make sure your dataset structure is:")

    print("""
data/
├── real/
│   ├── real_image1.jpg
│   ├── real_image2.jpg
│   └── ...
│
└── fake/
    ├── fake_image1.jpg
    ├── fake_image2.jpg
    └── ...
""")

    exit()


X = np.array(X)
y = np.array(y)

print("\nDataset loaded successfully!")

print("\nFeature Shape:")
print(X.shape)

print("\nTotal Images:")
print(len(X))

print("\nReal Images:")
print(np.sum(y == 0))

print("\nFake Images:")
print(np.sum(y == 1))


# ============================================================
# 6. DATASET INFORMATION
# ============================================================

print("\n" + "=" * 70)
print("DATASET INFORMATION")
print("=" * 70)

print("\nClass Distribution:")

class_distribution = pd.Series(y).value_counts()

print(class_distribution)

print("\nClass Percentages:")

class_percentage = pd.Series(y).value_counts(normalize=True) * 100

print(class_percentage)


# ============================================================
# 7. CLASS DISTRIBUTION VISUALIZATION
# ============================================================

plt.figure(figsize=(8, 6))

plt.bar(
    ["Real", "Fake"],
    [
        np.sum(y == 0),
        np.sum(y == 1)
    ]
)

plt.title("Real vs Fake Image Distribution")
plt.xlabel("Class")
plt.ylabel("Number of Images")

plt.savefig(
    os.path.join(
        IMAGE_DIR,
        "class_distribution.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 8. TRAIN-TEST SPLIT
# ============================================================

print("\n" + "=" * 70)
print("TRAIN-TEST SPLIT")
print("=" * 70)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:")
print(len(X_train))

print("\nTesting Samples:")
print(len(X_test))


# ============================================================
# 9. FEATURE SCALING
# ============================================================

print("\n" + "=" * 70)
print("FEATURE SCALING")
print("=" * 70)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

print("\nFeature scaling completed.")


# ============================================================
# 10. DEFINE MACHINE LEARNING MODELS
# ============================================================

print("\n" + "=" * 70)
print("MACHINE LEARNING MODEL TRAINING")
print("=" * 70)

models = {

    "Logistic Regression":
        LogisticRegression(
            max_iter=1000,
            random_state=42
        ),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ),

    "Support Vector Machine":
        SVC(
            probability=True,
            random_state=42
        )
}


# ============================================================
# 11. TRAIN AND EVALUATE MODELS
# ============================================================

results = []

trained_models = {}

roc_data = {}

for model_name, model in models.items():

    print("\nTraining:", model_name)

    model.fit(
        X_train_scaled,
        y_train
    )

    trained_models[model_name] = model

    y_pred = model.predict(
        X_test_scaled
    )

    y_probability = model.predict_proba(
        X_test_scaled
    )[:, 1]

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test,
        y_probability
    )

    results.append({

        "Model": model_name,

        "Accuracy": accuracy,

        "Precision": precision,

        "Recall": recall,

        "F1-Score": f1,

        "ROC-AUC": roc_auc

    })

    fpr, tpr, _ = roc_curve(
        y_test,
        y_probability
    )

    roc_data[model_name] = (
        fpr,
        tpr,
        roc_auc
    )

    print("\nModel:", model_name)

    print("Accuracy:", accuracy)

    print("Precision:", precision)

    print("Recall:", recall)

    print("F1-Score:", f1)

    print("ROC-AUC:", roc_auc)


# ============================================================
# 12. MODEL COMPARISON
# ============================================================

print("\n" + "=" * 70)
print("MODEL COMPARISON")
print("=" * 70)

results_df = pd.DataFrame(
    results
)

print("\n")
print(results_df)


results_df.to_csv(
    "model_comparison.csv",
    index=False
)


# ============================================================
# 13. SELECT BEST MODEL
# ============================================================

best_model_name = results_df.loc[
    results_df["ROC-AUC"].idxmax(),
    "Model"
]

best_model = trained_models[
    best_model_name
]

print("\n" + "=" * 70)

print("BEST MODEL")

print("=" * 70)

print("\nBest Model:")
print(best_model_name)


# ============================================================
# 14. ROC CURVE COMPARISON
# ============================================================

plt.figure(figsize=(8, 6))

for model_name, (
    fpr,
    tpr,
    roc_auc
) in roc_data.items():

    plt.plot(
        fpr,
        tpr,
        label=f"{model_name} (AUC = {roc_auc:.3f})"
    )


plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.title(
    "ROC Curve Comparison"
)

plt.xlabel(
    "False Positive Rate"
)

plt.ylabel(
    "True Positive Rate"
)

plt.legend()

plt.savefig(
    os.path.join(
        IMAGE_DIR,
        "roc_curve_comparison.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 15. CONFUSION MATRIX
# ============================================================

best_predictions = best_model.predict(
    X_test_scaled
)

cm = confusion_matrix(
    y_test,
    best_predictions
)

print("\nConfusion Matrix:")

print(cm)


plt.figure(figsize=(7, 6))

plt.imshow(
    cm,
    interpolation="nearest"
)

plt.title(
    "Confusion Matrix - Best Model"
)

plt.colorbar()

plt.xticks(
    [0, 1],
    ["Real", "Fake"]
)

plt.yticks(
    [0, 1],
    ["Real", "Fake"]
)

plt.xlabel(
    "Predicted Label"
)

plt.ylabel(
    "Actual Label"
)


for i in range(2):

    for j in range(2):

        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )


plt.savefig(
    os.path.join(
        IMAGE_DIR,
        "confusion_matrix.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 16. CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 70)

print("CLASSIFICATION REPORT")

print("=" * 70)

print(
    classification_report(
        y_test,
        best_predictions,
        target_names=[
            "Real",
            "Fake"
        ],
        zero_division=0
    )
)


# ============================================================
# 17. SAVE BEST MODEL
# ============================================================

model_path = os.path.join(
    MODEL_DIR,
    "deepfake_detection_model.pkl"
)

scaler_path = os.path.join(
    MODEL_DIR,
    "scaler.pkl"
)


joblib.dump(
    best_model,
    model_path
)

joblib.dump(
    scaler,
    scaler_path
)


print("\n" + "=" * 70)

print("MODEL SAVING")

print("=" * 70)

print(
    "\nBest model saved at:"
)

print(
    model_path
)

print(
    "\nScaler saved at:"
)

print(
    scaler_path
)


# ============================================================
# 18. INDIVIDUAL IMAGE PREDICTION
# ============================================================

def predict_image(
    image_path,
    model,
    scaler
):

    features = extract_features(
        image_path
    )

    if features is None:

        print(
            "Unable to read image."
        )

        return


    features = features.reshape(
        1,
        -1
    )


    features_scaled = scaler.transform(
        features
    )


    prediction = model.predict(
        features_scaled
    )[0]


    probability = model.predict_proba(
        features_scaled
    )[0]


    if prediction == 0:

        result = "REAL"

        confidence = probability[0] * 100

    else:

        result = "DEEPFAKE"

        confidence = probability[1] * 100


    print("\n" + "=" * 70)

    print(
        "DEEPFAKE DETECTION RESULT"
    )

    print("=" * 70)

    print(
        "\nImage:"
    )

    print(
        image_path
    )

    print(
        "\nPrediction:"
    )

    print(
        result
    )

    print(
        "\nConfidence:"
    )

    print(
        f"{confidence:.2f}%"
    )


# ============================================================
# 19. SAMPLE PREDICTION
# ============================================================

sample_image = None

if os.path.exists(REAL_DIR):

    real_images = [

        file for file in os.listdir(
            REAL_DIR
        )

        if file.lower().endswith(
            valid_extensions
        )

    ]

    if len(real_images) > 0:

        sample_image = os.path.join(
            REAL_DIR,
            real_images[0]
        )


if sample_image is not None:

    predict_image(
        sample_image,
        best_model,
        scaler
    )


# ============================================================
# 20. PROJECT COMPLETION
# ============================================================

print("\n" + "=" * 70)

print(
    "DEEPFAKE DETECTION PROJECT COMPLETED SUCCESSFULLY"
)

print("=" * 70)

print(
    "\nGenerated Files:"
)

print(
    "1. model_comparison.csv"
)

print(
    "2. images/class_distribution.png"
)

print(
    "3. images/roc_curve_comparison.png"
)

print(
    "4. images/confusion_matrix.png"
)

print(
    "5. models/deepfake_detection_model.pkl"
)

print(
    "6. models/scaler.pkl"
)

print(
    "\nBest Model:"
)

print(
    best_model_name
)

print(
    "\nYou can now run the Streamlit dashboard."
)

print(
    "\nCommand:"
)

print(
    "streamlit run dashboard.py"
)