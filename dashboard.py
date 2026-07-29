import streamlit as st
import os
import cv2
import joblib
import numpy as np
import pandas as pd
from skimage.feature import hog


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Deepfake Detection Tool",
    page_icon="🔍",
    layout="wide"
)


# ============================================================
# CUSTOM PURPLE THEME
# ============================================================

st.markdown(
    """
    <style>

    /* Main App Background */
    .stApp {
        background-color: #2E1065;
        color: #FFFFFF;
    }

    /* Main Content */
    .main {
        background-color: #2E1065;
    }

    /* Header */
    .main-title {
        font-size: 42px;
        font-weight: bold;
        color: #FFFFFF;
        text-align: center;
        margin-bottom: 10px;
    }

    .subtitle {
        font-size: 18px;
        color: #EDE9FE;
        text-align: center;
        margin-bottom: 30px;
    }

    /* Cards */
    .info-card {
        background-color: #4C1D95;
        padding: 25px;
        border-radius: 15px;
        border: 1px solid #7C3AED;
        margin-bottom: 20px;
    }

    .info-card h3 {
        color: #FFFFFF;
    }

    .info-card p {
        color: #EDE9FE;
        font-size: 16px;
    }

    /* Metric Cards */
    [data-testid="stMetric"] {
        background-color: #4C1D95;
        border: 1px solid #7C3AED;
        padding: 20px;
        border-radius: 12px;
    }

    [data-testid="stMetricLabel"] {
        color: #EDE9FE !important;
    }

    [data-testid="stMetricValue"] {
        color: #FFFFFF !important;
    }

    /* Headings */
    h1, h2, h3, h4 {
        color: #FFFFFF !important;
    }

    /* Normal Text */
    p, label, span {
        color: #EDE9FE;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #1E0A3C;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label {
        color: #FFFFFF !important;
    }

    /* Buttons */
    .stButton > button {
        background-color: #7C3AED;
        color: #FFFFFF;
        border: none;
        border-radius: 10px;
        padding: 10px 25px;
        font-weight: bold;
    }

    .stButton > button:hover {
        background-color: #A78BFA;
        color: #1E0A3C;
    }

    /* File Uploader */
    [data-testid="stFileUploader"] {
        background-color: #4C1D95;
        border: 2px dashed #A78BFA;
        border-radius: 12px;
        padding: 15px;
    }

    /* Select Box */
    div[data-baseweb="select"] > div {
        background-color: #4C1D95;
        color: #FFFFFF;
        border: 1px solid #A78BFA;
    }

    /* Dataframe */
    [data-testid="stDataFrame"] {
        border: 1px solid #7C3AED;
    }

    /* Success Message */
    .real-result {
        background-color: #14532D;
        color: #FFFFFF;
        padding: 25px;
        border-radius: 15px;
        text-align: center;
        font-size: 28px;
        font-weight: bold;
        border: 2px solid #22C55E;
    }

    /* Fake Message */
    .fake-result {
        background-color: #7F1D1D;
        color: #FFFFFF;
        padding: 25px;
        border-radius: 15px;
        text-align: center;
        font-size: 28px;
        font-weight: bold;
        border: 2px solid #EF4444;
    }

    /* Divider */
    hr {
        border-color: #7C3AED;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# PROJECT PATHS
# ============================================================

MODEL_PATH = "models/deepfake_detection_model.pkl"
SCALER_PATH = "models/scaler.pkl"

IMAGE_DIR = "images"

IMAGE_SIZE = (128, 128)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):

        return None, None

    if not os.path.exists(SCALER_PATH):

        return None, None

    model = joblib.load(
        MODEL_PATH
    )

    scaler = joblib.load(
        SCALER_PATH
    )

    return model, scaler


model, scaler = load_model()


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(image):

    image = cv2.resize(
        image,
        IMAGE_SIZE
    )

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    return features


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🔍 Deepfake Detection Tool</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Machine Learning Based Real and Deepfake Image Detection System</div>',
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("📌 Navigation")

page = st.sidebar.radio(
    "Select a Page",
    [
        "🏠 Home",
        "📊 Dataset Overview",
        "📈 Model Performance",
        "🔍 Deepfake Detection"
    ]
)


# ============================================================
# HOME PAGE
# ============================================================

if page == "🏠 Home":

    st.header("Project Overview")

    st.markdown(
        """
        <div class="info-card">

        <h3>About the Project</h3>

        <p>
        The Deepfake Detection Tool is a Machine Learning based system
        designed to classify images as either Real or Deepfake.
        </p>

        <p>
        The system uses image processing and HOG feature extraction
        to identify visual patterns from facial images.
        Multiple Machine Learning models are trained and evaluated
        to identify the best-performing model for deepfake detection.
        </p>

        </div>
        """,
        unsafe_allow_html=True
    )

    st.subheader("🎯 Project Objectives")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            """
            <div class="info-card">

            <h3>Data Analysis</h3>

            <p>✔ Load real and fake image datasets</p>
            <p>✔ Perform image preprocessing</p>
            <p>✔ Extract HOG image features</p>
            <p>✔ Analyze class distribution</p>

            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:

        st.markdown(
            """
            <div class="info-card">

            <h3>Machine Learning</h3>

            <p>✔ Train multiple classification models</p>
            <p>✔ Compare model performance</p>
            <p>✔ Analyze confusion matrix</p>
            <p>✔ Generate ROC curve comparison</p>

            </div>
            """,
            unsafe_allow_html=True
        )

    st.subheader("🤖 Machine Learning Models")

    st.write(
        "The project uses the following Machine Learning models:"
    )

    models_list = pd.DataFrame(
        {
            "Model": [
                "Logistic Regression",
                "Random Forest",
                "Support Vector Machine"
            ],

            "Purpose": [
                "Linear classification",
                "Ensemble-based classification",
                "Margin-based classification"
            ]
        }
    )

    st.dataframe(
        models_list,
        use_container_width=True
    )


# ============================================================
# DATASET OVERVIEW
# ============================================================

elif page == "📊 Dataset Overview":

    st.header("📊 Dataset Overview")

    real_dir = "data/real"

    fake_dir = "data/fake"

    valid_extensions = (
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp"
    )

    real_count = 0

    fake_count = 0

    if os.path.exists(real_dir):

        real_count = len(
            [
                file
                for file in os.listdir(real_dir)
                if file.lower().endswith(
                    valid_extensions
                )
            ]
        )

    if os.path.exists(fake_dir):

        fake_count = len(
            [
                file
                for file in os.listdir(fake_dir)
                if file.lower().endswith(
                    valid_extensions
                )
            ]
        )

    total_images = (
        real_count +
        fake_count
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Total Images",
            total_images
        )

    with col2:

        st.metric(
            "Real Images",
            real_count
        )

    with col3:

        st.metric(
            "Fake Images",
            fake_count
        )

    st.markdown("---")

    st.subheader(
        "📈 Class Distribution"
    )

    distribution_path = os.path.join(
        IMAGE_DIR,
        "class_distribution.png"
    )

    if os.path.exists(
        distribution_path
    ):

        st.image(
            distribution_path,
            use_container_width=True
        )

    else:

        st.info(
            "Class distribution visualization is not available yet."
        )

    st.subheader(
        "📁 Dataset Structure"
    )

    st.code(
        """
data/
│
├── real/
│   ├── real_image1.jpg
│   ├── real_image2.jpg
│   └── ...
│
└── fake/
    ├── fake_image1.jpg
    ├── fake_image2.jpg
    └── ...
        """
    )


# ============================================================
# MODEL PERFORMANCE
# ============================================================

elif page == "📈 Model Performance":

    st.header(
        "📈 Machine Learning Model Performance"
    )

    results_path = "model_comparison.csv"

    if os.path.exists(
        results_path
    ):

        results_df = pd.read_csv(
            results_path
        )

        st.subheader(
            "Model Comparison"
        )

        st.dataframe(
            results_df,
            use_container_width=True
        )

        st.subheader(
            "📊 Model Metrics"
        )

        metric_columns = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score",
            "ROC-AUC"
        ]

        available_metrics = [
            column
            for column in metric_columns
            if column in results_df.columns
        ]

        if available_metrics:

            st.bar_chart(
                results_df.set_index(
                    "Model"
                )[available_metrics]
            )

    else:

        st.warning(
            "model_comparison.csv not found. Run deepfake_detection.py first."
        )


    st.markdown("---")

    st.subheader(
        "📉 ROC Curve Comparison"
    )

    roc_path = os.path.join(
        IMAGE_DIR,
        "roc_curve_comparison.png"
    )

    if os.path.exists(
        roc_path
    ):

        st.image(
            roc_path,
            use_container_width=True
        )

    else:

        st.info(
            "ROC curve visualization is not available yet."
        )


    st.subheader(
        "🔲 Confusion Matrix"
    )

    cm_path = os.path.join(
        IMAGE_DIR,
        "confusion_matrix.png"
    )

    if os.path.exists(
        cm_path
    ):

        st.image(
            cm_path,
            use_container_width=True
        )

    else:

        st.info(
            "Confusion matrix is not available yet."
        )


# ============================================================
# DEEPFAKE DETECTION
# ============================================================

elif page == "🔍 Deepfake Detection":

    st.header(
        "🔍 Deepfake Image Detection"
    )

    st.markdown(
        """
        <div class="info-card">

        <h3>Upload an Image</h3>

        <p>
        Upload a facial image below. The trained Machine Learning
        model will analyze the image and predict whether it is
        Real or Deepfake.
        </p>

        </div>
        """,
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=[
            "jpg",
            "jpeg",
            "png",
            "bmp",
            "webp"
        ]
    )

    if uploaded_file is not None:

        file_bytes = np.asarray(
            bytearray(
                uploaded_file.read()
            ),
            dtype=np.uint8
        )

        image = cv2.imdecode(
            file_bytes,
            cv2.IMREAD_COLOR
        )

        if image is not None:

            st.subheader(
                "Uploaded Image"
            )

            image_rgb = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            st.image(
                image_rgb,
                use_container_width=False,
                width=400
            )

            if st.button(
                "🔍 Detect Deepfake"
            ):

                if model is None or scaler is None:

                    st.error(
                        "Model files not found. "
                        "Please run deepfake_detection.py first."
                    )

                else:

                    with st.spinner(
                        "Analyzing image..."
                    ):

                        features = extract_features(
                            image
                        )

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

                        probabilities = model.predict_proba(
                            features_scaled
                        )[0]


                    if prediction == 0:

                        confidence = (
                            probabilities[0] * 100
                        )

                        st.markdown(
                            f"""
                            <div class="real-result">

                            ✅ REAL IMAGE

                            <br><br>

                            Confidence: {confidence:.2f}%

                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                    else:

                        confidence = (
                            probabilities[1] * 100
                        )

                        st.markdown(
                            f"""
                            <div class="fake-result">

                            ⚠️ DEEPFAKE DETECTED

                            <br><br>

                            Confidence: {confidence:.2f}%

                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                    st.markdown("---")

                    st.subheader(
                        "Prediction Probabilities"
                    )

                    result_df = pd.DataFrame(
                        {
                            "Class": [
                                "Real",
                                "Deepfake"
                            ],

                            "Probability": [
                                probabilities[0],
                                probabilities[1]
                            ]
                        }
                    )

                    st.dataframe(
                        result_df,
                        use_container_width=True
                    )

                    st.bar_chart(
                        result_df.set_index(
                            "Class"
                        )
                    )

        else:

            st.error(
                "Unable to read the uploaded image."
            )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    "---"
)

st.markdown(
    """
    <div style="text-align:center; color:#EDE9FE;">

    <p>
    <b>Deepfake Detection Tool</b>
    </p>

    <p>
    Developed by S.K. Aishwarya Krishthee
    </p>

    <p>
    Machine Learning | Computer Vision | Streamlit
    </p>

    </div>
    """,
    unsafe_allow_html=True
)