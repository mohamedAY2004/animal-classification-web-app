import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import EfficientNetB0, preprocess_input
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GlobalAveragePooling2D, Dropout, Dense, LeakyReLU

# Page configuration
st.set_page_config(
    page_title="Animal Classifier",
    page_icon="🐾",
    layout="centered"
)

# Custom CSS for styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Outfit', sans-serif;
    color: #0f172a;
}

.main, .stApp {
    background: linear-gradient(135deg, #f8fafc 0%, #eef2ff 60%, #e0f2fe 100%);
    color: #0f172a;
}

h1 {
    background: linear-gradient(90deg, #e94560, #f39c12, #e94560);
    background-size: 200% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: gradient 3s ease infinite;
    text-align: center;
    font-weight: 700;
    letter-spacing: -0.02em;
}

@keyframes gradient {
    0% { background-position: 0% center; }
    50% { background-position: 100% center; }
    100% { background-position: 0% center; }
}

.prediction-card {
    background: rgba(255, 255, 255, 0.85);
    border: 1px solid rgba(15, 23, 42, 0.08);
    border-radius: 16px;
    padding: 24px;
    box-shadow: 0 10px 30px rgba(15, 23, 42, 0.08);
    margin: 16px 0;
}

.top-prediction {
    font-size: 2.5rem;
    font-weight: 700;
    color: #e94560;
    text-align: center;
    margin-bottom: 8px;
}

.confidence-text {
    font-size: 1.2rem;
    color: #475569;
    text-align: center;
}

.stFileUploader > div > div {
    background: rgba(255, 255, 255, 0.9);
    border: 2px dashed rgba(233, 69, 96, 0.4);
    border-radius: 16px;
}

.stFileUploader > div > div:hover {
    border-color: #e94560;
    background: rgba(255, 255, 255, 1);
}

.stMarkdown p, .stMarkdown span, .stMarkdown li {
    color: #0f172a;
}
</style>
""", unsafe_allow_html=True)

# Class mapping (index -> English name)
CLASS_NAMES = {
    0: "Dog",
    1: "Horse",
    2: "Elephant",
    3: "Butterfly",
    4: "Chicken",
    5: "Cat",
    6: "Cow",
    7: "Sheep",
    8: "Spider",
    9: "Squirrel"
}

# Animal emojis for display
ANIMAL_EMOJIS = {
    "Dog": "🐕",
    "Horse": "🐴",
    "Elephant": "🐘",
    "Butterfly": "🦋",
    "Chicken": "🐔",
    "Cat": "🐱",
    "Cow": "🐄",
    "Sheep": "🐑",
    "Spider": "🕷️",
    "Squirrel": "🐿️"
}

TARGET_SIZE = (224, 224)
# Converted weights file compatible with TF 2.10 runtime
WEIGHTS_PATH = "efficientnetb0_finetuned_final_weights.h5"


@st.cache_resource
def load_model():
    """Build and load the fine-tuned EfficientNetB0 model."""
    # Build the same architecture as in the notebook
    base_model = EfficientNetB0(
        weights='imagenet',
        include_top=False,
        input_shape=(TARGET_SIZE[0], TARGET_SIZE[1], 3)
    )
    
    model = Sequential([
        base_model,
        GlobalAveragePooling2D(),
        Dropout(0.3),
        Dense(256),
        LeakyReLU(alpha=0.1),
        Dropout(0.2),
        Dense(10, activation='softmax')
    ])
    
    # Load the fine-tuned weights
    print(f"Loading weights from {WEIGHTS_PATH}")
    model.load_weights(WEIGHTS_PATH)
    print("Model loaded successfully")
    return model


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Preprocess image for EfficientNetB0."""
    # Resize to target size
    image = image.resize(TARGET_SIZE)
    
    # Convert to RGB if necessary
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Convert to numpy array
    img_array = np.array(image)
    
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)
    
    # Apply EfficientNet preprocessing
    img_array = preprocess_input(img_array)
    
    return img_array


def predict(model, image: Image.Image) -> tuple:
    """Make prediction on the image."""
    processed_image = preprocess_image(image)
    predictions = model.predict(processed_image, verbose=0)
    return predictions[0]


# Main app
st.title("Animal Classifier")
st.markdown(
    "<p style='text-align: center; color: rgba(255,255,255,0.6); font-size: 1.1rem; margin-bottom: 2rem;'>"
    "Upload an image to classify animals using EfficientNetB0"
    "</p>",
    unsafe_allow_html=True
)

# Load model
with st.spinner("Loading model..."):
    model = load_model()

# File uploader
uploaded_file = st.file_uploader(
    "Choose an image...",
    type=["jpg", "jpeg", "png", "webp"],
    help="Upload an image of an animal to classify"
)

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.image(image, caption="Uploaded Image", use_column_width=True)
    
    with col2:
        with st.spinner("Classifying..."):
            predictions = predict(model, image)
        
        # Get top prediction
        top_idx = np.argmax(predictions)
        top_class = CLASS_NAMES[top_idx]
        top_confidence = predictions[top_idx] * 100
        
        # Display top prediction
        st.markdown(
            f"""
            <div class="prediction-card">
                <div class="top-prediction">{ANIMAL_EMOJIS[top_class]} {top_class}</div>
                <div class="confidence-text">{top_confidence:.1f}% confidence</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    
    # Show top 3 predictions
    st.markdown("### Top Predictions")
    
    # Get top 3 indices
    top_3_indices = np.argsort(predictions)[::-1][:3]
    
    for idx in top_3_indices:
        class_name = CLASS_NAMES[idx]
        confidence = predictions[idx] * 100
        emoji = ANIMAL_EMOJIS[class_name]
        
        col_emoji, col_bar = st.columns([0.15, 0.85])
        with col_emoji:
            st.markdown(f"<span style='font-size: 1.5rem;'>{emoji}</span>", unsafe_allow_html=True)
        with col_bar:
            progress_value = float(predictions[idx])  # Streamlit requires native Python float
            st.progress(progress_value, text=f"{class_name}: {confidence:.1f}%")

    # Show all predictions in expander
    with st.expander("View all predictions"):
        for idx in range(10):
            class_name = CLASS_NAMES[idx]
            confidence = predictions[idx] * 100
            emoji = ANIMAL_EMOJIS[class_name]
            st.write(f"{emoji} **{class_name}**: {confidence:.2f}%")

else:
    # Placeholder when no image is uploaded
    st.markdown(
        """
        <div style="
            background: rgba(255, 255, 255, 0.03);
            border: 2px dashed rgba(233, 69, 96, 0.3);
            border-radius: 16px;
            padding: 60px 40px;
            text-align: center;
            margin-top: 20px;
        ">
            <p style="font-size: 3rem; margin-bottom: 16px;">📷</p>
            <p style="color: rgba(255,255,255,0.5); font-size: 1.1rem;">
                Drag and drop an image or click to browse
            </p>
            <p style="color: rgba(255,255,255,0.3); font-size: 0.9rem; margin-top: 8px;">
                Supports: JPG, JPEG, PNG, WEBP
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

# Footer
st.markdown(
    """
    <div style="
        text-align: center;
        margin-top: 60px;
        padding: 20px;
        color: rgba(255,255,255,0.3);
        font-size: 0.85rem;
    ">
        Powered by EfficientNetB0 · Fine-tuned on 26,179 images · 10 animal classes
    </div>
    """,
    unsafe_allow_html=True
)

