import hashlib
import os
import shutil
import uuid
from pathlib import Path

import cv2
import h5py
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow.keras.models import load_model


PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
MODEL_DIRS = (
    PROJECT_ROOT / "models",
    PROJECT_ROOT / "model",
    APP_DIR / "models",
    APP_DIR / "model",
)


def find_model(filename, keywords):
    for model_dir in MODEL_DIRS:
        expected_path = model_dir / filename
        if expected_path.is_file():
            return expected_path

    for model_dir in MODEL_DIRS:
        if model_dir.is_dir():
            candidates = sorted(
                (
                    path
                    for path in model_dir.iterdir()
                    if path.is_file()
                    and path.suffix.lower() in {".h5", ".keras"}
                    and any(keyword in path.stem.lower() for keyword in keywords)
                ),
                key=lambda path: path.name.lower(),
            )
            if candidates:
                return candidates[0]

    return MODEL_DIRS[0] / filename


CLASSIFICATION_PATH = find_model(
    "brain_tumor_classification.h5",
    ("tumor_classification", "classification", "classifier"),
)
DETECTION_PATH = find_model(
    "brain_tumor_detection.h5",
    ("brain_tumor_detection", "tumor_detection", "detector"),
)
SEGMENTATION_PATH = find_model(
    "brain_tumor_segmentation.h5",
    ("segment", "segmentation", "unet"),
)

# Keep this order aligned with `categories` in the classifier training notebook.
DETECTION_CLASS_NAMES = ("No tumor", "Tumor")
TUMOR_CLASS_NAMES = (
    "Glioma tumor",
    "Meningioma tumor",
    "No tumor",
    "Pituitary tumor",
)
NO_TUMOR_CLASS_INDEX = 2

st.set_page_config(
    page_title="Brain Tumor AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def load_classifier(model_path, modified_time, file_size):
    return load_model(
        model_path,
        compile=False,
        custom_objects={"Dense": CompatibleDense},
    )


@st.cache_resource(show_spinner=False)
def load_detector(model_path, modified_time, file_size):
    return load_model(
        model_path,
        compile=False,
        custom_objects={"Dense": CompatibleDense},
    )


@st.cache_resource(show_spinner=False)
def load_segmentor(model_path, modified_time, file_size):
    model_path = Path(model_path)
    if model_path.suffix.lower() not in {".h5", ".hdf5"}:
        return load_model(
            model_path,
            compile=False,
            custom_objects={"Dense": CompatibleDense},
        )

    with h5py.File(model_path, "r") as model_file:
        has_model_config = "model_config" in model_file.attrs
        is_keras_weights_file = "layers" in model_file and "vars" in model_file
        is_legacy_weights_file = "layer_names" in model_file.attrs

    if has_model_config:
        return load_model(
            model_path,
            compile=False,
            custom_objects={"Dense": CompatibleDense},
        )
    if not is_keras_weights_file and not is_legacy_weights_file:
        raise ValueError(
            f"{model_path.name} contains neither a saved model configuration "
            "nor a recognized HDF5 weights layout."
        )

    segmentor = build_vgg19_unet()
    if is_legacy_weights_file:
        segmentor.load_weights(model_path)
        return segmentor

    weights_alias = model_path.with_name(
        f".{model_path.stem}.{uuid.uuid4().hex}.weights.h5"
    )
    try:
        try:
            os.link(model_path, weights_alias)
        except OSError:
            shutil.copyfile(model_path, weights_alias)
        segmentor.load_weights(weights_alias)
    finally:
        if weights_alias.exists():
            weights_alias.unlink()

    return segmentor


def build_vgg19_unet():
    layers = tf.keras.layers
    inputs = layers.Input((224, 224, 3))
    backbone = tf.keras.applications.VGG19(
        include_top=False,
        weights=None,
        input_tensor=inputs,
    )

    def conv_block(block_input, filters):
        x = layers.Conv2D(filters, 3, padding="same")(block_input)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv2D(filters, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)
        return layers.Activation("relu")(x)

    def decoder_block(block_input, skip_features, filters):
        x = layers.Conv2DTranspose(
            filters,
            (2, 2),
            strides=2,
            padding="same",
        )(block_input)
        x = layers.Concatenate()([x, skip_features])
        return conv_block(x, filters)

    skip1 = backbone.get_layer("block1_conv2").output
    skip2 = backbone.get_layer("block2_conv2").output
    skip3 = backbone.get_layer("block3_conv4").output
    skip4 = backbone.get_layer("block4_conv4").output
    bottleneck = backbone.get_layer("block5_conv4").output

    decoded = decoder_block(bottleneck, skip4, 512)
    decoded = decoder_block(decoded, skip3, 256)
    decoded = decoder_block(decoded, skip2, 128)
    decoded = decoder_block(decoded, skip1, 64)
    outputs = layers.Conv2D(
        1,
        1,
        padding="same",
        activation="sigmoid",
    )(decoded)
    return tf.keras.Model(inputs, outputs, name="VGG19_U-Net")


def preprocess_segmentation_input(image, size=(224, 224)):
    image = image.resize(size).convert("RGB")
    image_array = np.array(image, dtype=np.float32)[..., ::-1] / 255.0
    return np.expand_dims(image_array, axis=0)


def get_segmentation_mask(segmentor, image):
    input_size = tuple(segmentor.input_shape[1:3])
    mask = segmentor.predict(
        preprocess_segmentation_input(
            image,
            (input_size[1], input_size[0]),
        ),
        verbose=0,
    )
    return np.asarray(mask)[0, :, :, 0], (input_size[1], input_size[0])


class CompatibleDense(tf.keras.layers.Dense):
    @classmethod
    def from_config(cls, config):
        config = dict(config)
        config.pop("quantization_config", None)
        return super().from_config(config)


def preprocess_for_model(image, model):
    input_shape = model.input_shape
    if len(input_shape) != 4 or input_shape[-1] not in (1, 3):
        raise ValueError(
            "The classifier must accept a one- or three-channel image."
        )

    height = input_shape[1] or 224
    width = input_shape[2] or 224
    if input_shape[-1] == 1:
        image_array = np.array(
            image.resize((width, height)).convert("L"),
            dtype=np.float32,
        )
        image_array = np.expand_dims(image_array, axis=-1)
    else:
        image_array = np.array(
            image.resize((width, height)).convert("RGB"),
            dtype=np.float32,
        )
        image_array = tf.keras.applications.vgg16.preprocess_input(image_array)

    if input_shape[-1] == 1:
        image_array /= 255.0
    return np.expand_dims(image_array, axis=0)


def preprocess_for_detector(image, model):
    input_shape = model.input_shape
    if len(input_shape) != 4 or input_shape[-1] != 3:
        raise ValueError("The tumor detector must accept a three-channel image.")

    height = input_shape[1] or 224
    width = input_shape[2] or 224
    resized = image.convert("RGB").resize(
        (width, height),
        resample=Image.Resampling.NEAREST,
    )
    image_array = np.asarray(resized, dtype=np.float32) / 255.0
    return np.expand_dims(image_array, axis=0)


def show_segmentation(original, mask, size):
    predicted_mask = np.squeeze(mask)
    binary_mask = (predicted_mask > 0.5).astype(np.uint8) * 255
    original_resized = np.array(original.resize(size).convert("RGB"))

    display_size = (512, 512)
    original_display = cv2.resize(
        original_resized,
        display_size,
        interpolation=cv2.INTER_CUBIC,
    )
    mask_display = cv2.resize(
        predicted_mask,
        display_size,
        interpolation=cv2.INTER_NEAREST,
    )
    mask_colored = cv2.applyColorMap(binary_mask, cv2.COLORMAP_JET)
    mask_colored = cv2.cvtColor(mask_colored, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(original_resized, 0.68, mask_colored, 0.32, 0)
    overlay_display = cv2.resize(
        overlay,
        display_size,
        interpolation=cv2.INTER_CUBIC,
    )

    image_columns = st.columns(3, gap="large")
    image_columns[0].image(
        original_display,
        caption="Original MRI",
        use_column_width=True,
    )
    image_columns[1].image(
        mask_display,
        caption="Predicted Region",
        clamp=True,
        use_column_width=True,
    )
    image_columns[2].image(
        overlay_display,
        caption="Segmentation Overlay",
        use_column_width=True,
    )


st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }

        .stApp {
            background: linear-gradient(135deg, #f4f7fb 0%, #eef4f8 100%);
        }

        [data-testid="stHeader"] {
            background: transparent;
        }

        [data-testid="stSidebar"] {
            background: #102a43;
        }

        [data-testid="stSidebar"] * {
            color: #edf4f8;
        }

        [data-testid="stSidebar"] hr {
            border-color: rgba(255,255,255,0.12);
        }

        .hero {
            background: linear-gradient(120deg, #102a43 0%, #1f5e78 100%);
            border-radius: 18px;
            padding: 28px 32px;
            color: #ffffff !important;
            margin-bottom: 24px;
            box-shadow: 0 14px 32px rgba(16,42,67,0.14);
        }

        .hero h1 {
            margin: 0 0 8px 0;
            font-size: 32px;
            font-weight: 700;
            color: #ffffff !important;
        }

        .hero p {
            margin: 0;
            color: #ffffff !important;
            font-size: 16px;
        }

        .heading{
        color: white !important;
        }

        .card {
            background: white;
            border: 1px solid #e6edf3;
            border-radius: 16px;
            padding: 22px;
            box-shadow: 0 8px 24px rgba(39,73,96,0.07);
        }

        .metric-card {
            background: white;
            border: 1px solid #e6edf3;
            border-left: 5px solid #278da8;
            border-radius: 14px;
            padding: 18px 20px;
            margin-bottom: 12px;
        }

        .metric-label {
            color: #6b7c8c;
            font-size: 13px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }

        .metric-value {
            color: #102a43;
            font-size: 24px;
            font-weight: 700;
            margin-top: 4px;
        }

        [data-testid="stFileUploader"] section {
            background: white;
            border: 2px dashed #a9c4d2;
            border-radius: 16px;
        }

        [data-testid="stFileUploader"] section:hover {
            border-color: #278da8;
        }

        [data-testid="stFileUploader"],
        [data-testid="stFileUploader"] *,
        [data-testid="stFileUploader"] small,
        [data-testid="stFileUploader"] span,
        [data-testid="stFileUploader"] button,
        [data-testid="stFileUploader"] [data-testid="stMarkdownContainer"] {
            color: #1f2937 !important;
        }

        [data-testid="stFileUploader"] button {
            background: #eaf3f6;
            border: 1px solid #bdd0da;
            border-radius: 8px;
        }

        [data-testid="stFileUploader"] [data-testid="stUploadedFile"] *,
        [data-testid="stFileUploader"] [data-testid="stUploadedFileName"] {
            color: #102a43 !important;
            font-weight: 600;
        }

        .main [data-testid="stMarkdownContainer"],
        .main [data-testid="stText"],
        .main p,
        .main span,
        .main label,
        .main h1,
        .main h2,
        .main h3,
        .main h4 {
            color: black !important;
        }

        [data-testid="stAlert"] p,
        [data-testid="stAlert"] span {
            color: #102a43 !important;
        }

        .stButton button {
            background: #278da8;
            color: white;
            border: none;
            border-radius: 10px;
            padding: 10px 18px;
            font-weight: 600;
        }

        .stButton button:hover {
            background: #1f7289;
            color: white;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


with st.sidebar:
    st.markdown("## 🧠 Brain Tumor AI")
    st.caption("MRI analysis workspace")
    st.divider()
    st.markdown("**Analysis pipeline**")
    st.markdown("1. Upload a brain MRI scan")
    st.markdown("2. Detect tumor presence or classify its type")
    st.markdown("3. Optionally generate a tumor segmentation map")
    st.divider()
    st.caption("Educational use only. Not a medical diagnosis.")


st.markdown(
    """
    <div class="hero heading">
        <h1>Brain Tumor Analysis</h1>
        <p>Check for tumor presence, classify the MRI scan, or optionally generate a tumor mask.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

classifier_ready = CLASSIFICATION_PATH.is_file()
detector_ready = DETECTION_PATH.is_file()
segmentor_ready = SEGMENTATION_PATH.is_file()

left, right = st.columns([1.05, 1], gap="large")

with left:
    # st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("MRI Upload")
    uploaded_file = st.file_uploader(
        "Choose a JPG, JPEG, or PNG image",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded brain MRI", use_column_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

upload_id = (
    hashlib.sha256(uploaded_file.getvalue()).hexdigest()
    if uploaded_file
    else None
)
if st.session_state.get("segmentation_upload_id") != upload_id:
    st.session_state.pop("segmentation_result", None)
    st.session_state["segmentation_upload_id"] = upload_id
if st.session_state.get("detection_upload_id") != upload_id:
    st.session_state.pop("detection_result", None)
    st.session_state["detection_upload_id"] = upload_id

with right:
    # st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Analysis")

    if uploaded_file:
        st.markdown("**Tumor presence detection**")
        if not detector_ready:
            st.warning(
                f"Detection model not found. Save it as "
                f"`{DETECTION_PATH.name}` in `models/`, `model/`, `App/models/`, "
                "or `App/model/`."
            )
        elif st.button(
            "Detect tumor / no tumor",
            key="detect_tumor_button",
            use_container_width=True,
        ):
            detector_stats = DETECTION_PATH.stat()
            detector = load_detector(
                str(DETECTION_PATH),
                detector_stats.st_mtime_ns,
                detector_stats.st_size,
            )
            detector_output_shape = detector.output_shape
            if (
                len(detector_output_shape) != 2
                or detector_output_shape[-1] != len(DETECTION_CLASS_NAMES)
            ):
                st.error(
                    "The detector must output two scores (No tumor, Tumor); "
                    f"this model outputs {detector_output_shape}."
                )
            else:
                with st.spinner("Checking for tumor presence..."):
                    detector_probabilities = np.asarray(
                        detector.predict(
                            preprocess_for_detector(image, detector),
                            verbose=0,
                        )
                    ).reshape(-1)

                if (
                    detector_probabilities.size != len(DETECTION_CLASS_NAMES)
                    or not np.isfinite(detector_probabilities).all()
                ):
                    st.error("The tumor detector returned invalid class scores.")
                else:
                    detector_index = int(np.argmax(detector_probabilities))
                    st.session_state["detection_result"] = (
                        upload_id,
                        detector_index,
                        float(detector_probabilities[detector_index]),
                    )

        detection_result = st.session_state.get("detection_result")
        if detection_result and detection_result[0] == upload_id:
            _, detector_index, detector_score = detection_result
            detection_label = DETECTION_CLASS_NAMES[detector_index]
            if detector_index == 1:
                st.warning(
                    f"Detection model result: **{detection_label}** "
                    f"({detector_score:.1%} model score)."
                )
            else:
                st.success(
                    f"Detection model result: **{detection_label}** "
                    f"({detector_score:.1%} model score)."
                )
        st.divider()

    if not uploaded_file:
        st.info("Upload an MRI scan to begin analysis.")
    elif not classifier_ready:
        st.warning(
            f"Classification model not found. Save it as "
            f"`{CLASSIFICATION_PATH.name}` in `models/`, `model/`, `App/models/`, "
            "or `App/model/`."
        )
    else:
        classifier_stats = CLASSIFICATION_PATH.stat()
        classifier = load_classifier(
            str(CLASSIFICATION_PATH),
            classifier_stats.st_mtime_ns,
            classifier_stats.st_size,
        )
        st.caption(f"Using classification model: `{CLASSIFICATION_PATH.name}`")
        output_shape = classifier.output_shape
        if len(output_shape) != 2 or output_shape[-1] != len(TUMOR_CLASS_NAMES):
            st.error(
                f"The classifier must output {len(TUMOR_CLASS_NAMES)} class "
                f"scores; this model outputs {output_shape}."
            )
            st.stop()

        with st.spinner("Analyzing the MRI scan..."):
            probabilities = np.asarray(
                classifier.predict(
                    preprocess_for_model(image, classifier),
                    verbose=0,
                )
            ).reshape(-1)

        if (
            probabilities.size != len(TUMOR_CLASS_NAMES)
            or not np.isfinite(probabilities).all()
        ):
            st.error("The classifier returned invalid class scores.")
            st.stop()

        predicted_index = int(np.argmax(probabilities))
        predicted_class = TUMOR_CLASS_NAMES[predicted_index]
        confidence = float(probabilities[predicted_index])
        tumor_detected = predicted_index != NO_TUMOR_CLASS_INDEX

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Predicted Classification</div>
                <div class="metric-value">{predicted_class}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Prediction Confidence</div>
                <div class="metric-value">{confidence:.1%}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("**Class probabilities**")
        for class_name, probability in zip(TUMOR_CLASS_NAMES, probabilities):
            st.write(f"{class_name}: {probability:.1%}")
            st.progress(float(probability))

        if tumor_detected:
            st.warning("The classifier identified a tumor class.")
        else:
            st.success("The classifier identified no tumor.")

        if tumor_detected:
            if not segmentor_ready:
                st.warning(
                    f"Segmentation model not found. Save it as "
                    f"`{SEGMENTATION_PATH.name}` in `models/`, `model/`, "
                    "`App/models/`, or `App/model/`."
                )
            elif st.button("Generate segmentation map", use_container_width=True):
                segmentor_stats = SEGMENTATION_PATH.stat()
                segmentor = load_segmentor(
                    str(SEGMENTATION_PATH),
                    segmentor_stats.st_mtime_ns,
                    segmentor_stats.st_size,
                )
                if len(segmentor.output_shape) != 4:
                    st.error(
                        "The segmentation model must output a spatial mask "
                        "(batch, height, width, channels); this model outputs "
                        f"{segmentor.output_shape}. Please save the brain "
                        "tumor segmentation model."
                    )
                else:
                    with st.spinner("Generating the tumor segmentation map..."):
                        mask, input_size = get_segmentation_mask(segmentor, image)
                    st.session_state["segmentation_result"] = (mask, input_size)
        else:
            st.info("Segmentation is available for tumor classifications.")

    st.markdown("</div>", unsafe_allow_html=True)

segmentation_result = st.session_state.get("segmentation_result")
if upload_id and segmentation_result:
    st.markdown("### Segmentation Result")
    show_segmentation(image, *segmentation_result)
