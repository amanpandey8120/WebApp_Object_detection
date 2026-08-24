import streamlit as st
from ultralytics import YOLO
from PIL import Image
import tempfile
import cv2
import os

# ==============================
# Load YOLO Model
# ==============================
model = YOLO("best.pt")

import base64

# ==============================
# Streamlit Title
# ==============================
with open("kdlogo.jpg", "rb") as f:
    logo_b64 = base64.b64encode(f.read()).decode()

st.markdown(f"""
<div style="display:flex; align-items:center; gap:15px;">
    <img src="data:image/jpeg;base64,{logo_b64}" style="height:60px;">
    <h1 style="margin:0;">Bird, Plane and Drone Detection</h1>
</div>
""", unsafe_allow_html=True)

# ==============================
# Upload Image or Video
# ==============================
uploaded_file = st.file_uploader(
    "Upload Image or Video",
    type=["jpg", "jpeg", "png", "mp4", "avi", "mov"]
)

# ==============================
# Process Uploaded File
# ==============================
if uploaded_file is not None:

    # Get uploaded file extension
    file_extension = os.path.splitext(uploaded_file.name)[1]

    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as temp_file:
        temp_file.write(uploaded_file.getbuffer())
        temp_path = temp_file.name

    file_type = uploaded_file.type

    # ==============================
    # IMAGE DETECTION
    # ==============================
    if "image" in file_type:

        # Display uploaded image
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)

        # Run YOLO prediction
        results = model.predict(
            source=temp_path,
            conf=0.60,
            verbose=False
        )

        detected_classes = set()

        # Extract detected classes
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                class_name = r.names[cls_id].lower()

                if "bird" in class_name:
                    detected_classes.add("Bird")

                elif "plane" in class_name or "airplane" in class_name:
                    detected_classes.add("Plane")

                elif "drone" in class_name:
                    detected_classes.add("Drone")

        # Draw bounding boxes
        annotated_frame = results[0].plot()

        # Show detection image
        st.image(
            annotated_frame,
            caption="Detection Result",
            channels="BGR",
            use_container_width=True
        )

        # Show result
        if not detected_classes:
            st.error("❌ No Bird, Plane or Drone Detected")

        else:
            st.success("✅ Detected: " + ", ".join(detected_classes))

    # ==============================
    # VIDEO DETECTION
    # ==============================
    elif "video" in file_type:

        st.video(temp_path)

        cap = cv2.VideoCapture(temp_path)

        stframe = st.empty()

        detected_classes = set()

        while cap.isOpened():

            ret, frame = cap.read()

            if not ret:
                break

            # Run YOLO prediction
            results = model.predict(
                frame,
                conf=0.60,
                verbose=False
            )

            # Extract detected classes
            for r in results:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    class_name = r.names[cls_id].lower()

                    if "bird" in class_name:
                        detected_classes.add("Bird")

                    elif "plane" in class_name or "airplane" in class_name:
                        detected_classes.add("Plane")

                    elif "drone" in class_name:
                        detected_classes.add("Drone")

            # Draw bounding boxes
            annotated_frame = results[0].plot()

            # Display video frame
            stframe.image(
                annotated_frame,
                channels="BGR",
                use_container_width=True
            )

        cap.release()

        # Show final video result
        if not detected_classes:
            st.error("❌ No Bird, Plane or Drone Detected in Video")

        else:
            st.success("✅ Detected in Video: " + ", ".join(detected_classes))
