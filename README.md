# Bird, Plane and Drone Detection

A web application built with Streamlit and YOLOv8 to detect birds, planes (airplanes), and drones in images and videos.

## Features

*   **Image Detection:** Upload images (JPG, JPEG, PNG) to detect and bound objects of interest.
*   **Video Detection:** Upload videos (MP4, AVI, MOV) to perform frame-by-frame object detection.
*   **Custom YOLO Model:** Uses a pre-trained `best.pt` YOLO model tuned for these specific classes.
*   **Interactive UI:** Simple and clean user interface powered by Streamlit, featuring a custom logo.

## Requirements

Ensure you have Python installed. The required dependencies are typically listed in a `requirements.txt` file (if provided) and include:

*   `streamlit`
*   `ultralytics`
*   `Pillow` (PIL)
*   `opencv-python` (`cv2`)

## Installation & Setup

1.  **Clone or download** this repository.
2.  **Place your model file:** Ensure your trained YOLOv8 model file named `best.pt` is located in the root directory.
3.  **Place your logo (optional):** Ensure `kdlogo.jpg` is in the root directory if you want the custom logo to appear in the header.
4.  **Install dependencies:**

    ```bash
    pip install -r requirements.txt
    ```
    *(If you don't have a requirements.txt, you can install them manually: `pip install streamlit ultralytics Pillow opencv-python-headless`)*

## Running the Application

Run the following command in your terminal from the project directory:

```bash
streamlit run app.py
```

This will start a local server, and your default web browser should open automatically to `http://localhost:8501`.

## How to Use

1.  Open the web app in your browser.
2.  Use the file uploader to select an image or a video file.
3.  The application will automatically process the file:
    *   **For Images:** It displays the uploaded image, runs detection, and displays the annotated image along with the detected classes.
    *   **For Videos:** It processes the video frame-by-frame, displaying the live detection progress, and lists the detected classes at the end.
4.  Review the output below the uploader.

## Docker Support

If a `Dockerfile` is included, you can containerize the application:

1.  **Build the image:**
    ```bash
    docker build -t object-detection-app .
    ```
2.  **Run the container:**
    ```bash
    docker run -p 8501:8501 object-detection-app
    ```
