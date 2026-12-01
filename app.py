
import os
import cv2
import fitz
import time
import math
import shutil
import hashlib
import tempfile
import subprocess
import threading
import numpy as np
import streamlit as st

from pathlib import Path
from PIL import Image
from cvzone.HandTrackingModule import HandDetector
from streamlit_webrtc import (
    webrtc_streamer,
    WebRtcMode,
    VideoProcessorBase
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Gesture-Controlled Smart Presentation System",
    layout="wide"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #f5f7fb;
}

.title-box {
    background-color: #172554;
    padding: 25px;
    border-radius: 14px;
    text-align: center;
    margin-bottom: 25px;
}

.title-box h1 {
    color: white;
    font-size: 32px;
    margin-bottom: 8px;
}

.title-box p {
    color: #dbeafe;
    font-size: 16px;
    margin-bottom: 0;
}

.heading-box {
    background-color: #172554;
    padding: 12px 18px;
    border-radius: 9px;
    margin-bottom: 15px;
}

.heading-box h3 {
    color: white;
    font-size: 19px;
    margin: 0;
}
</style>
""", unsafe_allow_html=True)


def heading_box(title):
    st.markdown(
        f'<div class="heading-box"><h3>{title}</h3></div>',
        unsafe_allow_html=True
    )


# --------------------------------------------------
# MAIN TITLE
# --------------------------------------------------

st.markdown("""
<div class="title-box">
    <h1>Gesture-Controlled Smart Presentation System</h1>
    <p>
        Control your presentations hands-free using real-time
        hand gesture recognition.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# PRESENTATION CONTROLLER
# --------------------------------------------------

class PresentationController:

    def __init__(self):

        self.lock = threading.RLock()

        self.slides = []
        self.annotations = []

        self.current_slide = 0

        self.pointer = None
        self.cursor_mode = "none"

        self.gesture = "Waiting for hand"
        self.action = "Show your hand to the camera"

    def load_slides(self, slides):

        with self.lock:

            self.slides = [
                slide.copy() for slide in slides
            ]

            self.current_slide = 0

            self.pointer = None
            self.cursor_mode = "none"

            self.annotations = [
                np.zeros(
                    (slide.shape[0], slide.shape[1], 4),
                    dtype=np.uint8
                )
                for slide in self.slides
            ]

            self.gesture = "Presentation Ready"
            self.action = "Show a hand gesture"

    def set_status(self, gesture, action):

        with self.lock:
            self.gesture = gesture
            self.action = action

    def next_slide(self):

        with self.lock:

            if self.slides:

                if self.current_slide < len(self.slides) - 1:

                    self.current_slide += 1
                    self.action = "Next Slide"

                else:

                    self.action = "Already at Last Slide"

                self.pointer = None
                self.cursor_mode = "none"

    def previous_slide(self):

        with self.lock:

            if self.slides:

                if self.current_slide > 0:

                    self.current_slide -= 1
                    self.action = "Previous Slide"

                else:

                    self.action = "Already at First Slide"

                self.pointer = None
                self.cursor_mode = "none"

    def set_pointer(self, x, y):

        with self.lock:

            self.pointer = (x, y)
            self.cursor_mode = "pointer"

    def remove_pointer(self):

        with self.lock:

            self.pointer = None
            self.cursor_mode = "none"

    def draw_segment(self, start, end):

        with self.lock:

            if not self.slides:
                return

            annotation = self.annotations[self.current_slide]

            height, width = annotation.shape[:2]

            x1 = int(start[0] * width)
            y1 = int(start[1] * height)

            x2 = int(end[0] * width)
            y2 = int(end[1] * height)

            x1 = max(0, min(x1, width - 1))
            y1 = max(0, min(y1, height - 1))

            x2 = max(0, min(x2, width - 1))
            y2 = max(0, min(y2, height - 1))

            cv2.line(
                annotation,
                (x1, y1),
                (x2, y2),
                (0, 0, 255, 255),
                5,
                cv2.LINE_AA
            )

    def erase_at(self, point):

        with self.lock:

            if not self.slides:
                return

            annotation = self.annotations[self.current_slide]

            height, width = annotation.shape[:2]

            x = int(point[0] * width)
            y = int(point[1] * height)

            x = max(0, min(x, width - 1))
            y = max(0, min(y, height - 1))

            cv2.circle(
                annotation,
                (x, y),
                55,
                (0, 0, 0, 0),
                -1
            )

            self.pointer = point
            self.cursor_mode = "eraser"

    def get_state(self):

        with self.lock:

            total_slides = len(self.slides)
            current_slide = self.current_slide

            if total_slides > 0:

                slide = self.slides[current_slide].copy()

                annotation = (
                    self.annotations[current_slide].copy()
                )

            else:

                slide = None
                annotation = None

            return (
                slide,
                annotation,
                current_slide,
                total_slides,
                self.pointer,
                self.cursor_mode,
                self.gesture,
                self.action
            )


# --------------------------------------------------
# POWERPOINT TO PDF
# --------------------------------------------------

def powerpoint_to_pdf(file_path, output_folder):

    libreoffice = (
        shutil.which("libreoffice")
        or shutil.which("soffice")
    )

    if not libreoffice:

        raise RuntimeError(
            "LibreOffice is not installed. "
            "Check packages.txt."
        )

    profile_folder = os.path.join(
        output_folder,
        "libreoffice_profile"
    )

    os.makedirs(profile_folder, exist_ok=True)

    result = subprocess.run(
        [
            libreoffice,
            "--headless",
            f"-env:UserInstallation={Path(profile_folder).as_uri()}",
            "--convert-to",
            "pdf",
            "--outdir",
            output_folder,
            file_path
        ],
        capture_output=True,
        text=True,
        timeout=180
    )

    pdf_path = os.path.join(
        output_folder,
        Path(file_path).stem + ".pdf"
    )

    if not os.path.exists(pdf_path):

        raise RuntimeError(
            "PowerPoint conversion failed: "
            + result.stderr[-1000:]
        )

    return pdf_path


# --------------------------------------------------
# PDF TO SLIDE IMAGES
# --------------------------------------------------

def pdf_to_images(pdf_path):

    slides = []

    document = fitz.open(pdf_path)

    try:

        for page in document:

            pix = page.get_pixmap(
                matrix=fitz.Matrix(2, 2),
                alpha=False
            )

            image = np.frombuffer(
                pix.samples,
                dtype=np.uint8
            )

            image = image.reshape(
                pix.height,
                pix.width,
                pix.n
            )

            if pix.n == 4:

                image = cv2.cvtColor(
                    image,
                    cv2.COLOR_RGBA2BGR
                )

            else:

                image = cv2.cvtColor(
                    image,
                    cv2.COLOR_RGB2BGR
                )

            slides.append(image.copy())

    finally:

        document.close()

    if not slides:

        raise RuntimeError(
            "No slide images were extracted."
        )

    return slides


# --------------------------------------------------
# PROCESS PRESENTATION
# --------------------------------------------------

def process_presentation(uploaded_file):

    with tempfile.TemporaryDirectory() as temp_folder:

        file_path = os.path.join(
            temp_folder,
            uploaded_file.name
        )

        with open(file_path, "wb") as file:
            file.write(uploaded_file.getvalue())

        extension = Path(file_path).suffix.lower()

        if extension in [".ppt", ".pptx"]:

            pdf_path = powerpoint_to_pdf(
                file_path,
                temp_folder
            )

        elif extension == ".pdf":

            pdf_path = file_path

        else:

            raise ValueError(
                "Upload a PPT, PPTX or PDF file."
            )

        return pdf_to_images(pdf_path)


# --------------------------------------------------
# GESTURE PROCESSOR
# --------------------------------------------------

class GestureProcessor(VideoProcessorBase):

    def __init__(self, controller):

        self.controller = controller

        self.detector = HandDetector(
            detectionCon=0.75,
            maxHands=1
        )

        self.previous_draw_point = None
        self.drawing_active = False

        # Open Palm detection stability
        self.open_palm_frames = 0
        self.open_palm_active = False

        # Previous slide protection
        self.previous_gesture_active = False

    def draw_status_banner(self, frame, gesture, action):

        height, width, _ = frame.shape

        cv2.rectangle(
            frame,
            (0, 0),
            (width, 85),
            (23, 37, 84),
            -1
        )

        cv2.putText(
            frame,
            f"GESTURE: {gesture}",
            (15, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        cv2.putText(
            frame,
            f"ACTION: {action}",
            (15, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (100, 255, 150),
            2,
            cv2.LINE_AA
        )

    def recv(self, frame):

        image = frame.to_ndarray(
            format="bgr24"
        )

        image = cv2.flip(image, 1)

        image = self.process(image)

        return frame.from_ndarray(
            image,
            format="bgr24"
        )

    def process(self, frame):

        height, width, _ = frame.shape

        hands, frame = self.detector.findHands(
            frame,
            draw=False
        )

        gesture = "No Hand Detected"
        action = "Show your hand to the camera"

        if hands:

            hand = hands[0]
            landmarks = hand["lmList"]

            # ----------------------------------
            # DRAW GREEN LANDMARK DOTS
            # ----------------------------------

            for point in landmarks:

                cv2.circle(
                    frame,
                    (point[0], point[1]),
                    4,
                    (0, 255, 0),
                    -1
                )

            fingers = self.detector.fingersUp(hand)

            finger_pose = fingers[1:]

            thumb = landmarks[4]
            index = landmarks[8]

            distance = math.dist(
                thumb[:2],
                index[:2]
            )

            x = max(0, min(index[0] / width, 1))
            y = max(0, min(index[1] / height, 1))

            # ----------------------------------
            # LANDMARK-BASED OPEN PALM DETECTION
            # ----------------------------------

            wrist = landmarks[0]

            finger_pairs = [
                (8, 6),     # Index
                (12, 10),   # Middle
                (16, 14),   # Ring
                (20, 18)    # Pinky
            ]

            extended_fingers = []

            for tip_id, pip_id in finger_pairs:

                tip_distance = math.dist(
                    wrist[:2],
                    landmarks[tip_id][:2]
                )

                pip_distance = math.dist(
                    wrist[:2],
                    landmarks[pip_id][:2]
                )

                extended_fingers.append(
                    tip_distance > pip_distance * 1.08
                )

            is_open_palm = all(extended_fingers)

            if is_open_palm:

                self.open_palm_frames += 1

            else:

                self.open_palm_frames = 0

            # Require consecutive frames for stability
            is_open_palm = self.open_palm_frames >= 3

            # ----------------------------------
            # OPEN PALM - NEXT SLIDE
            # ----------------------------------

            if is_open_palm:

                gesture = "OPEN PALM DETECTED"
                action = "MOVING TO NEXT SLIDE"

                self.previous_draw_point = None
                self.drawing_active = False
                self.previous_gesture_active = False

                self.controller.remove_pointer()

                if not self.open_palm_active:

                    self.open_palm_active = True

                    self.controller.next_slide()

            else:

                self.open_palm_active = False

                # ----------------------------------
                # TWO FINGERS - POINTER
                # ----------------------------------

                if finger_pose == [1, 1, 0, 0]:

                    gesture = "Two Fingers"
                    action = "Moving Pointer"

                    self.previous_draw_point = None
                    self.drawing_active = False

                    self.previous_gesture_active = False

                    self.controller.set_pointer(x, y)

                # ----------------------------------
                # THREE FINGERS - ERASER
                # ----------------------------------

                elif finger_pose == [1, 1, 1, 0]:

                    gesture = "Three Fingers"
                    action = "Erasing Annotations"

                    self.previous_draw_point = None
                    self.drawing_active = False

                    self.previous_gesture_active = False

                    self.controller.erase_at((x, y))

                # ----------------------------------
                # INDEX FINGER ONLY
                # ----------------------------------

                elif finger_pose == [1, 0, 0, 0]:

                    if distance >= 40:

                        gesture = "Index + Thumb Apart"
                        action = "Previous Slide"

                        self.previous_draw_point = None
                        self.drawing_active = False

                        self.controller.remove_pointer()

                        if not self.previous_gesture_active:

                            self.previous_gesture_active = True

                            self.controller.previous_slide()

                    elif distance < 25:

                        gesture = "Pinch"
                        action = "Drawing on Slide"

                        self.previous_gesture_active = False

                        if not self.drawing_active:

                            self.drawing_active = True
                            self.previous_draw_point = (x, y)

                        else:

                            if self.previous_draw_point is not None:

                                self.controller.draw_segment(
                                    self.previous_draw_point,
                                    (x, y)
                                )

                            self.previous_draw_point = (x, y)

                        self.controller.remove_pointer()

                    else:

                        gesture = "Index Finger"
                        action = "No Action"

                        self.previous_gesture_active = False

                        self.previous_draw_point = None
                        self.drawing_active = False

                        self.controller.remove_pointer()

                else:

                    gesture = "Unrecognized Gesture"
                    action = "No Action"

                    self.previous_gesture_active = False

                    self.previous_draw_point = None
                    self.drawing_active = False

                    self.controller.remove_pointer()

        else:

            self.open_palm_frames = 0
            self.open_palm_active = False

            self.previous_gesture_active = False

            self.previous_draw_point = None
            self.drawing_active = False

            self.controller.remove_pointer()

        # ----------------------------------
        # UPDATE GESTURE AND ACTION
        # ----------------------------------

        self.controller.set_status(
            gesture,
            action
        )

        self.draw_status_banner(
            frame,
            gesture,
            action
        )

        return frame


# --------------------------------------------------
# PRESENTATION VIEWER
# --------------------------------------------------

@st.fragment(run_every=0.5)
def presentation_viewer(controller):

    state = controller.get_state()

    if len(state) == 6:

        (
            slide,
            annotation,
            current_slide,
            total_slides,
            pointer,
            action
        ) = state

        cursor_mode = (
            "pointer" if pointer is not None else "none"
        )

        gesture = "Gesture detection"

    elif len(state) == 8:

        (
            slide,
            annotation,
            current_slide,
            total_slides,
            pointer,
            cursor_mode,
            gesture,
            action
        ) = state

    else:

        st.error("Unexpected presentation state format.")
        return

    if slide is None:

        st.info(
            "Upload a presentation to view your slides here."
        )

        return

    # ----------------------------------
    # APPLY TRANSPARENT ANNOTATIONS
    # ----------------------------------

    if annotation is not None:

        alpha = (
            annotation[:, :, 3:4].astype(np.float32) / 255.0
        )

        slide_float = slide.astype(np.float32)

        annotation_float = (
            annotation[:, :, :3].astype(np.float32)
        )

        slide = (
            slide_float * (1 - alpha)
            + annotation_float * alpha
        ).astype(np.uint8)

    # ----------------------------------
    # POINTER AND ERASER
    # ----------------------------------

    if pointer is not None:

        h, w = slide.shape[:2]

        px = int(pointer[0] * w)
        py = int(pointer[1] * h)

        px = max(0, min(px, w - 1))
        py = max(0, min(py, h - 1))

        if cursor_mode == "pointer":

            cv2.circle(
                slide,
                (px, py),
                25,
                (0, 0, 0),
                3
            )

            cv2.circle(
                slide,
                (px, py),
                21,
                (0, 255, 0),
                -1
            )

        elif cursor_mode == "eraser":

            cv2.circle(
                slide,
                (px, py),
                55,
                (0, 0, 255),
                4
            )

            cv2.circle(
                slide,
                (px, py),
                51,
                (255, 255, 255),
                2
            )

    rgb_slide = cv2.cvtColor(
        slide,
        cv2.COLOR_BGR2RGB
    )

    pil_slide = Image.fromarray(rgb_slide)

    st.image(
        pil_slide,
        width="stretch"
    )

    st.write(
        f"Slide {current_slide + 1} of {total_slides}"
    )

    st.progress(
        (current_slide + 1) / total_slides
    )

    st.markdown(
        f"**Detected Gesture:** {gesture}"
    )

    st.markdown(
        f"**Action:** {action}"
    )


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

APP_VERSION = 5

if (
    "app_version" not in st.session_state
    or st.session_state.app_version != APP_VERSION
):

    st.session_state.controller = PresentationController()

    st.session_state.loaded_file_id = None

    st.session_state.app_version = APP_VERSION

elif "controller" not in st.session_state:

    st.session_state.controller = PresentationController()

if "loaded_file_id" not in st.session_state:

    st.session_state.loaded_file_id = None

controller = st.session_state.controller


# --------------------------------------------------
# UPLOAD PRESENTATION
# --------------------------------------------------

heading_box("Upload Your Presentation")

uploaded_file = st.file_uploader(
    "Upload your PPT, PPTX or PDF presentation",
    type=["ppt", "pptx", "pdf"]
)

if uploaded_file is not None:

    file_bytes = uploaded_file.getvalue()

    file_id = hashlib.md5(file_bytes).hexdigest()

    if st.session_state.loaded_file_id != file_id:

        try:

            with st.spinner(
                "Converting your presentation into slides..."
            ):

                slides = process_presentation(uploaded_file)

                controller.load_slides(slides)

                st.session_state.loaded_file_id = file_id

            st.success(
                f"Presentation loaded successfully! "
                f"{len(slides)} slides detected."
            )

        except Exception as error:

            st.error(
                f"Unable to process presentation: {error}"
            )

            st.session_state.loaded_file_id = None


# --------------------------------------------------
# VIEWER AND WEBCAM
# --------------------------------------------------

left_column, right_column = st.columns([1.6, 1])

with left_column:

    heading_box("Presentation Viewer")

    presentation_viewer(controller)


with right_column:

    heading_box("Live Webcam")

    webrtc_streamer(
        key="gesture-presentation-camera-v5",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=lambda: GestureProcessor(
            controller
        ),
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True
    )

    st.caption(
        "Allow camera access to control your presentation."
    )

 st.markdown("""
### ✋ Open Palm
Show your open palm to move to the next slide.

### ☝️ Index Finger + Thumb Apart
Move to the previous slide.

### 🤏 Pinch
Draw on the presentation.

### ✌️ Two Fingers
Control the green pointer.

### 🤟 Three Fingers
Erase annotations.
""")



