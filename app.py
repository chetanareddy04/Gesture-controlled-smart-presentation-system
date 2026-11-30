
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
    page_icon="🖐️",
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

.stApp p, .stApp label {
    color: #1e293b;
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
        self.action = "Waiting for gesture"

    def load_slides(self, slides):

        with self.lock:
            self.slides = slides
            self.current_slide = 0
            self.pointer = None

            self.annotations = [
                np.zeros(
                    (slide.shape[0], slide.shape[1], 4),
                    dtype=np.uint8
                )
                for slide in slides
            ]

            self.action = "Presentation loaded"

    def next_slide(self):

        with self.lock:
            if self.slides:
                self.current_slide = min(
                    self.current_slide + 1,
                    len(self.slides) - 1
                )
                self.pointer = None
                self.action = "Next Slide"

    def previous_slide(self):

        with self.lock:
            if self.slides:
                self.current_slide = max(
                    self.current_slide - 1,
                    0
                )
                self.pointer = None
                self.action = "Previous Slide"

    def set_pointer(self, x, y):

        with self.lock:
            self.pointer = (x, y)
            self.action = "Pointer"

    def remove_pointer(self):

        with self.lock:
            self.pointer = None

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
                5
            )

            self.action = "Drawing"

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
                28,
                (0, 0, 0, 0),
                -1
            )

            self.action = "Erasing"

    def get_state(self):

        with self.lock:

            current_slide = self.current_slide
            total_slides = len(self.slides)

            if self.slides:

                slide = self.slides[current_slide].copy()
                annotation = self.annotations[current_slide].copy()

            else:
                slide = None
                annotation = None

            return (
                slide,
                annotation,
                current_slide,
                total_slides,
                self.pointer,
                self.action
            )


# --------------------------------------------------
# POWERPOINT TO PDF CONVERSION
# --------------------------------------------------

def powerpoint_to_pdf(file_path, output_folder):

    libreoffice = (
        shutil.which("libreoffice")
        or shutil.which("soffice")
    )

    if not libreoffice:
        raise RuntimeError(
            "LibreOffice is not installed. "
            "Please check packages.txt."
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

    if result.returncode != 0 or not os.path.exists(pdf_path):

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

            matrix = fitz.Matrix(2, 2)

            pix = page.get_pixmap(
                matrix=matrix,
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

            image = cv2.cvtColor(
                image,
                cv2.COLOR_RGB2BGR
            )

            slides.append(image.copy())

    finally:
        document.close()

    if not slides:
        raise RuntimeError(
            "No slides could be extracted from this presentation."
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

        extension = Path(uploaded_file.name).suffix.lower()

        if extension in [".ppt", ".pptx"]:

            pdf_path = powerpoint_to_pdf(
                file_path,
                temp_folder
            )

        elif extension == ".pdf":

            pdf_path = file_path

        else:
            raise ValueError(
                "Please upload a PPT, PPTX or PDF file."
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

        self.last_action_time = 0
        self.previous_draw_point = None
        self.drawing_active = False

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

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

        current_time = time.time()

        if hands:

            hand = hands[0]
            landmarks = hand["lmList"]

            # --------------------------------------
            # GREEN LANDMARK DOTS
            # --------------------------------------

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

            x = index[0] / width
            y = index[1] / height

            x = max(0, min(x, 1))
            y = max(0, min(y, 1))

            # --------------------------------------
            # NEXT SLIDE: OPEN PALM
            # --------------------------------------

            if fingers == [1, 1, 1, 1, 1]:

                self.previous_draw_point = None
                self.drawing_active = False

                if current_time - self.last_action_time > 0.9:

                    self.controller.next_slide()
                    self.last_action_time = current_time

            # --------------------------------------
            # POINTER: INDEX + MIDDLE
            # --------------------------------------

            elif finger_pose == [1, 1, 0, 0]:

                self.previous_draw_point = None
                self.drawing_active = False

                self.controller.set_pointer(x, y)

            # --------------------------------------
            # ERASER: INDEX + MIDDLE + RING
            # --------------------------------------

            elif finger_pose == [1, 1, 1, 0]:

                self.previous_draw_point = None
                self.drawing_active = False

                self.controller.erase_at((x, y))

            # --------------------------------------
            # INDEX FINGER ONLY
            # --------------------------------------

            elif finger_pose == [1, 0, 0, 0]:

                # PREVIOUS SLIDE
                if distance >= 40:

                    self.previous_draw_point = None
                    self.drawing_active = False

                    self.controller.remove_pointer()

                    if current_time - self.last_action_time > 0.9:

                        self.controller.previous_slide()
                        self.last_action_time = current_time

                # DRAWING: PINCH
                elif distance < 25:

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

                    if self.drawing_active:

                        if self.previous_draw_point is not None:

                            self.controller.draw_segment(
                                self.previous_draw_point,
                                (x, y)
                            )

                        self.previous_draw_point = (x, y)

                    else:

                        self.previous_draw_point = None

            else:

                self.previous_draw_point = None
                self.drawing_active = False

                self.controller.remove_pointer()

        else:

            self.previous_draw_point = None
            self.drawing_active = False

            self.controller.remove_pointer()

        return frame


# --------------------------------------------------
# PRESENTATION VIEWER
# --------------------------------------------------

@st.fragment(run_every=0.5)
def presentation_viewer(controller):

    (
        slide,
        annotation,
        current_slide,
        total_slides,
        pointer,
        action
    ) = controller.get_state()

    if slide is None:

        st.info(
            "Upload a presentation to view your slides here."
        )

        return

    # ------------------------------------------
    # APPLY TRANSPARENT DRAWING LAYER
    # ------------------------------------------

    if annotation is not None:

        alpha = (
            annotation[:, :, 3:4].astype(np.float32) / 255.0
        )

        slide_float = slide.astype(np.float32)

        annotation_float = annotation[:, :, :3].astype(
            np.float32
        )

        slide = (
            slide_float * (1 - alpha)
            + annotation_float * alpha
        ).astype(np.uint8)

    # ------------------------------------------
    # POINTER ON SLIDE
    # ------------------------------------------

    if pointer is not None:

        h, w = slide.shape[:2]

        px = int(pointer[0] * w)
        py = int(pointer[1] * h)

        cv2.circle(
            slide,
            (px, py),
            10,
            (0, 255, 0),
            -1
        )

    # ------------------------------------------
    # DISPLAY SLIDE IMAGE
    # ------------------------------------------

    rgb_slide = cv2.cvtColor(
        slide,
        cv2.COLOR_BGR2RGB
    )

    st.image(
        rgb_slide,
        channels="RGB",
        use_container_width=True
    )

    st.write(
        f"Slide {current_slide + 1} of {total_slides}"
    )

    st.progress(
        (current_slide + 1) / total_slides
    )

    st.caption(
        f"Current gesture: {action}"
    )


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "controller" not in st.session_state:
    st.session_state.controller = PresentationController()

if "loaded_file_id" not in st.session_state:
    st.session_state.loaded_file_id = None

controller = st.session_state.controller


# --------------------------------------------------
# UPLOAD PRESENTATION
# --------------------------------------------------

heading_box("📂 Upload Your Presentation")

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

    heading_box("📽️ Presentation Viewer")

    presentation_viewer(controller)


with right_column:

    heading_box("📷 Live Webcam")

    webrtc_streamer(
        key="gesture-presentation-camera",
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

    heading_box("🖐️ Gesture Guide")

    st.markdown("""
    **✋ Open Palm**

    Show all five fingers to move to the next slide.

    **☝️ Index Finger + Thumb Apart**

    Move to the previous slide.

    **🤏 Pinch**

    Bring your index finger and thumb together to draw.

    **✌️ Index + Middle Finger**

    Move your index finger to control the pointer.

    **🤟 Index + Middle + Ring Finger**

    Move your hand to erase annotations.
    """)
