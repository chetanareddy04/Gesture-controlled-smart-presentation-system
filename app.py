
import os
import time
import math
import threading
import subprocess
import shutil
from pathlib import Path

import cv2
import fitz
import numpy as np
import streamlit as st

from cvzone.HandTrackingModule import HandDetector
from streamlit_webrtc import webrtc_streamer, WebRtcMode


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Gesture-Controlled Smart Presentation System",
    layout="wide"
)


# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #f5f7fb;
    color: #202938;
}

.block-container {
    padding-top: 2rem;
}

h1, h2, h3, p, label {
    color: #202938;
}

/* Main title box */

.title-box {
    background: #172337;
    padding: 22px 28px;
    border-radius: 12px;
    margin-bottom: 18px;
    border: 1px solid #34445d;
}

.title-box h1 {
    color: #ffffff !important;
    font-size: 30px;
    font-weight: 700;
    margin: 0;
}

.title-box p {
    color: #d6e0ef !important;
    font-size: 15px;
    margin: 8px 0 0 0;
}

/* Section heading boxes */

.heading-box {
    background: #172337;
    padding: 12px 18px;
    border-radius: 9px;
    margin-top: 12px;
    margin-bottom: 16px;
    border: 1px solid #34445d;
}

.heading-box h3 {
    color: #ffffff !important;
    font-size: 19px;
    font-weight: 600;
    margin: 0;
}

/* Upload area */

[data-testid="stFileUploader"] {
    background-color: #ffffff;
    border-radius: 10px;
    padding: 10px;
    border: 1px solid #dce2eb;
}

/* Progress bar */

.stProgress > div > div > div > div {
    background-color: #2563eb;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# REUSABLE HEADING BOX
# --------------------------------------------------

def heading_box(title):

    st.markdown(
        f"""
        <div class="heading-box">
            <h3>{title}</h3>
        </div>
        """,
        unsafe_allow_html=True
    )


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
        self.action = "Waiting for gestures"

    def load_slides(self, slides):

        with self.lock:

            self.slides = slides
            self.annotations = []

            for slide in slides:

                height, width = slide.shape[:2]

                annotation = np.zeros(
                    (height, width, 3),
                    dtype=np.uint8
                )

                self.annotations.append(annotation)

            self.current_slide = 0
            self.pointer = None
            self.action = "Presentation loaded"

    def next_slide(self):

        with self.lock:

            if self.slides and self.current_slide < len(self.slides) - 1:
                self.current_slide += 1

            self.pointer = None
            self.action = "Next slide"

    def previous_slide(self):

        with self.lock:

            if self.slides and self.current_slide > 0:
                self.current_slide -= 1

            self.pointer = None
            self.action = "Previous slide"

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

            cv2.line(
                annotation,
                (x1, y1),
                (x2, y2),
                (0, 0, 255),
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

            cv2.circle(
                annotation,
                (x, y),
                35,
                (0, 0, 0),
                -1
            )

            self.action = "Erasing"

    def get_state(self):

        with self.lock:

            if not self.slides:
                return [], 0, [], None, self.action

            return (
                self.slides,
                self.current_slide,
                self.annotations,
                self.pointer,
                self.action
            )


# --------------------------------------------------
# POWERPOINT TO PDF CONVERSION USING LIBREOFFICE
# --------------------------------------------------

def powerpoint_to_pdf(file_path, output_folder):

    libreoffice = (
        shutil.which("libreoffice")
        or shutil.which("soffice")
    )

    if not libreoffice:

        raise RuntimeError(
            "LibreOffice is not installed on the server. "
            "Please check packages.txt."
        )

    file_name = os.path.splitext(
        os.path.basename(file_path)
    )[0]

    pdf_path = os.path.join(
        output_folder,
        file_name + ".pdf"
    )

    profile_path = os.path.join(
        output_folder,
        "libreoffice_profile"
    )

    command = [
        libreoffice,
        "--headless",
        "--nologo",
        "--nodefault",
        "--nofirststartwizard",
        f"-env:UserInstallation={Path(profile_path).as_uri()}",
        "--convert-to",
        "pdf",
        "--outdir",
        output_folder,
        os.path.abspath(file_path)
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=120
    )

    if result.returncode != 0:

        raise RuntimeError(
            f"PowerPoint conversion failed: {result.stderr}"
        )

    if not os.path.exists(pdf_path):

        raise RuntimeError(
            "PDF was not generated. "
            f"LibreOffice output: {result.stdout}"
        )

    return pdf_path


# --------------------------------------------------
# PDF TO SLIDE IMAGES
# --------------------------------------------------

def pdf_to_images(pdf_path):

    document = fitz.open(pdf_path)

    slides = []

    try:

        for page in document:

            pix = page.get_pixmap(
                matrix=fitz.Matrix(1.5, 1.5),
                alpha=False
            )

            image = np.frombuffer(
                pix.samples,
                dtype=np.uint8
            )

            image = image.reshape(
                pix.height,
                pix.width,
                3
            )

            image = cv2.cvtColor(
                image,
                cv2.COLOR_RGB2BGR
            )

            slides.append(image)

    finally:

        document.close()

    return slides


# --------------------------------------------------
# LOAD PRESENTATION FILE
# --------------------------------------------------

def process_presentation(uploaded_file):

    import tempfile

    with tempfile.TemporaryDirectory() as temp_folder:

        file_path = os.path.join(
            temp_folder,
            os.path.basename(uploaded_file.name)
        )

        with open(file_path, "wb") as file:
            file.write(uploaded_file.getbuffer())

        extension = os.path.splitext(
            uploaded_file.name
        )[1].lower()

        if extension == ".pdf":

            pdf_path = file_path

        elif extension in [".ppt", ".pptx"]:

            pdf_path = powerpoint_to_pdf(
                file_path,
                temp_folder
            )

        else:

            raise ValueError(
                "Please upload a PDF, PPT or PPTX file."
            )

        slides = pdf_to_images(pdf_path)

        if not slides:

            raise ValueError(
                "No slides were found in this presentation."
            )

        return slides


# --------------------------------------------------
# GESTURE PROCESSOR
# --------------------------------------------------

class GestureProcessor:

    def __init__(self, controller):

        self.controller = controller

        self.detector = HandDetector(
            detectionCon=0.75,
            maxHands=1
        )

        self.last_action_time = 0
        self.last_draw_point = None
        self.drawing_active = False

    def process(self, frame):

        frame = cv2.flip(frame, 1)

        hands, frame = self.detector.findHands(
            frame,
            draw=False
        )

        if hands:

            hand = hands[0]

            landmarks = hand["lmList"]

            fingers = self.detector.fingersUp(hand)

            finger_pose = fingers[1:]

            thumb = landmarks[4]
            index = landmarks[8]

            distance = math.hypot(
                thumb[0] - index[0],
                thumb[1] - index[1]
            )

            frame_height, frame_width = frame.shape[:2]

            pointer_x = index[0] / frame_width
            pointer_y = index[1] / frame_height

            current_time = time.time()

            # NEXT SLIDE: OPEN PALM

            if fingers == [1, 1, 1, 1, 1]:

                self.drawing_active = False
                self.last_draw_point = None

                if current_time - self.last_action_time > 0.9:

                    self.controller.next_slide()
                    self.last_action_time = current_time

            # POINTER: INDEX + MIDDLE

            elif finger_pose == [1, 1, 0, 0]:

                self.drawing_active = False
                self.last_draw_point = None

                self.controller.set_pointer(
                    pointer_x,
                    pointer_y
                )

            # ERASER: INDEX + MIDDLE + RING

            elif finger_pose == [1, 1, 1, 0]:

                self.drawing_active = False
                self.last_draw_point = None

                self.controller.erase_at(
                    (pointer_x, pointer_y)
                )

            # INDEX FINGER: PREVIOUS OR DRAW

            elif finger_pose == [1, 0, 0, 0]:

                self.controller.remove_pointer()

                # Previous slide

                if distance >= 40:

                    self.drawing_active = False
                    self.last_draw_point = None

                    if current_time - self.last_action_time > 0.9:

                        self.controller.previous_slide()
                        self.last_action_time = current_time

                # Drawing pinch

                elif distance < 25:

                    self.drawing_active = True

                    current_point = (
                        pointer_x,
                        pointer_y
                    )

                    if self.last_draw_point is not None:

                        self.controller.draw_segment(
                            self.last_draw_point,
                            current_point
                        )

                    self.last_draw_point = current_point

                else:

                    if self.drawing_active and distance < 40:

                        current_point = (
                            pointer_x,
                            pointer_y
                        )

                        if self.last_draw_point is not None:

                            self.controller.draw_segment(
                                self.last_draw_point,
                                current_point
                            )

                        self.last_draw_point = current_point

                    else:

                        self.last_draw_point = None

            else:

                self.drawing_active = False
                self.last_draw_point = None

                self.controller.remove_pointer()

            # HAND LANDMARKS

            for point in landmarks:

                cv2.circle(
                    frame,
                    (point[0], point[1]),
                    4,
                    (0, 180, 0),
                    -1
                )

        else:

            self.drawing_active = False
            self.last_draw_point = None

            self.controller.remove_pointer()

        return frame

    def recv(self, video_frame):

        frame = video_frame.to_ndarray(
            format="bgr24"
        )

        processed_frame = self.process(frame)

        from av import VideoFrame

        return VideoFrame.from_ndarray(
            processed_frame,
            format="bgr24"
        )


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "controller" not in st.session_state:

    st.session_state.controller = PresentationController()

controller = st.session_state.controller


# --------------------------------------------------
# MAIN TITLE BOX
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
# PRESENTATION UPLOAD
# --------------------------------------------------

heading_box("Upload Your Presentation")

uploaded_file = st.file_uploader(
    "Choose a PPT, PPTX or PDF file",
    type=["ppt", "pptx", "pdf"]
)

if uploaded_file is not None:

    file_id = (
        uploaded_file.name,
        uploaded_file.size
    )

    if st.session_state.get("loaded_file_id") != file_id:

        try:

            with st.spinner("Preparing your presentation..."):

                slides = process_presentation(
                    uploaded_file
                )

                controller.load_slides(slides)

                st.session_state.loaded_file_id = file_id

            st.success(
                f"Presentation loaded successfully! "
                f"{len(slides)} slides detected."
            )

        except Exception as error:

            st.error(
                f"Unable to load presentation: {error}"
            )


# --------------------------------------------------
# MAIN PRESENTATION AND WEBCAM AREA
# --------------------------------------------------

left_column, right_column = st.columns(
    [1.7, 1]
)


# --------------------------------------------------
# PRESENTATION VIEWER
# --------------------------------------------------

@st.fragment(run_every=0.5)
def presentation_viewer():

    slides, current_slide, annotations, pointer, action = (
        controller.get_state()
    )

    if not slides:

        st.info(
            "Upload a presentation to view your slides here."
        )

        return

    slide = slides[current_slide].copy()

    slide = cv2.add(
        slide,
        annotations[current_slide]
    )

    if pointer is not None:

        height, width = slide.shape[:2]

        px = int(pointer[0] * width)
        py = int(pointer[1] * height)

        cv2.circle(
            slide,
            (px, py),
            12,
            (0, 0, 255),
            -1
        )

    st.image(
        cv2.cvtColor(
            slide,
            cv2.COLOR_BGR2RGB
        ),
        use_container_width=True
    )

    st.caption(
        f"Slide {current_slide + 1} of {len(slides)}"
    )

    st.progress(
        (current_slide + 1) / len(slides)
    )

    st.caption(
        f"Current gesture action: {action}"
    )


with left_column:

    heading_box("Presentation Viewer")

    presentation_viewer()


# --------------------------------------------------
# WEBCAM
# --------------------------------------------------

with right_column:

    heading_box("Live Webcam")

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

    heading_box("🖐️ Gesture Guide")

    st.markdown("""
    - 🖐️ **Open palm:** Next slide
    - ☝️ **Index finger, thumb away:** Previous slide
    - ✌️ **Index + middle fingers:** Pointer
    - 🤏 **Pinch thumb and index:** Draw
    - 🤟 **Index + middle + ring:** Eraser
    """)

