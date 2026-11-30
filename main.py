

import cv2
import os
import time
import numpy as np
from cvzone.HandTrackingModule import HandDetector


# =====================================================
# 1. SETTINGS
# =====================================================

folder_path = "Presentation"

window_width = 1400
window_height = 800

slide_width = 1000
slide_height = 650

camera_width = 360
camera_height = 270

navigation_hold_time = 0.7
navigation_cooldown = 1.5

draw_threshold = 25
draw_release_threshold = 40
draw_hold_time = 0.25

erase_radius = 45


# =====================================================
# 2. LOAD PRESENTATION IMAGES
# =====================================================

if not os.path.exists(folder_path):
    raise FileNotFoundError("Presentation folder not found!")

image_files = []

for file in os.listdir(folder_path):
    if file.lower().endswith((".png", ".jpg", ".jpeg")):
        image_files.append(file)

image_files.sort()

slides = []

for file in image_files:
    image_path = os.path.join(folder_path, file)
    image = cv2.imread(image_path)

    if image is not None:
        slides.append(image)

if not slides:
    raise ValueError("No presentation images found in Presentation folder!")

print("Total slides loaded:", len(slides))


# =====================================================
# 3. INITIALIZE DETECTOR AND CAMERA
# =====================================================

detector = HandDetector(
    detectionCon=0.7,
    maxHands=1
)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Webcam could not be opened!")


# =====================================================
# 4. DRAW HAND LANDMARKS WITHOUT LABELS
# =====================================================

hand_connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


def draw_hand_without_label(frame, lm_list):

    # Draw connections
    for start, end in hand_connections:

        point1 = tuple(map(int, lm_list[start][:2]))
        point2 = tuple(map(int, lm_list[end][:2]))

        cv2.line(
            frame,
            point1,
            point2,
            (255, 255, 255),
            2
        )

    # Draw landmark points
    for landmark in lm_list:

        point = tuple(map(int, landmark[:2]))

        cv2.circle(
            frame,
            point,
            4,
            (0, 255, 0),
            -1
        )


# =====================================================
# 5. PRESENTATION VARIABLES
# =====================================================

current_slide = 0

annotation_layers = []

for slide in slides:
    annotation_layers.append(
        np.zeros(
            (slide_height, slide_width, 3),
            dtype=np.uint8
        )
    )


# =====================================================
# 6. GESTURE VARIABLES
# =====================================================

previous_point = None

pinch_start_time = None
drawing_active = False

navigation_gesture = None
navigation_start_time = None
navigation_done = False
last_navigation_time = 0

gesture_status = "No Gesture"


# =====================================================
# 7. SLIDE RESIZING FUNCTION
# =====================================================

def get_slide_canvas(image):

    h, w = image.shape[:2]

    scale = min(
        slide_width / w,
        slide_height / h
    )

    new_width = int(w * scale)
    new_height = int(h * scale)

    resized = cv2.resize(
        image,
        (new_width, new_height)
    )

    canvas = np.zeros(
        (slide_height, slide_width, 3),
        dtype=np.uint8
    )

    x_offset = (slide_width - new_width) // 2
    y_offset = (slide_height - new_height) // 2

    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized

    return canvas


# =====================================================
# 8. MAIN LOOP
# =====================================================

while True:

    success, frame = cap.read()

    if not success:
        print("Unable to read webcam frame.")
        break

    frame = cv2.flip(frame, 1)

    frame_height, frame_width = frame.shape[:2]

    current_time = time.time()

    # Detect hands without CVZone's automatic labels
    hands, frame = detector.findHands(frame, draw=False)

    # Draw our own hand landmarks without labels
    if hands:
        for detected_hand in hands:
            draw_hand_without_label(
                frame,
                detected_hand["lmList"]
            )

    gesture_status = "No Gesture"

    current_point = None
    slide_x = 0
    slide_y = 0

    # =================================================
    # 9. HAND DETECTION
    # =================================================

    if hands:

        hand = hands[0]

        lm_list = hand["lmList"]

        fingers = detector.fingersUp(hand)

        thumb_tip = lm_list[4]
        index_tip = lm_list[8]

        distance = np.linalg.norm(
            np.array(thumb_tip[:2]) -
            np.array(index_tip[:2])
        )

        slide_x = int(
            index_tip[0] / frame_width * slide_width
        )

        slide_y = int(
            index_tip[1] / frame_height * slide_height
        )

        slide_x = max(0, min(slide_width - 1, slide_x))
        slide_y = max(0, min(slide_height - 1, slide_y))

        current_point = (slide_x, slide_y)

        finger_pose = fingers[1:]

        # =================================================
        # 10. DRAWING - THUMB AND INDEX PINCH
        # =================================================

        drawing_pose = finger_pose == [1, 0, 0, 0]

        if drawing_pose and distance < draw_threshold:

            if pinch_start_time is None:
                pinch_start_time = current_time

            navigation_gesture = None
            navigation_start_time = None
            navigation_done = False

            if current_time - pinch_start_time >= draw_hold_time:

                gesture_status = "Drawing"
                drawing_active = True

                if previous_point is not None:

                    cv2.line(
                        annotation_layers[current_slide],
                        previous_point,
                        current_point,
                        (0, 0, 255),
                        5
                    )

                previous_point = current_point

            else:

                gesture_status = "Hold Pinch"

        elif (
            drawing_active
            and drawing_pose
            and distance < draw_release_threshold
        ):

            gesture_status = "Drawing"

            if previous_point is not None:

                cv2.line(
                    annotation_layers[current_slide],
                    previous_point,
                    current_point,
                    (0, 0, 255),
                    5
                )

            previous_point = current_point

        else:

            pinch_start_time = None
            drawing_active = False
            previous_point = None

            # =================================================
            # 11. ERASER
            # =================================================

            if finger_pose == [1, 1, 1, 0]:

                gesture_status = "Erasing"

                cv2.circle(
                    annotation_layers[current_slide],
                    current_point,
                    erase_radius,
                    (0, 0, 0),
                    -1
                )

                navigation_gesture = None
                navigation_start_time = None
                navigation_done = False

            # =================================================
            # 12. POINTER
            # =================================================

            elif finger_pose == [1, 1, 0, 0]:

                gesture_status = "Pointer"

                navigation_gesture = None
                navigation_start_time = None
                navigation_done = False

            # =================================================
            # 13. NEXT SLIDE
            # =================================================

            elif fingers == [1, 1, 1, 1, 1]:

                gesture_status = "Next Slide"

                if navigation_gesture != "next":

                    navigation_gesture = "next"
                    navigation_start_time = current_time
                    navigation_done = False

                elif (
                    not navigation_done
                    and current_time - navigation_start_time >= navigation_hold_time
                    and current_time - last_navigation_time >= navigation_cooldown
                ):

                    if current_slide < len(slides) - 1:

                        current_slide += 1
                        print("Next slide:", current_slide + 1)

                    last_navigation_time = current_time
                    navigation_done = True

            # =================================================
            # 14. PREVIOUS SLIDE
            # =================================================

            elif drawing_pose and distance >= draw_release_threshold:

                gesture_status = "Previous Slide"

                if navigation_gesture != "previous":

                    navigation_gesture = "previous"
                    navigation_start_time = current_time
                    navigation_done = False

                elif (
                    not navigation_done
                    and current_time - navigation_start_time >= navigation_hold_time
                    and current_time - last_navigation_time >= navigation_cooldown
                ):

                    if current_slide > 0:

                        current_slide -= 1
                        print("Previous slide:", current_slide + 1)

                    last_navigation_time = current_time
                    navigation_done = True

            else:

                gesture_status = "No Gesture"

                navigation_gesture = None
                navigation_start_time = None
                navigation_done = False

    else:

        previous_point = None
        pinch_start_time = None
        drawing_active = False

        navigation_gesture = None
        navigation_start_time = None
        navigation_done = False

    # =================================================
    # 15. PREPARE PRESENTATION
    # =================================================

    slide_canvas = get_slide_canvas(
        slides[current_slide]
    )

    slide_canvas = cv2.add(
        slide_canvas,
        annotation_layers[current_slide]
    )

    output = np.zeros(
        (window_height, window_width, 3),
        dtype=np.uint8
    )

    output[70:720, 0:1000] = slide_canvas

    # =================================================
    # 16. POINTER DISPLAY
    # =================================================

    if hands and gesture_status == "Pointer":

        cv2.circle(
            output,
            (slide_x, slide_y + 70),
            12,
            (255, 0, 255),
            -1
        )

    # =================================================
    # 17. DRAWING CURSOR
    # =================================================

    if hands and gesture_status in ["Drawing", "Hold Pinch"]:

        cv2.circle(
            output,
            (slide_x, slide_y + 70),
            8,
            (0, 0, 255),
            -1
        )

    # =================================================
    # 18. ERASER CURSOR
    # =================================================

    if hands and gesture_status == "Erasing":

        cv2.circle(
            output,
            (slide_x, slide_y + 70),
            erase_radius,
            (255, 255, 255),
            2
        )

    # =================================================
    # 19. RIGHT SIDE PANEL
    # =================================================

    panel_x = 1020

    cv2.putText(
        output,
        "SMART PRESENTATION",
        (panel_x, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    camera_preview = cv2.resize(
        frame,
        (camera_width, camera_height)
    )

    output[
        120:390,
        panel_x:panel_x + camera_width
    ] = camera_preview

    cv2.putText(
        output,
        "CURRENT ACTION",
        (panel_x, 435),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (180, 180, 180),
        1
    )

    cv2.putText(
        output,
        gesture_status,
        (panel_x, 475),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2
    )

    instructions = [
        "GESTURE CONTROLS",
        "Open Palm       : Next Slide",
        "Index Finger    : Previous Slide",
        "Index + Middle  : Pointer",
        "Thumb + Index   : Draw",
        "3 Fingers       : Eraser",
        "",
        "KEYBOARD CONTROLS",
        "C : Clear Annotations",
        "Q : Quit"
    ]

    y_position = 530

    for instruction in instructions:

        cv2.putText(
            output,
            instruction,
            (panel_x, y_position),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (255, 255, 255),
            1
        )

        y_position += 25

    cv2.putText(
        output,
        f"Slide {current_slide + 1} / {len(slides)}",
        (30, 760),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # =================================================
    # 20. DISPLAY WINDOW
    # =================================================

    cv2.imshow(
        "Gesture Controlled Smart Presentation",
        output
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    elif key == ord("c"):

        annotation_layers[current_slide] = np.zeros(
            (slide_height, slide_width, 3),
            dtype=np.uint8
        )

        previous_point = None

        print("Annotations cleared!")


# =====================================================
# 21. RELEASE RESOURCES
# =====================================================

cap.release()
cv2.destroyAllWindows()

print("Presentation closed successfully!")
