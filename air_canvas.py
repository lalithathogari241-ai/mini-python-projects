import cv2
import numpy as np
import mediapipe as mp

# Initialize mediapipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Canvas setup
paintWindow = np.zeros((480, 640, 3)) + 255  # White canvas

# Color points
colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 0, 0)]  # Blue, Green, Red, Black
colorIndex = 0

# Webcam
cap = cv2.VideoCapture(0)

# Previous point
prev_x, prev_y = None, None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Get index finger tip
            h, w, c = frame.shape
            index_finger = hand_landmarks.landmark[8]
            cx, cy = int(index_finger.x * w), int(index_finger.y * h)

            # Draw circle on fingertip
            cv2.circle(frame, (cx, cy), 8, colors[colorIndex], -1)

            # Draw line
            if prev_x is None:
                prev_x, prev_y = cx, cy

            cv2.line(frame, (prev_x, prev_y), (cx, cy), colors[colorIndex], 5)
            cv2.line(paintWindow, (prev_x, prev_y), (cx, cy), colors[colorIndex], 5)

            prev_x, prev_y = cx, cy
    else:
        prev_x, prev_y = None, None

    # Merge canvas and frame
    combined = cv2.addWeighted(frame, 0.5, paintWindow, 0.5, 0)

    cv2.imshow("Air Canvas", combined)

    key = cv2.waitKey(1) & 0xFF

    # Change colors
    if key == ord('b'):
        colorIndex = 0
    elif key == ord('g'):
        colorIndex = 1
    elif key == ord('r'):
        colorIndex = 2
    elif key == ord('k'):
        colorIndex = 3
    elif key == ord('c'):
        paintWindow[:] = 255  # Clear canvas
    elif key == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
