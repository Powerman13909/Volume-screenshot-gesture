import cv2
import mediapipe as mp
import numpy as np
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
from comtypes import CLSCTX_ALL
from math import hypot
import mss

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Initialize volume control
try:
    devices = AudioUtilities.GetSpeakers()
    interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
    volume = interface.QueryInterface(IAudioEndpointVolume)
    volume_range = volume.GetVolumeRange()
    min_vol = volume_range[0]
    max_vol = volume_range[1]
except Exception as e:
    print(f"Error initializing Pycaw: {e}")
    exit()

# Initialize video capture
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Camera could not be accessed")
    exit()

# Initialize mss for screenshots
sct = mss.mss()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not capture frame")
        break

    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks and results.multi_handedness:
        for i, hand_landmarks in enumerate(results.multi_hand_landmarks):
            hand_label = results.multi_handedness[i].classification[0].label
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
            index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            middle_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]

            h, w, _ = frame.shape
            thumb_pos = (int(thumb_tip.x * w), int(thumb_tip.y * h))
            index_pos = (int(index_tip.x * w), int(index_tip.y * h))
            middle_pos = (int(middle_tip.x * w), int(middle_tip.y * h))

            cv2.circle(frame, thumb_pos, 10, (255, 0, 0), cv2.FILLED)
            cv2.circle(frame, index_pos, 10, (255, 0, 0), cv2.FILLED)
            cv2.circle(frame, middle_pos, 10, (255, 0, 0), cv2.FILLED)

            cv2.line(frame, thumb_pos, index_pos, (0, 255, 0), 3)
            cv2.line(frame, thumb_pos, middle_pos, (0, 255, 0), 3)

            distance_ti = hypot(index_pos[0] - thumb_pos[0], index_pos[1] - thumb_pos[1])
            distance_tm = hypot(middle_pos[0] - thumb_pos[0], middle_pos[1] - thumb_pos[1])

            if hand_label == "Right":
                # Adjust volume based on thumb and index finger distance
                vol = np.interp(distance_ti, [30, 300], [min_vol, max_vol])
                try:
                    volume.SetMasterVolumeLevel(vol, None)
                except Exception as e:
                    print(f"Error adjusting volume: {e}")

                # Volume bar visualization
                vol_bar = np.interp(distance_ti, [30, 300], [400, 150])
                cv2.rectangle(frame, (50, 150), (85, 400), (255, 0, 0), 2)
                cv2.rectangle(frame, (50, int(vol_bar)), (85, 400), (255, 0, 0), cv2.FILLED)
                cv2.putText(frame, f'Volume: {int(np.interp(distance_ti, [30, 300], [0, 100]))}%', 
                            (40, 450), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3)

                # Check for snapping gesture (thumb and middle finger)
                snap_distance = 30
                if distance_tm < snap_distance:
                    try:
                        screenshot = sct.shot(output="Screenshot.png")
                        print("Screenshot taken and saved as Screenshot.png")
                    except Exception as e:
                        print(f"Error taking screenshot: {e}")

    # Display the frame
    cv2.imshow("Hand Tracking", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
