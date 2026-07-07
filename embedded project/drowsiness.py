
import cv2
import serial
import time
from collections import deque
from statistics import mean

# =========================
# CONFIG
# =========================
COM_PORT = 'COM3'
BAUD_RATE = 115200

BRIGHTNESS_NIGHT = 60

# Eye detection smoothing / thresholds
EYE_HISTORY_LEN = 15
EYE_CLOSED_RATIO = 0.6  # fraction of recent frames with eyes closed to trigger
EYE_ASPECT_THRESHOLD = 0.25  # eh/ew ratio below which an eye is likely closed

HEAD_DOWN_SECONDS = 1.5
HEAD_DOWN_RATIO = 0.55
HEIGHT_RATIO_DROP = 0.75  # drop in face box height indicating head tilt/down
HEIGHT_HISTORY_LEN = 10

IR_FRAMES_LIMIT = 2

# =========================
# SERIAL
# =========================
try:
    ser = serial.Serial(COM_PORT, BAUD_RATE, timeout=1)
    time.sleep(2)
    print("ESP32 Connected")
except:
    print("ESP32 not connected")
    ser = None

# =========================
# CAMERA
# =========================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Camera not detected")
    exit()

print("Camera started")

# =========================
# CASCADES
# =========================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_eye.xml')

# =========================
# STATE
# =========================
eye_closed_frames = 0
ir_detected_frames = 0
head_down_since = None
prev_h = None
buzzer_on = False

# Temporal buffers for smoothing
eye_history = deque(maxlen=EYE_HISTORY_LEN)  # 1=open, 0=closed
face_y_history = deque(maxlen=30)
height_history = deque(maxlen=HEIGHT_HISTORY_LEN)

# =========================
# FUNCTIONS
# =========================
def send_buzzer(state):
    global buzzer_on
    if ser and state != buzzer_on:
        ser.write(b'1' if state else b'0')
        buzzer_on = state

def read_ir():
    if ser and ser.in_waiting:
        try:
            return ser.readline().decode(errors='ignore').strip()
        except:
            return ""
    return ""

# =========================
# MAIN LOOP
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        continue

    frame_h, frame_w = frame.shape[:2]

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_eq = cv2.equalizeHist(gray)

    brightness = gray.mean()
    is_night = brightness < BRIGHTNESS_NIGHT

    ir_status = read_ir()
    now = time.time()

    drowsy = False

    # =========================
    # NIGHT MODE
    # =========================
    if is_night:

        eye_closed_frames = 0
        head_down_since = None

        if ir_status == "IR_DETECTED":
            ir_detected_frames += 1
        else:
            ir_detected_frames = 0

        if ir_detected_frames > IR_FRAMES_LIMIT:
            drowsy = True

        cv2.putText(frame, "NIGHT MODE", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 150, 0), 2)

    # =========================
    # DAY MODE
    # =========================
    else:
        ir_detected_frames = 0

        faces = face_cascade.detectMultiScale(gray_eq, 1.1, 5)

        if len(faces) > 0:

            faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)
            x, y, w, h = faces[0]

            # 🔥 ENLARGE FACE BOX
            margin = 20
            x = max(0, x - margin)
            y = max(0, y - margin)
            w = min(frame_w - x, w + 2 * margin)
            h = min(frame_h - y, h + 2 * margin)

            face_cx = x + w // 2
            face_cy = y + h // 2

            # 🔲 FACE BOX
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 3)
            cv2.putText(frame, "FACE", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

            # 🎯 FACE CENTER (for debugging)
            cv2.circle(frame, (face_cx, face_cy), 5, (0,0,255), -1)

            # ===== EYE DETECTION =====
            roi_gray = gray_eq[y:y+int(h*0.6), x:x+w]

            eyes = eye_cascade.detectMultiScale(
                roi_gray,
                scaleFactor=1.1,
                minNeighbors=8,
                minSize=(20,20)
            )

            # draw detected eyes and compute simple aspect (eh/ew)
            any_eye_open_aspect = False
            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(frame,
                              (x+ex, y+ey),
                              (x+ex+ew, y+ey+eh),
                              (255,200,0), 3)
                cv2.putText(frame, "EYE",
                            (x+ex, y+ey-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                            (255,200,0), 1)

                # aspect ratio: height / width
                try:
                    aspect = eh / float(ew)
                except Exception:
                    aspect = 1.0

                if aspect > EYE_ASPECT_THRESHOLD:
                    any_eye_open_aspect = True

            # if cascade finds eyes and aspect suggests open, treat as open
            eyes_open = any_eye_open_aspect if len(eyes) > 0 else False

            # update eye history (1=open, 0=closed)
            eye_history.append(1 if eyes_open else 0)
            closed_ratio = 1.0 - (mean(eye_history) if len(eye_history) > 0 else 0)

            # mark drowsy if a large fraction of recent frames show eyes closed
            if len(eye_history) >= EYE_HISTORY_LEN and closed_ratio >= EYE_CLOSED_RATIO:
                drowsy = True

            # ===== HEAD DETECTION (smoothed)
            face_y_history.append(face_cy / frame_h)
            height_history.append(h)

            avg_face_y = mean(face_y_history) if len(face_y_history) > 0 else (face_cy / frame_h)
            pos_down = avg_face_y > HEAD_DOWN_RATIO

            mean_height = mean(height_history) if len(height_history) > 0 else h
            height_ratio = h / float(mean_height) if mean_height > 0 else 1.0
            angle_down = height_ratio < HEIGHT_RATIO_DROP

            head_is_down = pos_down or angle_down

            if head_is_down:
                if head_down_since is None:
                    head_down_since = now

                elapsed = now - head_down_since
                if elapsed >= HEAD_DOWN_SECONDS:
                    drowsy = True
            else:
                head_down_since = None

            # ===== DEBUG TEXT =====
            cv2.putText(frame, "DAY MODE", (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

            cv2.putText(frame, f"ClosedRatio: {closed_ratio:.2f}",
                        (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)

            cv2.putText(frame, f"Avg Face Y: {avg_face_y:.2f}",
                        (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

            cv2.putText(frame, f"HeightRatio: {height_ratio:.2f}",
                        (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

    # =========================
    # BUZZER CONTROL
    # =========================
    send_buzzer(drowsy)

    if drowsy:
        cv2.putText(frame, "DROWSY ALERT", (50, 200),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)

    cv2.imshow("Driver Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

# =========================
# CLEANUP
# =========================
cap.release()
cv2.destroyAllWindows()

if ser:
    ser.close()