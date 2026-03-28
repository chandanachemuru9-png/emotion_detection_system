import cv2
from fer import FER
import matplotlib.pyplot as plt

# Initialize the emotion detector
detector = FER(mtcnn=True)

# ── Option A: Detect from IMAGE ──
def detect_from_image(image_path):
    image = cv2.imread(image_path)
    result = detector.detect_emotions(image)
    
    if not result:
        print("No face detected.")
        return
    
    emotions = result[0]["emotions"]
    dominant = max(emotions, key=emotions.get)
    
    print(f"Emotions detected: {emotions}")
    print(f"Dominant Emotion: {dominant.upper()}")
    
    # Draw on image
    x, y, w, h = result[0]["box"]
    cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)
    cv2.putText(image, dominant.upper(), (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    plt.imshow(image_rgb)
    plt.axis('off')
    plt.title(f"Emotion: {dominant.upper()}")
    plt.show()

# ── Option B: Detect from WEBCAM (real-time) ──
def detect_from_webcam():
    cap = cv2.VideoCapture(0)
    print("Press 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        result = detector.detect_emotions(frame)
        
        for face in result:
            x, y, w, h = face["box"]
            emotions = face["emotions"]
            dominant = max(emotions, key=emotions.get)
            
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, dominant.upper(), (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        cv2.imshow("Emotion Detector", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

# ── RUN ──
# For image: detect_from_image("your_image.jpg")
# For webcam:
detect_from_webcam()