# Step 1: Install OpenCV
!pip install opencv-python

# Step 2: Import libraries
import cv2
import matplotlib.pyplot as plt
from google.colab import files

# Step 3: Upload an image
uploaded = files.upload()

# Step 4: Get uploaded file name
image_path = list(uploaded.keys())[0]

# Step 5: Load Haar Cascades
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# Step 6: Read image
img = cv2.imread(image_path)

# Check if image loaded
if img is None:
    print("Error: Image not loaded")
else:
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Improve contrast (important)
    gray = cv2.equalizeHist(gray)

    # Step 7: Detect faces (correct parameters)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    print("Faces detected:", len(faces))

    # Step 8: Detect eyes inside faces
    for (x, y, w, h) in faces:
        # Draw rectangle on face
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)

        roi_gray = gray[y:y+h, x:x+w]
        roi_color = img[y:y+h, x:x+w]

        # Detect eyes (tuned parameters)
        eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=3)

        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (0, 255, 0), 2)

    # Step 9: Convert BGR → RGB for display
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Step 10: Show result
    plt.figure(figsize=(10, 10))
    plt.imshow(img_rgb)
    plt.axis('off')
    plt.title("Face and Eye Detection")
    plt.show()
