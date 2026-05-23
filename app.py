import os
import sys
import cv2
import torch
import numpy as np
from PIL import Image
from ultralytics import YOLO

import streamlit as st

import torchvision.transforms as transforms
from torchvision import models


def resource_path(relative_path):

    try:
        base_path = sys._MEIPASS

    except Exception:
        base_path = os.path.abspath(".")

    return os.path.join(base_path, relative_path)

# models so that it works with compatible files and is easily changeable
YOLO_MODEL_PATH = resource_path("yolo.pt")
RESNET_MODEL_PATH = resource_path("resnet.pth")

# conf values
yol_con = 0.25
res_con = 0.45

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

yol_class = [
    "face-mask",
    "glasses",
    "gloves",
    "helmet",
    "safety-vest",
    "shoes"
]

# Resntet was trained with background class for rejection
res_class = [
    "background",
    "face-mask",
    "glasses",
    "gloves",
    "helmet",
    "safety-vest",
    "shoes"
]


print("Loading YOLO model")
yolo_model = YOLO(YOLO_MODEL_PATH)
print("YOLO loaded")


print("Loading Resnet model")
resnet_model = models.resnet50(weights=None)
num_features = resnet_model.fc.in_features

resnet_model.fc = torch.nn.Linear(
    num_features,
    len(res_class)
)

resnet_model.load_state_dict(
    torch.load(
        RESNET_MODEL_PATH,
        map_location=DEVICE
    )
)

resnet_model.to(DEVICE)
resnet_model.eval()
print("Resnet loaded")


# For transformation
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# Resnet classifier

def classify_crop(crop_bgr):
    crop_rgb = cv2.cvtColor(
        crop_bgr,
        cv2.COLOR_BGR2RGB
    )
    pil_image = Image.fromarray(crop_rgb)
    tensor = transform(pil_image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        outputs = resnet_model(tensor)
        probs = torch.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, dim=1)
    pred_idx = pred.item()
    conf = conf.item()
    class_name = res_class[pred_idx]
    return class_name, conf


# Hybrid detevction
def hybrid_detect(frame):

    annotated = frame.copy()

    results = yolo_model.predict(
        source=frame,
        conf=yol_con,
        verbose=False
    )

    boxes = results[0].boxes

    if boxes is None:
        return annotated

    for box in boxes:

        xyxy = box.xyxy[0].cpu().numpy().astype(int)

        x1, y1, x2, y2 = xyxy

        # Safety bounds
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(frame.shape[1], x2)
        y2 = min(frame.shape[0], y2)

        if x2 <= x1 or y2 <= y1:
            continue

        pad = 10

        x1p = max(0, x1 - pad)
        y1p = max(0, y1 - pad)
        x2p = min(frame.shape[1], x2 + pad)
        y2p = min(frame.shape[0], y2 + pad)

        crop = frame[y1p:y2p, x1p:x2p]

        if crop.size == 0:
            continue

        # Resnet verifier

        resnet_label, vres_con = classify_crop(crop)

        # Reject false positives
        if resnet_label == "background":
            continue

        if vres_con < res_con:
            continue

        # Detection

        color = (0, 255, 0)

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        text = f"{resnet_label} {vres_con:.2f}"

        cv2.putText(
            annotated,
            text,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    return annotated


# For webcam

def start_webcam(camera_index):

    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():

        messagebox.showerror(
            "Error",
            f"Could not open camera {camera_index}"
        )

        return

    window_name = f"Hybrid PPE Detection - Camera {camera_index}"

    cv2.namedWindow(window_name)

    print(f"[INFO] Webcam started on camera {camera_index}")

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        annotated = hybrid_detect(frame)

        h, w = annotated.shape[:2]

        max_width = 1280
        max_height = 720

        scale = min(
            max_width / w,
            max_height / h
        )

        new_w = int(w * scale)
        new_h = int(h * scale)

        display = cv2.resize(
            annotated,
            (new_w, new_h)
        )


        cv2.putText(
            display,
            "Resnet+YOLOv8",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            3
        )

        cv2.imshow(window_name, display)

        key = cv2.waitKey(1) & 0xFF

        # ESC or Q
        if key == 27 or key == ord('q'):
            break

        # Window close button
        if cv2.getWindowProperty(
            window_name,
            cv2.WND_PROP_VISIBLE
        ) < 1:
            break

    cap.release()

    cv2.destroyAllWindows()

    print("[INFO] Webcam closed.")

# For images

def detect_image():

    image_path = filedialog.askopenfilename(
        filetypes=[
            ("Image Files", "*.jpg *.jpeg *.png")
        ]
    )

    if not image_path:
        return

    frame = cv2.imread(image_path)

    if frame is None:

        messagebox.showerror(
            "Error",
            "Failed to load image."
        )

        return

    annotated = hybrid_detect(frame)

    screen_width = 1280
    screen_height = 720

    h, w = annotated.shape[:2]

    scale = min(
        screen_width / w,
        screen_height / h,
        1.0
    )

    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(
        annotated,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    cv2.imshow(
        "Detection Result",
        resized
    )

    cv2.waitKey(0)

    cv2.destroyAllWindows()


# streamlit ui
st.set_page_config(
    page_title="Hybrid PPE Detection",
    layout="centered"
)

st.title("Hybrid PPE Detection")
st.write("YOLOv8s + ResNet50")


mode = st.radio(
    "Select Mode",
    ["Image Upload", "Camera Capture"]
)


# image

if mode == "Image Upload":

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file)

        frame = np.array(image)

        frame = cv2.cvtColor(
            frame,
            cv2.COLOR_RGB2BGR
        )

        with st.spinner("Running detection..."):

            annotated = hybrid_detect(frame)

        annotated_rgb = cv2.cvtColor(
            annotated,
            cv2.COLOR_BGR2RGB
        )

        st.image(
            annotated_rgb,
            caption="Detection Result",
            use_container_width=True
        )


# camera

elif mode == "Camera Capture":

    camera_image = st.camera_input(
        "Take a picture"
    )

    if camera_image is not None:

        image = Image.open(camera_image)

        frame = np.array(image)

        frame = cv2.cvtColor(
            frame,
            cv2.COLOR_RGB2BGR
        )

        with st.spinner("Running detection..."):

            annotated = hybrid_detect(frame)

        annotated_rgb = cv2.cvtColor(
            annotated,
            cv2.COLOR_BGR2RGB
        )

        st.image(
            annotated_rgb,
            caption="Detection Result",
            use_container_width=True
        )