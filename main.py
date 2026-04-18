import cv2
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import mediapipe as mp
from ultralytics import YOLO
from deepface import DeepFace
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image

# ---------------------------------
# CONFIG
# ---------------------------------
clean_folder = "cleaned_frames"
output_folder = "female1_output_improved"
os.makedirs(output_folder, exist_ok=True)
os.makedirs(os.path.join(output_folder, "resnet_outputs"), exist_ok=True)

CONF_THRESHOLD = 0.4
MAX_FRAMES = 100

# ---------------------------------
# LOAD MODELS
# ---------------------------------
print("Loading YOLO...")
yolo_model = YOLO("yolov8m.pt")

print("Loading MediaPipe Pose...")
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True)

print("Loading ResNet50...")
resnet = models.resnet50(pretrained=True)
resnet.eval()
# Remove final classification layer to get feature embeddings
resnet_feature_extractor = torch.nn.Sequential(*list(resnet.children())[:-1])
resnet_feature_extractor.eval()

resnet_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ImageNet class labels for top-k prediction
from torchvision.models import ResNet50_Weights
imagenet_labels = ResNet50_Weights.DEFAULT.meta["categories"]

# ---------------------------------
# METRICS
# ---------------------------------
total_frames = 0
female_frame_count = 0
total_female_detections = 0

clothing_counts = {"Professional": 0, "Casual": 0, "Traditional": 0, "Revealing": 0}
emotion_counts = {"neutral": 0, "happy": 0, "angry": 0, "fear": 0, "sad": 0}
posture_counts = {"Strong": 0, "Neutral": 0, "Passive": 0}

female_presence_wave = []
female_count_wave = []
emotion_wave = []
clothing_wave = []
posture_wave = []

# NEW: ResNet feature storage
resnet_feature_norms = []       # L2 norm of feature vector per female crop
resnet_top_predictions = []     # Top-1 ImageNet label per crop

emotion_map = {"neutral": 0, "happy": 1, "angry": 2, "fear": 3, "sad": 4}
clothing_map = {"Professional": 0, "Casual": 1, "Traditional": 2, "Revealing": 3}
posture_map = {"Strong": 0, "Neutral": 1, "Passive": 2}

# ---------------------------------
# RESNET INFERENCE FUNCTION
# ---------------------------------
def resnet_analyze(crop_bgr, frame_name, detect_idx):
    """
    Run ResNet50 on a cropped person image.
    Returns:
        feature_norm (float): L2 norm of 2048-d embedding
        top_label (str): Top-1 ImageNet class prediction
        top_probs (list): Top-5 (label, probability) tuples
    """
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(crop_rgb)
    input_tensor = resnet_transform(pil_img).unsqueeze(0)

    with torch.no_grad():
        # Full forward pass for classification
        logits = resnet(input_tensor)
        probs = torch.nn.functional.softmax(logits, dim=1)[0]

        # Feature embedding
        features = resnet_feature_extractor(input_tensor)
        features = features.squeeze()

    top5_probs, top5_idx = torch.topk(probs, 5)
    top5 = [(imagenet_labels[i], round(float(p) * 100, 2)) for i, p in zip(top5_idx, top5_probs)]
    top_label = top5[0][0]
    feature_norm = float(torch.norm(features).item())

    # Save ResNet output image with top-5 labels
    save_resnet_output_image(crop_bgr, top5, frame_name, detect_idx)

    return feature_norm, top_label, top5


def save_resnet_output_image(crop_bgr, top5, frame_name, detect_idx):
    """Save the cropped image annotated with ResNet top-5 predictions."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # Left: the cropped image
    axes[0].imshow(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Female Crop")
    axes[0].axis("off")

    # Right: bar chart of top-5 probabilities
    labels = [f"{l[:25]}..." if len(l) > 25 else l for l, _ in top5]
    probs = [p for _, p in top5]
    axes[1].barh(labels[::-1], probs[::-1], color='steelblue')
    axes[1].set_xlabel("Probability (%)")
    axes[1].set_title("ResNet50 Top-5 Predictions")
    axes[1].set_xlim(0, 100)

    plt.tight_layout()
    save_path = os.path.join(output_folder, "resnet_outputs", f"{frame_name}_det{detect_idx}.png")
    plt.savefig(save_path, dpi=80, bbox_inches='tight')
    plt.close()


# ---------------------------------
# CLOTHING & POSTURE CLASSIFIERS (unchanged)
# ---------------------------------
def classify_clothing(body_crop):
    hsv = cv2.cvtColor(body_crop, cv2.COLOR_BGR2HSV)
    avg_brightness = np.mean(hsv[:, :, 2])
    avg_saturation = np.mean(hsv[:, :, 1])
    lower_skin = np.array([0, 20, 70])
    upper_skin = np.array([20, 255, 255])
    skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)
    skin_ratio = np.sum(skin_mask > 0) / (body_crop.shape[0] * body_crop.shape[1])

    if skin_ratio > 0.35:
        return "Revealing"
    elif avg_saturation < 40 and avg_brightness < 120:
        return "Professional"
    elif avg_saturation > 100:
        return "Traditional"
    else:
        return "Casual"


def classify_posture(image):
    results = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    if not results.pose_landmarks:
        return None
    lm = results.pose_landmarks.landmark
    left_shoulder = lm[11]
    right_shoulder = lm[12]
    left_hip = lm[23]
    right_hip = lm[24]
    nose = lm[0]
    shoulder_width = abs(left_shoulder.x - right_shoulder.x)
    hip_width = abs(left_hip.x - right_hip.x)
    spine_alignment = abs(nose.x - (left_hip.x + right_hip.x) / 2)

    if shoulder_width > hip_width * 1.2 and spine_alignment < 0.05:
        return "Strong"
    elif spine_alignment < 0.1:
        return "Neutral"
    else:
        return "Passive"


print("Running Improved Analysis with ResNet...")

# ---------------------------------
# PROCESS FRAMES
# ---------------------------------
frame_files = sorted([f for f in os.listdir(clean_folder) if f.endswith(".jpg")])
frame_files = frame_files[:MAX_FRAMES]

for file in frame_files:
    total_frames += 1
    frame_has_female = False
    frame_female_count = 0
    frame_emotion = None
    frame_clothing = None
    frame_posture = None
    detect_idx = 0

    image = cv2.imread(os.path.join(clean_folder, file))
    if image is None:
        continue

    results = yolo_model(image)

    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label = yolo_model.names[cls_id]

            if label == "person" and conf > CONF_THRESHOLD:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                h, w, _ = image.shape
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                crop = image[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                try:
                    analysis = DeepFace.analyze(
                        crop,
                        actions=['gender', 'emotion'],
                        enforce_detection=False
                    )
                    gender = analysis[0]['dominant_gender']
                except:
                    continue

                if gender == "Woman":
                    total_female_detections += 1
                    frame_female_count += 1
                    frame_has_female = True

                    emotion = analysis[0]['dominant_emotion']
                    if emotion in emotion_counts:
                        emotion_counts[emotion] += 1
                        frame_emotion = emotion

                    clothing = classify_clothing(crop)
                    clothing_counts[clothing] += 1
                    frame_clothing = clothing

                    posture = classify_posture(crop)
                    if posture:
                        posture_counts[posture] += 1
                        frame_posture = posture

                    # ---- ResNet Analysis ----
                    frame_base = os.path.splitext(file)[0]
                    feat_norm, top_label, top5 = resnet_analyze(crop, frame_base, detect_idx)
                    resnet_feature_norms.append(feat_norm)
                    resnet_top_predictions.append(top_label)
                    detect_idx += 1

                    print(f"  [ResNet] {file} | Top: {top_label} ({top5[0][1]}%) | FeatureNorm: {round(feat_norm,2)}")
                    # -------------------------

                    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

    if frame_has_female:
        female_frame_count += 1

    female_presence_wave.append(1 if frame_has_female else 0)
    female_count_wave.append(frame_female_count)
    emotion_wave.append(emotion_map.get(frame_emotion, -1))
    clothing_wave.append(clothing_map.get(frame_clothing, -1))
    posture_wave.append(posture_map.get(frame_posture, -1))

    cv2.imwrite(os.path.join(output_folder, file), image)

# ---------------------------------
# FINAL METRICS
# ---------------------------------
screen_time_percentage = (female_frame_count / total_frames) * 100 if total_frames > 0 else 0
avg_per_frame = total_female_detections / total_frames if total_frames > 0 else 0

print("\nFINAL RESULTS")
print("Total Frames:", total_frames)
print("Frames with Female:", female_frame_count)
print("Total Female Appearances:", total_female_detections)
print("Screen Time %:", round(screen_time_percentage, 2))
print("Average per Frame:", round(avg_per_frame, 2))
print("\nClothing:", clothing_counts)
print("Emotion:", emotion_counts)
print("Posture:", posture_counts)

# ---------------------------------
# PLOTS (original)
# ---------------------------------
plt.figure(); plt.plot(female_presence_wave); plt.title("Female Presence Wave"); plt.show()
plt.figure(); plt.plot(female_count_wave); plt.title("Female Detection Count Wave"); plt.show()
plt.figure(); plt.plot(emotion_wave); plt.title("Emotion Trend Wave"); plt.show()
plt.figure(); plt.plot(clothing_wave); plt.title("Clothing Trend Wave"); plt.show()
plt.figure(); plt.plot(posture_wave); plt.title("Posture Trend Wave"); plt.show()
rolling_avg = np.convolve(female_presence_wave, np.ones(5) / 5, mode='valid')
plt.figure(); plt.plot(rolling_avg); plt.title("Smoothed Screen Presence Trend"); plt.show()

# ---------------------------------
# NEW: ResNet Summary Plots
# ---------------------------------
if resnet_feature_norms:
    # Plot 1: Feature norm trend across detections
    plt.figure(figsize=(10, 4))
    plt.plot(resnet_feature_norms, marker='o', color='purple')
    plt.title("ResNet50 Feature Norm per Female Detection")
    plt.xlabel("Detection Index")
    plt.ylabel("L2 Norm of 2048-d Embedding")
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, "resnet_feature_norm_trend.png"), dpi=100)
    plt.show()

    # Plot 2: Top-1 label frequency bar chart
    from collections import Counter
    label_counts = Counter(resnet_top_predictions)
    labels, counts = zip(*label_counts.most_common(10))
    plt.figure(figsize=(10, 5))
    plt.barh(list(labels)[::-1], list(counts)[::-1], color='teal')
    plt.title("ResNet50 Top-1 ImageNet Label Frequency (Female Crops)")
    plt.xlabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, "resnet_top_label_frequency.png"), dpi=100)
    plt.show()

print("\nResNet output images saved in:", os.path.join(output_folder, "resnet_outputs"))
print("Analysis Complete.")