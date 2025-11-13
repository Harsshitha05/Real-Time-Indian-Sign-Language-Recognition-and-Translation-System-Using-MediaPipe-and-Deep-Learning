# preprocess_landmarks.py
import os
import cv2
import mediapipe as mp
import numpy as np
import pathlib
#from tqdm import tqdm
#import argparse

mp_hands = mp.solutions.hands

def extract_hand_landmarks_from_image(image_path, hands_detector, debug=False):
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands_detector.process(img_rgb)
    if not results.multi_hand_landmarks:
        return None
    
    hand_landmarks = results.multi_hand_landmarks[0]
    # Convert to normalized relative coordinates (x, y, z)
    coords = []
    h, w, _ = img.shape
    for lm in hand_landmarks.landmark:
        coords.append([lm.x, lm.y, lm.z])
    coords = np.array(coords).reshape(-1)  # 21*3 = 63 values
    # Optionally normalize translation/scale:
    # center by wrist (landmark 0) and scale by max distance
    wrist_x, wrist_y = hand_landmarks.landmark[0].x, hand_landmarks.landmark[0].y
    coords_xy = coords.reshape(-1, 3)[:, :2]
    coords_xy = coords_xy - np.array([wrist_x, wrist_y]) #Subtract wrist coordinates from every landmark’s x and y.
    #After this, wrist becomes the origin (0,0).
    max_val = np.max(np.abs(coords_xy))
    if max_val > 0:
        coords_xy = coords_xy / max_val
    # reconstruct vector with normalized xy and original z (scaled similarly)
    coords_z = coords.reshape(-1, 3)[:, 2]
    if max_val > 0:
        coords_z = coords_z / max_val
    final = np.concatenate([coords_xy.flatten(), coords_z.flatten()])
    return final

def collect_features_from_folder(folder_path, hands_detector):
    folder_path = pathlib.Path(folder_path)
    features = []
    labels = []
    # Each subfolder name is label (A,B,... or 1,2,...)
    for label_dir in sorted(folder_path.iterdir()):
        if not label_dir.is_dir():
            continue
        label = label_dir.name
        # iterate images inside label_dir
        image_files = list(label_dir.glob('*'))
        if len(image_files) == 0:
            continue
        for img_file in image_files:
            feat = extract_hand_landmarks_from_image(str(img_file), hands_detector)
            if feat is not None:
                features.append(feat)
                labels.append(label)
    return features, labels

def main(dataset_dirs):
    features_all = []
    labels_all = []
    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.5) as hands:
        for d in dataset_dirs:
            print("Processing:", d)
            feats, labs = collect_features_from_folder(d, hands)
            print(f"  found {len(feats)} usable frames in {d}")
            features_all.extend(feats)
            labels_all.extend(labs)
    features_all = np.array(features_all)
    labels_all = np.array(labels_all)
    print("Total frames with hand landmarks:", features_all.shape[0])
    # save
    np.save("data_features.npy", features_all)
    np.save("data_labels.npy", labels_all)
    print("Saved data_features.npy and data_labels.npy")

if __name__ == "__main__":
    # Replace these two with your exact dataset paths:
    dataset_dirs = [
        r"E:\isl-yolo11\data\Indian",
        r"E:\isl-yolo11\data\ISL_Dataset"
    ]
    main(dataset_dirs)
