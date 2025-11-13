import os
import cv2
import numpy as np
import mediapipe as mp
import pickle
from sklearn.preprocessing import LabelEncoder
import json
from tqdm import tqdm
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ISLLandmarkExtractor:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=True,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
    def extract_landmarks(self, image_path):
        """Extract hand landmarks from image"""
        try:
            image = cv2.imread(image_path)
            if image is None:
                logger.warning(f"Could not load image: {image_path}")
                return None
                
            # Convert BGR to RGB
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Process the image
            results = self.hands.process(rgb_image)
            
            # Initialize feature vector
            # 21 landmarks * 3 coordinates * 2 hands = 126 features
            # Plus hand presence flags = 128 features total
            features = np.zeros(128)
            
            if results.multi_hand_landmarks:
                hand_count = len(results.multi_hand_landmarks)
                
                # Set hand presence flags
                features[126] = 1 if hand_count >= 1 else 0  # Left/First hand present
                features[127] = 1 if hand_count >= 2 else 0  # Right/Second hand present
                
                for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                    if idx >= 2:  # Only process first 2 hands
                        break
                        
                    # Extract landmarks for this hand
                    hand_features = []
                    for landmark in hand_landmarks.landmark:
                        hand_features.extend([landmark.x, landmark.y, landmark.z])
                    
                    # Store in appropriate position (first 63 features for hand 1, next 63 for hand 2)
                    start_idx = idx * 63
                    end_idx = start_idx + 63
                    features[start_idx:end_idx] = hand_features
            
            return features
            
        except Exception as e:
            logger.error(f"Error processing {image_path}: {str(e)}")
            return None
    
    def normalize_landmarks(self, landmarks):
        """Normalize landmarks relative to wrist position"""
        if landmarks is None:
            return None
            
        normalized = landmarks.copy()
        
        # Normalize each hand separately
        for hand_idx in range(2):
            start_idx = hand_idx * 63
            end_idx = start_idx + 63
            
            if landmarks[126 + hand_idx] == 1:  # If hand is present
                hand_landmarks = landmarks[start_idx:end_idx].reshape(21, 3)
                
                if np.any(hand_landmarks):  # If landmarks exist
                    wrist = hand_landmarks[0]  # Wrist is landmark 0
                    
                    # Normalize relative to wrist
                    for i in range(21):
                        hand_landmarks[i] -= wrist
                    
                    # Scale normalization
                    max_dist = np.max(np.abs(hand_landmarks))
                    if max_dist > 0:
                        hand_landmarks /= max_dist
                    
                    normalized[start_idx:end_idx] = hand_landmarks.flatten()
        
        return normalized

def preprocess_dataset(data_dir, output_dir):
    """Preprocess the entire dataset"""
    extractor = ISLLandmarkExtractor()
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    X = []  # Features
    y = []  # Labels
    
    # Get all word folders
    word_folders = [f for f in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, f))]
    
    logger.info(f"Found {len(word_folders)} word categories")
    
    for word in tqdm(word_folders, desc="Processing words"):
        word_path = os.path.join(data_dir, word)
        
        # Get all images in the word folder
        image_files = [f for f in os.listdir(word_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        logger.info(f"Processing word '{word}' with {len(image_files)} images")
        
        for image_file in image_files:
            image_path = os.path.join(word_path, image_file)
            
            # Extract landmarks
            landmarks = extractor.extract_landmarks(image_path)
            
            if landmarks is not None:
                # Normalize landmarks
                normalized_landmarks = extractor.normalize_landmarks(landmarks)
                
                if normalized_landmarks is not None:
                    X.append(normalized_landmarks)
                    y.append(word)
    
    logger.info(f"Successfully processed {len(X)} samples")
    
    # Convert to numpy arrays
    X = np.array(X)
    y = np.array(y)
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # Save data
    data_dict = {
        'X': X,
        'y': y_encoded,
        'label_encoder': label_encoder,
        'feature_names': [f'landmark_{i}' for i in range(126)] + ['hand1_present', 'hand2_present']
    }
    
    with open(os.path.join(output_dir, 'processed_data.pkl'), 'wb') as f:
        pickle.dump(data_dict, f)
    
    # Save label mapping for reference
    label_mapping = {i: label for i, label in enumerate(label_encoder.classes_)}
    with open(os.path.join(output_dir, 'label_mapping.json'), 'w') as f:
        json.dump(label_mapping, f, indent=2)
    
    logger.info(f"Data saved to {output_dir}")
    logger.info(f"Dataset shape: {X.shape}")
    logger.info(f"Number of classes: {len(label_encoder.classes_)}")
    
    return X, y_encoded, label_encoder

if __name__ == "__main__":
    # Configuration
    DATA_DIR = r"E:\isl-yolo11\data\isl_csltr\ISL_CSLRT_Corpus\ISL_CSLRT_Corpus\Frames_Word_Level"
    OUTPUT_DIR = "processed_data"
    
    # Preprocess dataset
    X, y, label_encoder = preprocess_dataset(DATA_DIR, OUTPUT_DIR)
    
    print("Preprocessing completed successfully!")
    print(f"Total samples: {len(X)}")
    print(f"Feature dimension: {X.shape[1]}")
    print(f"Number of classes: {len(label_encoder.classes_)}")
    print(f"Classes: {list(label_encoder.classes_)}")