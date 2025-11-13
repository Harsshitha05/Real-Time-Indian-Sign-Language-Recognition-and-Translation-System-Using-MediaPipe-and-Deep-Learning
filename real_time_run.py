import cv2
import numpy as np
import mediapipe as mp
import joblib
import json
import time
from collections import deque
import warnings
warnings.filterwarnings('ignore')

# For translation
from deep_translator import GoogleTranslator
from PIL import Image, ImageFont, ImageDraw

# -----------------------------
# Grammar correction using T5
# -----------------------------
from transformers import T5Tokenizer, T5ForConditionalGeneration
import torch

# -----------------------------
# Text-to-Speech using gTTS (Fixed for Windows)
# -----------------------------
from gtts import gTTS
import os
import tempfile
import playsound

def speak_text(text, lang="en"):
    try:
        tts = gTTS(text=text, lang=lang)
        # Save to a temp file manually
        temp_file = os.path.join(tempfile.gettempdir(), "temp_speech.mp3")
        tts.save(temp_file)
        playsound.playsound(temp_file)
        os.remove(temp_file)  # delete after playing
    except Exception as e:
        print(f"Speech error: {e}")


# -----------------------------
# Load T5 Grammar Model
# -----------------------------
try:
    tokenizer = T5Tokenizer.from_pretrained("vennify/t5-base-grammar-correction")
    model = T5ForConditionalGeneration.from_pretrained("vennify/t5-base-grammar-correction")
except Exception as e:
    print(f"Error loading T5 model: {e}")
    exit(1)

def correct_grammar(sentence):
    if not sentence.strip():
        return ""
    input_text = "correct grammar: " + sentence
    input_ids = tokenizer.encode(input_text, return_tensors="pt")
    
    outputs = model.generate(
        input_ids,
        max_length=len(input_ids[0])+10,
        num_beams=4,
        early_stopping=True,
        no_repeat_ngram_size=2
    )
    corrected = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    corrected_words = corrected.split()
    input_words = sentence.split()
    if len(corrected_words) > len(input_words)+1:
        corrected = ' '.join(corrected_words[:len(input_words)+1])
    
    return corrected

# -----------------------------
# Translation
# -----------------------------
def translate_text(text, target_lang):
    if not text or text.strip() == "" or target_lang == "en":
        return text
    try:
        lang_map = {"hi": "hi", "fr": "fr", "de": "de", "es": "es", "it": "it", "ta": "ta", "kn": "kn", "te": "te"}
        translator = GoogleTranslator(source='en', target=lang_map.get(target_lang, 'en'))
        return translator.translate(text)
    except Exception as e:
        print(f"Translation error: {e}")
        return text

def translate_text_terminal(text, lang="hi"):
    try:
        return GoogleTranslator(source="en", target=lang).translate(text)
    except Exception as e:
        return f"❌ Translation failed: {e}"

# -----------------------------
# Unicode text rendering
# -----------------------------
FONT_PATH = "C:/Windows/Fonts/Arial.ttf"

def draw_text_cv2(img, text, pos, font_path=FONT_PATH, font_size=28, color=(0,255,255)):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype(font_path, font_size)
    except:
        try:
            font = ImageFont.truetype("C:/Windows/Fonts/Nirmala.ttf", font_size)
        except:
            font = ImageFont.load_default()
    draw.text(pos, text, font=font, fill=color)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

# -----------------------------
# Load ISL Models
# -----------------------------
try:
    word_model = joblib.load("model_words.pkl")
    word_scaler = joblib.load("scaler_words.pkl")
    word_le = joblib.load("label_encoder_words.pkl")
    with open("model_info_words.json", 'r') as f:
        model_info = json.load(f)
    print("✓ Word-level model loaded successfully")
except Exception as e:
    print(f"✗ Error loading word model: {e}")
    raise SystemExit(1)

try:
    from tensorflow.keras.models import load_model
    char_model = load_model("models/model_best.keras")
    char_le = joblib.load("models/label_encoder.joblib")
    char_scaler = joblib.load("models/scaler.joblib")
    print("✓ Character-level model loaded successfully")
except Exception as e:
    print(f"✗ Error loading char model: {e}")
    raise SystemExit(1)

# -----------------------------
# MediaPipe Setup
# -----------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.6, min_tracking_confidence=0.6)
mp_draw = mp.solutions.drawing_utils

# -----------------------------
# Prediction smoothing
# -----------------------------
SMOOTHING_WINDOW = 7
pred_queue = deque(maxlen=SMOOTHING_WINDOW)
word_buffer = deque(maxlen=10)
confidence_threshold = 0.6
confirmation_count = 3

# -----------------------------
# Landmark extraction functions
# -----------------------------
def extract_landmarks_word(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)
    features = np.zeros(128)
    if results.multi_hand_landmarks:
        count = len(results.multi_hand_landmarks)
        features[126] = 1 if count >= 1 else 0
        features[127] = 1 if count >= 2 else 0
        for idx, lm_set in enumerate(results.multi_hand_landmarks):
            if idx >= 2: break
            lm_list = []
            for lm in lm_set.landmark:
                lm_list.extend([lm.x, lm.y, lm.z])
            features[idx*63:(idx+1)*63] = lm_list
    return features, results

def normalize_landmarks_word(features):
    norm = features.copy()
    for i in range(2):
        start = i*63
        end = start + 63
        if features[126+i] == 1:
            hand_lm = features[start:end].reshape(21,3)
            wrist = hand_lm[0]
            hand_lm -= wrist
            max_val = np.max(np.abs(hand_lm))
            if max_val > 0:
                hand_lm /= max_val
            norm[start:end] = hand_lm.flatten()
    return norm

def extract_landmarks_char(frame):
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)
    if not results.multi_hand_landmarks:
        return []
    hand_features = []
    for hand_landmarks in results.multi_hand_landmarks:
        coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark]).reshape(-1)
        coords_xy = coords.reshape(-1,3)[:, :2]
        wrist_x, wrist_y = hand_landmarks.landmark[0].x, hand_landmarks.landmark[0].y
        coords_xy -= np.array([wrist_x, wrist_y])
        max_val = np.max(np.abs(coords_xy))
        if max_val > 0: coords_xy /= max_val
        coords_z = coords.reshape(-1,3)[:, 2]
        if max_val > 0: coords_z /= max_val
        final = np.concatenate([coords_xy.flatten(), coords_z.flatten()])
        hand_features.append((final, hand_landmarks))
    return hand_features

# -----------------------------
# Main Loop
# -----------------------------
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("✗ Could not open camera.")
        return

    mode = "word"
    current_language = "en"
    confirmed_words = []
    pending_word = ""
    current_letter = ""
    char_buffer = ""
    raw_sentence = ""
    corrected_sentence = ""
    translated_sentence = ""
    prev_time = time.time()

    print("\nPress 'm' to toggle mode, SPACE to confirm, ENTER to finalize, 'q' to quit.")

    lang_map_speech = {
        "en":"en","hi":"hi","ta":"ta","te":"te","kn":"kn",
        "fr":"fr","de":"de","es":"es","it":"it"
    }

    while True:
        ret, frame = cap.read()
        if not ret or frame is None: break
        frame = cv2.flip(frame, 1)
        current_time = time.time()

        # Word Mode
        if mode == "word":
            features, results = extract_landmarks_word(frame)
            normalized = normalize_landmarks_word(features)
            if normalized[126] == 1 or normalized[127] == 1:
                try:
                    X_input = word_scaler.transform(normalized.reshape(1,-1))
                    pred_idx = word_model.predict(X_input)[0]
                except: pred_idx = None
                if pred_idx is not None:
                    pred_conf = np.max(word_model.predict_proba(X_input)) if hasattr(word_model, "predict_proba") else 0.8
                    pred_word = word_le.inverse_transform([pred_idx])[0]
                    word_buffer.append((pred_word, pred_conf))
                    preds = [p[0] for p in word_buffer]
                    confs = [p[1] for p in word_buffer if p[0] == pred_word]
                    if (preds.count(pred_word) >= confirmation_count and len(confs)>0 and np.mean(confs)>=confidence_threshold):
                        pending_word = pred_word
            if results.multi_hand_landmarks:
                for lm_set in results.multi_hand_landmarks:
                    mp_draw.draw_landmarks(frame, lm_set, mp_hands.HAND_CONNECTIONS)

        # Char Mode
        else:
            hand_results = extract_landmarks_char(frame)
            if hand_results:
                feat, _ = hand_results[0]
                try:
                    X = char_scaler.transform(feat.reshape(1,-1))
                    probs = char_model.predict(X, verbose=0)[0]
                    pred_index = np.argmax(probs)
                    pred_label = char_le.inverse_transform([pred_index])[0]
                    pred_queue.append(pred_label)
                    current_letter = max(set(pred_queue), key=pred_queue.count)
                except: pass
                for _, hand_landmarks in hand_results:
                    mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        fps = 1/(current_time-prev_time) if prev_time!=0 else 0
        prev_time = current_time

        # ----------------- UI -----------------
        cv2.rectangle(frame, (0,0), (1280,250), (30,30,30), -1)
        mode_color = (0,255,255) if mode=="word" else (255,128,0)
        cv2.putText(frame, f"Mode: {mode.upper()}", (10,35), cv2.FONT_HERSHEY_DUPLEX,1,mode_color,2)
        cv2.putText(frame,f"Detected: {pending_word}" if mode=="word" else f"Letter: {current_letter}",(10,75),cv2.FONT_HERSHEY_DUPLEX,1,(0,255,0),2)
        cv2.putText(frame,f"Char Buffer: {char_buffer}",(10,105),cv2.FONT_HERSHEY_SIMPLEX,0.8,(200,200,255),2)
        confirmed_display = ' '.join(confirmed_words) if confirmed_words else "(empty)"
        cv2.putText(frame,f"Words: {confirmed_display}",(10,145),cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,100),2)
        cv2.putText(frame,f"Corrected: {corrected_sentence}",(10,185),cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,100,255),2)
        frame = draw_text_cv2(frame,f"Translation ({current_language.upper()}): {translated_sentence}",(10,225),font_size=26,color=(100,255,255))
        cv2.putText(frame,f"FPS: {fps:.1f}",(1100,30),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,0),2)
        cv2.putText(frame,f"Lang: {current_language.upper()}",(1100,60),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,200,0),2)

        cv2.imshow("ISL Real-time Recognition System", frame)

        # ----------------- Key controls -----------------
        key = cv2.waitKey(1) & 0xFF
        if key==ord('q'): break
        elif key==ord('m'):
            mode="char" if mode=="word" else "word"
            pending_word=current_letter=""
            word_buffer.clear()
            pred_queue.clear()
        elif key in [ord('e'), ord('h'), ord('f'), ord('g'), ord('s'), ord('i'), ord('t'), ord('k'), ord('l')]:
            lang_map={'e':'en','h':'hi','f':'fr','g':'de','s':'es','i':'it','t':'ta','k':'kn','l':'te'}
            current_language = lang_map.get(chr(key), current_language)
        elif key==ord(' '):  # confirm
            if mode=="word" and pending_word!="":
                confirmed_words.append(pending_word)
                pending_word=""
                word_buffer.clear()
            elif mode=="char" and current_letter!="":
                char_buffer += current_letter
                current_letter=""
                pred_queue.clear()
        elif key in [10,13]:  # ENTER
            if confirmed_words or char_buffer:
                if char_buffer:
                    confirmed_words.append(char_buffer)
                    char_buffer=""
                raw_sentence = ' '.join(confirmed_words)
                print(f"\n📝 Raw: {raw_sentence}")
                corrected_sentence = correct_grammar(raw_sentence)
                print(f"✅ Corrected: {corrected_sentence}")
                translated_sentence = translate_text(corrected_sentence, current_language)
                if current_language in ["hi","ta","kn","te"]:
                    print(f"🌐 {current_language.upper()} Translation: {translate_text_terminal(corrected_sentence, current_language)}\n")
                
                # Speak the sentence in the selected language
                speak_text(translated_sentence, lang=lang_map_speech.get(current_language,"en"))
                
        elif key==ord('c'):
            if char_buffer: char_buffer=char_buffer[:-1]
            elif confirmed_words: confirmed_words.pop()
        elif key==ord('x'):
            confirmed_words=[]; pending_word=""; current_letter=""; char_buffer=""
            raw_sentence=""; corrected_sentence=""; translated_sentence=""
            word_buffer.clear(); pred_queue.clear()

    cap.release()
    cv2.destroyAllWindows()
    hands.close()

if __name__=="__main__":
    main()
