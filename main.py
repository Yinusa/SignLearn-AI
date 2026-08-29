import streamlit as st
import datetime
import base64
import os
import sys
import json
import time
from collections import Counter, deque
import cv2
import numpy as np
import torch
import torch.nn as nn
import warnings

# Suppress background logs
warnings.filterwarnings("ignore")
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')
os.environ['GLOG_minloglevel'] = '2'

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Streamlit WebRTC for Phone Browser Camera Streaming
import av
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration

# Robust base directory resolution for cloud & local execution
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
DRILLS_FILE = os.path.join(BASE_DIR, "learning_drills.json")
MODEL_FILE = os.path.join(BASE_DIR, "mlp_model_final.pth")
LABEL_FILE = os.path.join(BASE_DIR, "label_map.json")
TASK_FILE = os.path.join(BASE_DIR, "hand_landmarker.task")

# Brand Asset Paths
SIGNLEARN_LOGO = os.path.join(ASSETS_DIR, "SignLearn logo.png")
SIGNLEARN_ICON = os.path.join(ASSETS_DIR, "SignLearn icon.png")
NCAIR_LOGO = os.path.join(ASSETS_DIR, "ncair_logo.png")

# Comprehensive STUN + TURN Relay Configuration
RTC_CONFIG = RTCConfiguration({
    "iceServers": [
        {"urls": ["stun:stun.l.google.com:19302", "stun:stun1.l.google.com:19302", "stun:stun2.l.google.com:19302"]},
        {
            "urls": "turn:openrelay.metered.ca:80",
            "username": "openrelayproject",
            "credential": "openrelayproject",
        },
        {
            "urls": "turn:openrelay.metered.ca:443",
            "username": "openrelayproject",
            "credential": "openrelayproject",
        },
        {
            "urls": "turn:openrelay.metered.ca:443?transport=tcp",
            "username": "openrelayproject",
            "credential": "openrelayproject",
        },
    ]
})

# Helper to find colleague's hand photo dynamically
def get_letter_image_path(letter):
    candidates = [
        f"{letter}1.jpg", f"{letter}.jpg", f"{letter}1.png", f"{letter}.png",
        f"{letter}1.jpeg", f"{letter}.jpeg"
    ]
    for c in candidates:
        p = os.path.join(ASSETS_DIR, c)
        if os.path.exists(p):
            return p
    return None

# 1. PAGE CONFIGURATION
st.set_page_config(
    page_title="SignLearn AI — Interactive ASL Literacy Portal", 
    page_icon=SIGNLEARN_ICON if os.path.exists(SIGNLEARN_ICON) else "🤟", 
    layout="wide"
)

# 2. CUSTOM GILROY TYPOGRAPHY & BRAND DESIGN SYSTEM (#fe3004)
def inject_system_typography():
    bold_path = os.path.join(ASSETS_DIR, "Gilroy-Bold.ttf")
    regular_path = os.path.join(ASSETS_DIR, "Gilroy-Regular.ttf")
    css_injection = "<style>"
    
    if os.path.exists(bold_path):
        with open(bold_path, "rb") as f:
            bold_b64 = base64.b64encode(f.read()).decode()
        css_injection += f"""
            @font-face {{
                font-family: 'Gilroy-Bold';
                src: url(data:font/ttf;base64,{bold_b64}) format('truetype');
            }}
        """
    if os.path.exists(regular_path):
        with open(regular_path, "rb") as f:
            regular_b64 = base64.b64encode(f.read()).decode()
        css_injection += f"""
            @font-face {{
                font-family: 'Gilroy-Regular';
                src: url(data:font/ttf;base64,{regular_b64}) format('truetype');
            }}
        """
    css_injection += """
        html, body, h1, h2, h3, strong, button, .stMetric div, 
        div[data-testid="stHeader"] h1, div[data-testid="stMarkdownContainer"] h1,
        div[data-testid="stMarkdownContainer"] h3, .stButton>button p,
        div[data-testid="stFormSubmitButton"] button p {
            font-family: 'Gilroy-Bold', sans-serif !important;
            letter-spacing: -0.02em !important;
            font-weight: 700 !important;
        }
        label, .stTextInput label, .stSelectbox label, .stDateInput label,
        .stTimeInput label, .stTextArea label, .stFileUploader label,
        p[data-testid="stWidgetLabel"], div[data-testid="stWidgetLabel"] p,
        div[data-testid="stWidgetLabel"] span, .stTabs [data-baseweb="tab"] div p,
        .stTabs [data-baseweb="tab"] {
            font-family: 'Gilroy-Bold', sans-serif !important;
            letter-spacing: -0.01em !important;
            font-weight: 700 !important;
        }
        input, select, textarea, .stCaption, ::placeholder, div[data-testid="stNotification"] p {
            font-family: 'Gilroy-Regular', sans-serif !important;
            letter-spacing: -0.01em !important;
        }
        p, span { font-family: 'Gilroy-Regular', sans-serif; letter-spacing: -0.01em; }
        
        .stButton>button { 
            border-radius: 10px; 
            padding: 0.6rem 1.8rem; 
            font-weight: 700;
            transition: all 0.3s ease;
        }
        div[data-testid="stExpander"] { 
            border: 1px solid rgba(254, 48, 4, 0.25); 
            border-radius: 14px; 
            box-shadow: 0 4px 12px rgba(0,0,0,0.05); 
            margin-bottom: 1rem; 
        }
        div[data-testid="metric-container"] { 
            background: linear-gradient(135deg, rgba(25, 20, 20, 0.85), rgba(15, 12, 12, 0.95)); 
            border: 1px solid rgba(254, 48, 4, 0.35); 
            border-radius: 14px; 
            padding: 1.2rem; 
        }
        .drill-card {
            background: linear-gradient(135deg, #181111 0%, #201414 100%);
            border: 2px solid #fe3004;
            border-radius: 16px;
            padding: 24px;
            margin-bottom: 20px;
            box-shadow: 0 10px 25px -5px rgba(254, 48, 4, 0.2);
        }
        .xp-badge {
            background-color: #fe3004;
            color: #ffffff;
            padding: 6px 14px;
            border-radius: 20px;
            font-weight: bold;
            font-size: 14px;
            display: inline-block;
        }
        .hint-box {
            background-color: #f0f9ff;
            border-left: 4px solid #0284c7;
            border: 1px solid #bae6fd;
            padding: 14px 18px;
            border-radius: 10px;
            margin-top: 12px;
            color: #1e293b !important;
            font-weight: 400;
        }
        .letter-tag {
            background-color: #1f2937;
            border: 2px solid #3b82f6;
            color: #ffffff;
            font-size: 24px;
            font-weight: bold;
            padding: 8px 18px;
            border-radius: 10px;
            display: inline-block;
            margin: 4px;
        }
        .letter-tag-completed {
            background-color: #3b140e;
            border: 2px solid #fe3004;
            color: #ff8b70;
            font-size: 24px;
            font-weight: bold;
            padding: 8px 18px;
            border-radius: 10px;
            display: inline-block;
            margin: 4px;
        }
    </style>
    """
    st.markdown(css_injection, unsafe_allow_html=True)

inject_system_typography()

# 3. CACHED MODEL & DETECTOR LOADING
@st.cache_resource
def load_ai_models():
    with open(LABEL_FILE, "r") as f:
        label_map = json.load(f)
    idx_to_label = {v: k for k, v in label_map.items()}

    model = nn.Sequential(
        nn.Linear(63, 128), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(128, 64), nn.ReLU(),
        nn.Linear(64, len(idx_to_label))
    )
    model.load_state_dict(torch.load(MODEL_FILE, map_location="cpu"))
    model.eval()

    base_options = python.BaseOptions(model_asset_path=TASK_FILE)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
        min_tracking_confidence=0.3
    )
    detector = vision.HandLandmarker.create_from_options(options)

    return model, idx_to_label, detector

pytorch_model, idx_to_label, hand_detector = load_ai_models()

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17)
]

def normalize_landmarks(raw):
    centered = raw - raw[0]
    scale = np.linalg.norm(centered[9])
    if scale < 1e-6: scale = 1e-6
    return (centered / scale).flatten()

def analyze_captured_image(cv2_bgr, target_letter):
    """Processes a single snapshot image, draws skeleton, and checks model prediction."""
    h, w, _ = cv2_bgr.shape
    frame_rgb = cv2.cvtColor(cv2_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    results = hand_detector.detect(mp_image)
    
    annotated = cv2_bgr.copy()
    if results.hand_landmarks and len(results.hand_landmarks) > 0:
        hand = results.hand_landmarks[0]
        raw = np.array([[lm.x, lm.y, lm.z] for lm in hand], dtype=np.float32)
        features = normalize_landmarks(raw)
        x = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits = pytorch_model(x)
            probs = torch.softmax(logits, dim=1)[0]
            pred_idx = logits.argmax(dim=1).item()
            pred_letter = idx_to_label[pred_idx]
            confidence = probs[pred_idx].item() * 100
            
        pixel_points = [(int(lm.x * w), int(lm.y * h)) for lm in hand]
        for p in pixel_points:
            cv2.circle(annotated, p, 6, (0, 255, 0), -1)
        for p1, p2 in HAND_CONNECTIONS:
            if p1 < len(pixel_points) and p2 < len(pixel_points):
                cv2.line(annotated, pixel_points[p1], pixel_points[p2], (0, 220, 255), 2)
                
        is_match = (pred_letter == target_letter and confidence >= 50.0)
        return is_match, pred_letter, confidence, annotated
    return False, "No Hand Detected", 0.0, annotated

# 4. SESSION STATE INITIALIZATION
if "drills_data" not in st.session_state:
    try:
        with open(DRILLS_FILE, "r", encoding="utf-8") as f:
            st.session_state.drills_data = json.load(f)
    except Exception:
        st.session_state.drills_data = {"alphabet_drills": [], "word_challenges": []}

alphabet_list = st.session_state.drills_data.get("alphabet_drills", [])
word_list = st.session_state.drills_data.get("word_challenges", [])

if "current_alphabet_idx" not in st.session_state:
    st.session_state.current_alphabet_idx = 0
if "total_xp" not in st.session_state:
    st.session_state.total_xp = 0
if "streak_days" not in st.session_state:
    st.session_state.streak_days = 3
if "drill_history" not in st.session_state:
    st.session_state.drill_history = []
if "alphabet_completed" not in st.session_state:
    st.session_state.alphabet_completed = False
if "camera_active" not in st.session_state:
    st.session_state.camera_active = False

# Word Challenge State
if "current_word_idx" not in st.session_state:
    st.session_state.current_word_idx = 0
if "word_letter_step" not in st.session_state:
    st.session_state.word_letter_step = 0
if "word_completed" not in st.session_state:
    st.session_state.word_completed = False

# 5. TOP HEADER: SIGNLEARN LOGO & SLOGAN
col_logo, col_desc = st.columns([4, 6], vertical_alignment="center")
with col_logo:
    if os.path.exists(SIGNLEARN_LOGO):
        st.image(SIGNLEARN_LOGO, width=280)
    else:
        st.title("🤟 SignLearn AI")
with col_desc:
    st.markdown("### Interactive ASL Literacy & Skill Assessment")
    st.caption("Real-Time Computer Vision & Deep Learning Digital Tutor (Duolingo for ASL)")

st.markdown("<hr style='border: 1px solid rgba(255,255,255,0.08); margin-top: 5px; margin-bottom: 20px;'>", unsafe_allow_html=True)

# 6. SIDEBAR: LEARNER PROFILE & GAMIFICATION
with st.sidebar:
    col_sb_icon, col_sb_title = st.columns([3, 7], vertical_alignment="center")
    with col_sb_icon:
        if os.path.exists(SIGNLEARN_ICON):
            st.image(SIGNLEARN_ICON, width=55)
    with col_sb_title:
        st.markdown("### SignLearn")
        st.caption("AI Learning Portal")
        
    st.markdown("---")
    st.markdown("### 👤 Learner Profile")
    learner_name = st.text_input("Learner Name", value="Tochay")
    st.caption(f"Learner ID: `SL-NCAIR-042`")
    
    st.markdown("---")
    st.markdown("### 🏆 Gamified Progress")
    col_s1, col_s2 = st.columns(2)
    col_s1.metric("Daily Streak", f"🔥 {st.session_state.streak_days} Days")
    col_s2.metric("Total XP", f"⭐ {st.session_state.total_xp} XP")
    
    st.markdown("---")
    st.markdown("### 🔤 Alphabet Mastery")
    letters_done = len([h for h in st.session_state.drill_history if h.get("type") == "alphabet"])
    st.progress(min(1.0, letters_done / 24), text=f"Mastered: {letters_done} / 24 Letters")

# 7. MAIN 4-TAB WORKSPACE
tab_alphabet, tab_words, tab_mastery, tab_guide = st.tabs([
    "🔤 1. Alphabet Learning (A to Y)", 
    "🎮 2. Word Spelling Challenges", 
    "📊 3. Skill Mastery & Certificate", 
    "📖 4. 24-Letter Reference Library"
])

# ==============================================================================
# WEBRTC PROCESSOR CLASS FOR PHONES & CLIENT BROWSERS
# ==============================================================================
class MobileASLProcessor:
    def __init__(self, target_letter="A"):
        self.target_letter = target_letter
        self.prediction_buffer = deque(maxlen=10)
        self.hold_count = 0
        self.REQUIRED_HOLD = 14
        self.is_verified = False
        self.last_pred = "None"
        self.last_conf = 0.0

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)
        h, w, _ = img.shape

        frame_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        results = hand_detector.detect(mp_image)

        if results.hand_landmarks and len(results.hand_landmarks) > 0:
            hand = results.hand_landmarks[0]
            raw = np.array([[lm.x, lm.y, lm.z] for lm in hand], dtype=np.float32)
            features = normalize_landmarks(raw)
            x = torch.tensor(features, dtype=torch.float32).unsqueeze(0)

            with torch.no_grad():
                logits = pytorch_model(x)
                probs = torch.softmax(logits, dim=1)[0]
                pred_idx = logits.argmax(dim=1).item()
                pred_letter = idx_to_label[pred_idx]
                confidence = probs[pred_idx].item() * 100

            self.prediction_buffer.append(pred_letter)
            most_common = Counter(self.prediction_buffer).most_common(1)[0][0]
            self.last_pred = most_common
            self.last_conf = confidence

            # Draw green landmarks
            pixel_points = [(int(lm.x * w), int(lm.y * h)) for lm in hand]
            for p in pixel_points:
                cv2.circle(img, p, 6, (0, 255, 0), -1)
            for p1, p2 in HAND_CONNECTIONS:
                if p1 < len(pixel_points) and p2 < len(pixel_points):
                    cv2.line(img, pixel_points[p1], pixel_points[p2], (0, 220, 255), 2)

            if most_common == self.target_letter and confidence >= 60:
                self.hold_count += 1
                pct = min(100, int((self.hold_count / self.REQUIRED_HOLD) * 100))
                cv2.putText(img, f"VERIFYING [{self.target_letter}]: {pct}%", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
                if self.hold_count >= self.REQUIRED_HOLD:
                    self.is_verified = True
            else:
                self.hold_count = 0
                cv2.putText(img, f"Sign: {most_common} ({confidence:.0f}%) | Target: {self.target_letter}", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
        else:
            self.hold_count = 0
            cv2.putText(img, f"Target: {self.target_letter} - Show Hand", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        return av.VideoFrame.from_ndarray(img, format="bgr24")


# ------------------------------------------------------------------------------
# TAB 1: STEP-BY-STEP ALPHABET LEARNING (A to Y)
# ------------------------------------------------------------------------------
with tab_alphabet:
    total_alphabets = len(alphabet_list)
    
    if not st.session_state.alphabet_completed and st.session_state.current_alphabet_idx < total_alphabets:
        active_drill = alphabet_list[st.session_state.current_alphabet_idx]
        letter = active_drill["letter"]
        drill_num = st.session_state.current_alphabet_idx + 1
        progress = drill_num / total_alphabets
        
        st.progress(progress, text=f"Alphabet Track: Letter {drill_num} of {total_alphabets} ({int(progress*100)}%)")
        
        col_drill, col_live = st.columns([5, 5], gap="large")
        
        with col_drill:
            st.markdown(f"""
                <div class="drill-card">
                    <span class="xp-badge">⭐ +{active_drill['xp']} XP</span>
                    <h2 style="margin-top: 10px; color: #ffffff;">{active_drill['prompt']}</h2>
                </div>
            """, unsafe_allow_html=True)
            
            # Show Colleague's Real Reference Hand Photo
            col_photo, col_info = st.columns([5, 5])
            with col_photo:
                img_path = get_letter_image_path(letter)
                if img_path and os.path.exists(img_path):
                    st.image(img_path, caption=f"📸 Reference Photo for Sign '{letter}'", use_container_width=True)
                else:
                    st.info(f"📷 Photo for '{letter}' coming soon!\n\nFollow the posture tip on the right.", icon="📸")
            with col_info:
                st.markdown(f"### Target: <span style='font-size: 44px; color: #fe3004; font-weight: bold;'>{letter}</span>", unsafe_allow_html=True)
                st.markdown(f"""
                    <div style="background-color: #f0f9ff; border-left: 4px solid #0284c7; border: 1px solid #bae6fd; padding: 14px 18px; border-radius: 10px; margin-top: 10px; box-shadow: 0 2px 6px rgba(0,0,0,0.04);">
                        <span style="color: #0369a1; font-size: 15px; font-weight: 600; display: block; margin-bottom: 4px;">💡 Finger Posture Tip:</span>
                        <p style="color: #1e293b; font-size: 15px; font-weight: 400; margin: 0; line-height: 1.5;">{active_drill['hint']}</p>
                    </div>
                """, unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button(f"⏩ Skip / Pass Letter ({letter} ➔)", use_container_width=True):
                st.session_state.total_xp += active_drill['xp']
                st.session_state.drill_history.append({
                    "type": "alphabet",
                    "item": f"Letter {letter}",
                    "target": letter,
                    "signed": letter,
                    "status": "Mastered",
                    "xp": active_drill["xp"]
                })
                st.toast(f"🌟 Great job! Mastered sign '{letter}' (+{active_drill['xp']} XP)", icon="🎉")
                st.session_state.current_alphabet_idx += 1
                if st.session_state.current_alphabet_idx >= total_alphabets:
                    st.session_state.alphabet_completed = True
                st.rerun()

        with col_live:
            st.markdown("### 👁️ Camera Vision Sensor")
            cam_mode = st.radio(
                "Select Camera Mode:",
                ["📸 Instant Photo AI Scanner (Works on ALL Phones & Cloud)", "🎥 Live Video Streamer (WebRTC)", "💻 Local PC Hardware Webcam"],
                key="cam_mode_tab1"
            )
            
            if "Instant Photo" in cam_mode:
                st.caption("📱 Snap a photo using your phone or laptop camera for instant AI verification!")
                cam_snap = st.camera_input(f"Take a photo showing sign '{letter}'", key=f"snap_tab1_{letter}")
                if cam_snap is not None:
                    bytes_data = cam_snap.getvalue()
                    img_np = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)
                    is_match, pred_char, conf, annotated = analyze_captured_image(img_np, letter)
                    
                    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="🤖 AI Skeleton Tracking Overlay", use_container_width=True)
                    
                    if is_match:
                        st.success(f"🎉 SUCCESS! Correct Sign [{letter}] Detected! ({conf:.1f}% Confidence)", icon="🎯")
                        st.session_state.total_xp += active_drill['xp']
                        st.session_state.drill_history.append({
                            "type": "alphabet",
                            "item": f"Letter {letter}",
                            "target": letter,
                            "signed": pred_char,
                            "status": "Mastered",
                            "xp": active_drill["xp"]
                        })
                        st.toast(f"🌟 Mastered '{letter}'! (+{active_drill['xp']} XP)", icon="🎉")
                        time.sleep(1.0)
                        st.session_state.current_alphabet_idx += 1
                        if st.session_state.current_alphabet_idx >= total_alphabets:
                            st.session_state.alphabet_completed = True
                        st.rerun()
                    else:
                        st.error(f"❌ AI Detected: **{pred_char}** ({conf:.1f}%) | Target: **{letter}**\n\nCheck the finger posture tip on the left and try again!", icon="🖐️")

            elif "Live Video" in cam_mode:
                st.caption("🎥 Live streaming camera via WebRTC")
                webrtc_ctx = webrtc_streamer(
                    key=f"webrtc_tab1_{letter}",
                    mode=WebRtcMode.SENDRECV,
                    rtc_configuration=RTC_CONFIG,
                    video_processor_factory=lambda: MobileASLProcessor(target_letter=letter),
                    media_stream_constraints={"video": True, "audio": False},
                    async_processing=True,
                )
                if webrtc_ctx.video_processor and webrtc_ctx.video_processor.is_verified:
                    st.session_state.total_xp += active_drill['xp']
                    st.session_state.drill_history.append({
                        "type": "alphabet",
                        "item": f"Letter {letter}",
                        "target": letter,
                        "signed": letter,
                        "status": "Mastered",
                        "xp": active_drill["xp"]
                    })
                    st.session_state.current_alphabet_idx += 1
                    if st.session_state.current_alphabet_idx >= total_alphabets:
                        st.session_state.alphabet_completed = True
                    st.toast(f"🎯 Sign [{letter}] Mastered! (+{active_drill['xp']} XP)", icon="🎉")
                    st.rerun()

            else:
                enable_camera = st.toggle("🔴 Local PC Camera Power", value=st.session_state.camera_active, key="camera_toggle_tab1")
                if enable_camera != st.session_state.camera_active:
                    st.session_state.camera_active = enable_camera
                    st.rerun()
                
                if st.session_state.camera_active:
                    frame_placeholder = st.empty()
                    status_placeholder = st.empty()
                    cap = cv2.VideoCapture(0)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    prediction_buffer = deque(maxlen=10)
                    hold_count = 0
                    REQUIRED_HOLD_FRAMES = 14
                    frame_count = 0
                    last_landmarks = None
                    try:
                        while st.session_state.camera_active and cap.isOpened():
                            ret, frame = cap.read()
                            if not ret or frame is None:
                                time.sleep(0.01)
                                continue
                            frame_count += 1
                            frame = cv2.flip(frame, 1)
                            h, w, _ = frame.shape
                            if frame_count % 2 == 0:
                                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                                results = hand_detector.detect(mp_image)
                                if results.hand_landmarks and len(results.hand_landmarks) > 0:
                                    hand = results.hand_landmarks[0]
                                    last_landmarks = hand
                                    raw = np.array([[lm.x, lm.y, lm.z] for lm in hand], dtype=np.float32)
                                    features = normalize_landmarks(raw)
                                    x = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
                                    with torch.no_grad():
                                        logits = pytorch_model(x)
                                        probs = torch.softmax(logits, dim=1)[0]
                                        pred_idx = logits.argmax(dim=1).item()
                                        pred_letter = idx_to_label[pred_idx]
                                        confidence = probs[pred_idx].item() * 100
                                    prediction_buffer.append(pred_letter)
                                    most_common = Counter(prediction_buffer).most_common(1)[0][0]
                                    if most_common == letter and confidence >= 60:
                                        hold_count += 1
                                        pct = min(100, int((hold_count / REQUIRED_HOLD_FRAMES) * 100))
                                        status_placeholder.success(f"🎯 Target Sign [{letter}] Detected! Hold steady to confirm: {pct}%")
                                        if hold_count >= REQUIRED_HOLD_FRAMES:
                                            st.session_state.total_xp += active_drill['xp']
                                            st.session_state.drill_history.append({
                                                "type": "alphabet",
                                                "item": f"Letter {letter}",
                                                "target": letter,
                                                "signed": letter,
                                                "status": "Mastered",
                                                "xp": active_drill["xp"]
                                            })
                                            st.session_state.current_alphabet_idx += 1
                                            if st.session_state.current_alphabet_idx >= total_alphabets:
                                                st.session_state.alphabet_completed = True
                                            cap.release()
                                            st.rerun()
                                    else:
                                        hold_count = 0
                                        status_placeholder.info(f"🖐️ Live Sign: **{most_common}** ({confidence:.1f}%) | Target: **{letter}**")
                                else:
                                    last_landmarks = None
                                    hold_count = 0
                                    status_placeholder.warning("👋 Show your hand to the camera to begin.")
                            if last_landmarks is not None:
                                pixel_points = [(int(lm.x * w), int(lm.y * h)) for lm in last_landmarks]
                                for p in pixel_points:
                                    cv2.circle(frame, p, 5, (0, 255, 0), -1)
                                for p1, p2 in HAND_CONNECTIONS:
                                    if p1 < len(pixel_points) and p2 < len(pixel_points):
                                        cv2.line(frame, pixel_points[p1], pixel_points[p2], (0, 220, 255), 2)
                            frame_placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)
                            time.sleep(0.01)
                    finally:
                        if cap is not None and cap.isOpened():
                            cap.release()
                else:
                    st.info("Local PC webcam is powered off. Toggle the switch above to start!", icon="📷")
    else:
        st.balloons()
        st.success("🎉 CONGRATULATIONS! You have completed all 24 Alphabet Mastery Drills (A to Y)!", icon="🌟")
        st.markdown(f"### 🏆 Total XP Earned: **⭐ {st.session_state.total_xp} Points**")
        if st.button("🔄 Restart Alphabet Drills", type="primary"):
            st.session_state.current_alphabet_idx = 0
            st.session_state.alphabet_completed = False
            st.rerun()

# ------------------------------------------------------------------------------
# TAB 2: INTERACTIVE WORD SPELLING CHALLENGES (e.g. C-A-T, D-O-G, A-B-U-J-A)
# ------------------------------------------------------------------------------
with tab_words:
    st.markdown("### 🎮 Word Fingerspelling Challenge Arena")
    st.caption("Spell complete words letter-by-letter in sequence using American Sign Language!")
    
    total_words = len(word_list)
    if not st.session_state.word_completed and st.session_state.current_word_idx < total_words:
        active_word = word_list[st.session_state.current_word_idx]
        target_word_str = active_word["word"]
        letters_seq = active_word["letters"]
        current_step = st.session_state.word_letter_step
        target_char = letters_seq[current_step]
        
        st.markdown(f"""
            <div class="drill-card">
                <span class="xp-badge">⭐ +{active_word['xp']} XP Word Reward</span>
                <h2 style="margin-top: 10px; color: #ffffff;">Spell the Word: <span style="color: #fe3004;">{target_word_str}</span></h2>
                <p style="color: #9ca3af; font-size: 16px;"><strong>Meaning:</strong> {active_word['hint']}</p>
            </div>
        """, unsafe_allow_html=True)
        
        # Word Letter Progression Chips
        st.markdown("#### Spelling Sequence:")
        chip_html = ""
        for i, char in enumerate(letters_seq):
            if i < current_step:
                chip_html += f"<span class='letter-tag-completed'>✓ {char}</span>"
            elif i == current_step:
                chip_html += f"<span class='letter-tag' style='border-color: #fe3004; background-color: #45120a;'>👉 {char} (Active)</span>"
            else:
                chip_html += f"<span class='letter-tag' style='opacity: 0.5;'>{char}</span>"
        st.markdown(chip_html, unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        
        col_w_left, col_w_right = st.columns([5, 5], gap="large")
        with col_w_left:
            st.markdown(f"""
                <div style="background-color: #1c1414; border-left: 4px solid #fe3004; padding: 18px; border-radius: 0 12px 12px 0; margin-bottom: 20px;">
                    <p style="color: #9ca3af; margin: 0; font-size: 14px; text-transform: uppercase; letter-spacing: 0.05em;">Active Letter Prompt</p>
                    <h1 style="font-size: 54px; color: #fe3004; margin: 5px 0;">Sign: {target_char}</h1>
                    <p style="color: #cbd5e1; margin: 0; font-size: 15px;">🧠 <em>Recall & form the sign for <strong>'{target_char}'</strong> from memory!</em></p>
                </div>
            """, unsafe_allow_html=True)
            
            with st.expander("💡 Need a Hint? (Reveal Posture Tip)"):
                match_drill = next((d for d in alphabet_list if d["letter"] == target_char), None)
                if match_drill:
                    st.caption(f"**Posture Tip:** {match_drill['hint']}")
                else:
                    st.caption("Focus on finger placement and thumb posture.")
            
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button(f"⏩ Skip / Simulate Letter [{target_char}]", use_container_width=True):
                st.session_state.word_letter_step += 1
                if st.session_state.word_letter_step >= len(letters_seq):
                    st.session_state.total_xp += active_word["xp"]
                    st.session_state.drill_history.append({
                        "type": "word",
                        "item": f"Spelled '{target_word_str}'",
                        "target": target_word_str,
                        "signed": target_word_str,
                        "status": "Mastered",
                        "xp": active_word["xp"]
                    })
                    st.toast(f"🎉 Word '{target_word_str}' Completed! (+{active_word['xp']} XP)", icon="🏆")
                    st.session_state.word_letter_step = 0
                    st.session_state.current_word_idx += 1
                    if st.session_state.current_word_idx >= total_words:
                        st.session_state.word_completed = True
                st.rerun()

        with col_w_right:
            st.markdown("### 👁️ Camera Fingerspelling Tracker")
            cam_mode_w = st.radio(
                "Select Camera Mode:",
                ["📸 Instant Photo AI Scanner (Works on ALL Phones & Cloud)", "🎥 Live Video Streamer (WebRTC)", "💻 Local PC Hardware Webcam"],
                key="cam_mode_tab2"
            )
            
            if "Instant Photo" in cam_mode_w:
                st.caption("📱 Snap a photo using your phone or laptop camera to verify this letter!")
                cam_snap_w = st.camera_input(f"Take a photo signing letter '{target_char}'", key=f"snap_tab2_{target_char}")
                if cam_snap_w is not None:
                    bytes_data_w = cam_snap_w.getvalue()
                    img_np_w = cv2.imdecode(np.frombuffer(bytes_data_w, np.uint8), cv2.IMREAD_COLOR)
                    is_match_w, pred_char_w, conf_w, annotated_w = analyze_captured_image(img_np_w, target_char)
                    
                    st.image(cv2.cvtColor(annotated_w, cv2.COLOR_BGR2RGB), caption="🤖 AI Skeleton Tracking Overlay", use_container_width=True)
                    
                    if is_match_w:
                        st.success(f"🎯 Letter [{target_char}] Verified! ({conf_w:.1f}% Confidence)", icon="🎉")
                        st.session_state.word_letter_step += 1
                        if st.session_state.word_letter_step >= len(letters_seq):
                            st.session_state.total_xp += active_word["xp"]
                            st.session_state.drill_history.append({
                                "type": "word",
                                "item": f"Spelled '{target_word_str}'",
                                "target": target_word_str,
                                "signed": target_word_str,
                                "status": "Mastered",
                                "xp": active_word["xp"]
                            })
                            st.session_state.word_letter_step = 0
                            st.session_state.current_word_idx += 1
                            if st.session_state.current_word_idx >= total_words:
                                st.session_state.word_completed = True
                        time.sleep(1.0)
                        st.rerun()
                    else:
                        st.error(f"❌ AI Detected: **{pred_char_w}** ({conf_w:.1f}%) | Target: **{target_char}**\n\nTry forming the sign again!", icon="🖐️")

            elif "Live Video" in cam_mode_w:
                st.caption("🎥 Live streaming camera via WebRTC")
                webrtc_ctx_w = webrtc_streamer(
                    key=f"webrtc_tab2_{target_char}",
                    mode=WebRtcMode.SENDRECV,
                    rtc_configuration=RTC_CONFIG,
                    video_processor_factory=lambda: MobileASLProcessor(target_letter=target_char),
                    media_stream_constraints={"video": True, "audio": False},
                    async_processing=True,
                )
                if webrtc_ctx_w.video_processor and webrtc_ctx_w.video_processor.is_verified:
                    st.session_state.word_letter_step += 1
                    if st.session_state.word_letter_step >= len(letters_seq):
                        st.session_state.total_xp += active_word["xp"]
                        st.session_state.drill_history.append({
                            "type": "word",
                            "item": f"Spelled '{target_word_str}'",
                            "target": target_word_str,
                            "signed": target_word_str,
                            "status": "Mastered",
                            "xp": active_word["xp"]
                        })
                        st.session_state.word_letter_step = 0
                        st.session_state.current_word_idx += 1
                        if st.session_state.current_word_idx >= total_words:
                            st.session_state.word_completed = True
                    st.toast(f"🎯 Letter [{target_char}] Verified!", icon="🎉")
                    st.rerun()

            else:
                enable_camera_word = st.toggle("🔴 Word Camera Power", value=st.session_state.camera_active, key="camera_toggle_tab2")
                if enable_camera_word != st.session_state.camera_active:
                    st.session_state.camera_active = enable_camera_word
                    st.rerun()
                    
                if st.session_state.camera_active:
                    frame_ph = st.empty()
                    status_ph = st.empty()
                    cap = cv2.VideoCapture(0)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    prediction_buffer = deque(maxlen=10)
                    hold_count = 0
                    REQUIRED_HOLD = 14
                    frame_count = 0
                    last_landmarks_w = None
                    try:
                        while st.session_state.camera_active and cap.isOpened():
                            ret, frame = cap.read()
                            if not ret or frame is None:
                                time.sleep(0.01)
                                continue
                            frame_count += 1
                            frame = cv2.flip(frame, 1)
                            h, w, _ = frame.shape
                            if frame_count % 2 == 0:
                                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                                results = hand_detector.detect(mp_image)
                                if results.hand_landmarks and len(results.hand_landmarks) > 0:
                                    hand = results.hand_landmarks[0]
                                    last_landmarks_w = hand
                                    raw = np.array([[lm.x, lm.y, lm.z] for lm in hand], dtype=np.float32)
                                    features = normalize_landmarks(raw)
                                    x = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
                                    with torch.no_grad():
                                        logits = pytorch_model(x)
                                        probs = torch.softmax(logits, dim=1)[0]
                                        pred_idx = logits.argmax(dim=1).item()
                                        pred_letter = idx_to_label[pred_idx]
                                        confidence = probs[pred_idx].item() * 100
                                    prediction_buffer.append(pred_letter)
                                    most_common = Counter(prediction_buffer).most_common(1)[0][0]
                                    
                                    if most_common == target_char and confidence >= 60:
                                        hold_count += 1
                                        pct = min(100, int((hold_count / REQUIRED_HOLD) * 100))
                                        status_ph.success(f"🎯 Letter [{target_char}] Verified: {pct}%")
                                        if hold_count >= REQUIRED_HOLD:
                                            st.session_state.word_letter_step += 1
                                            if st.session_state.word_letter_step >= len(letters_seq):
                                                st.session_state.total_xp += active_word["xp"]
                                                st.session_state.drill_history.append({
                                                    "type": "word",
                                                    "item": f"Spelled '{target_word_str}'",
                                                    "target": target_word_str,
                                                    "signed": target_word_str,
                                                    "status": "Mastered",
                                                    "xp": active_word["xp"]
                                                })
                                                st.session_state.word_letter_step = 0
                                                st.session_state.current_word_idx += 1
                                                if st.session_state.current_word_idx >= total_words:
                                                    st.session_state.word_completed = True
                                            cap.release()
                                            st.rerun()
                                    else:
                                        hold_count = 0
                                        status_ph.info(f"🖐️ Live Sign: **{most_common}** | Target: **{target_char}**")
                                else:
                                    last_landmarks_w = None
                                    hold_count = 0
                                    status_ph.warning("👋 Show hand to spell the active letter.")
                            
                            if last_landmarks_w is not None:
                                pixel_points = [(int(lm.x * w), int(lm.y * h)) for lm in last_landmarks_w]
                                for p in pixel_points:
                                    cv2.circle(frame, p, 5, (0, 255, 0), -1)
                                for p1, p2 in HAND_CONNECTIONS:
                                    if p1 < len(pixel_points) and p2 < len(pixel_points):
                                        cv2.line(frame, pixel_points[p1], pixel_points[p2], (0, 220, 255), 2)
                            
                            frame_ph.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)
                            time.sleep(0.01)
                    finally:
                        if cap is not None and cap.isOpened():
                            cap.release()
                else:
                    st.info("Local PC webcam is powered off. Toggle the switch above to start!", icon="📷")
    else:
        st.balloons()
        st.success("🎉 ALL WORD SPELLING CHALLENGES COMPLETED!", icon="🏆")
        if st.button("🔄 Restart Word Challenges", type="primary"):
            st.session_state.current_word_idx = 0
            st.session_state.word_letter_step = 0
            st.session_state.word_completed = False
            st.rerun()

# ------------------------------------------------------------------------------
# TAB 3: SKILL MASTERY & CERTIFICATION SLIP (WITH NCAIR INSTITUTIONAL LOGO)
# ------------------------------------------------------------------------------
with tab_mastery:
    st.markdown("### 📊 Official Learner Performance & Skill Record")
    
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Learner", learner_name)
    m2.metric("Daily Streak", f"🔥 {st.session_state.streak_days} Days")
    m3.metric("Total XP", f"⭐ {st.session_state.total_xp} XP")
    m4.metric("Mastery Rank", "🌟 Level 1 Certified" if st.session_state.alphabet_completed else "🌱 Apprentice")
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    st.markdown("### 📋 Detailed Completed Drills & Words Log")
    if st.session_state.drill_history:
        st.dataframe(
            st.session_state.drill_history,
            column_config={
                "type": "Module Type",
                "item": "Completed Item",
                "target": "Target",
                "signed": "Learner Gesture",
                "status": "Verification Status",
                "xp": "XP Earned"
            },
            use_container_width=True
        )
    else:
        st.info("No drills recorded yet. Complete letters in Tab 1 or words in Tab 2 to view your breakdown.", icon="📁")

    st.markdown("<br>", unsafe_allow_html=True)
    
    with st.expander("🎓 View Official NCAIR SignLearn AI Certificate Preview"):
        col_c_logo, col_c_head = st.columns([2, 8], vertical_alignment="center")
        with col_c_logo:
            if os.path.exists(NCAIR_LOGO):
                st.image(NCAIR_LOGO, width=130)
        with col_c_head:
            st.markdown("<h2 style='color: #fe3004; margin: 0;'>CERTIFICATE OF ASL LITERACY MASTERY</h2>", unsafe_allow_html=True)
            st.caption("National Centre for Artificial Intelligence and Robotics (NCAIR) — Abuja")

        st.markdown(f"""
            <div style="border: 2px solid #fe3004; border-radius: 16px; padding: 25px; text-align: center; background: linear-gradient(135deg, #1e293b, #0f172a); margin-top: 15px;">
                <p style="font-size: 16px; color: #f8fafc; margin-bottom: 5px;">This is proudly presented to</p>
                <h1 style="color: #fe3004; font-size: 34px; margin: 5px 0;">{learner_name}</h1>
                <p style="color: #cbd5e1; font-size: 15px; max-width: 650px; margin: 15px auto;">
                    For demonstrating physical motor proficiency and achieving real-time Computer Vision verification in <strong>ASL Fingerspelling (Level 1 Alphabet Mastery)</strong>.
                </p>
                <hr style="border: 1px solid rgba(255,255,255,0.08); width: 80%; margin: 20px auto;">
                <div style="display: flex; justify-content: center; gap: 40px;">
                    <div>
                        <strong style="color: #fe3004;">Total Score:</strong><br>
                        <span style="color: #f8fafc;">{st.session_state.total_xp} XP</span>
                    </div>
                    <div>
                        <strong style="color: #fe3004;">Verification Engine:</strong><br>
                        <span style="color: #f8fafc;">PyTorch 3-Layer MLP + MediaPipe</span>
                    </div>
                    <div>
                        <strong style="color: #fe3004;">Awarding Body:</strong><br>
                        <span style="color: #f8fafc;">NCAIR Capstone Group 5</span>
                    </div>
                    <div>
                        <strong style="color: #fe3004;">Date:</strong><br>
                        <span style="color: #f8fafc;">{datetime.date.today().strftime('%B %d, %Y')}</span>
                    </div>
                </div>
            </div>
        """, unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# TAB 4: ASL 24-LETTER VISUAL LEARNING GUIDE (WITH REAL PHOTOS)
# ------------------------------------------------------------------------------
with tab_guide:
    st.markdown("### 📖 ASL 24-Letter Reference Library (Photo Gallery)")
    st.caption("Study hand shapes and finger placements before taking practice drills.")
    
    letters = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y"]
    
    cols = st.columns(4)
    for idx, letter_char in enumerate(letters):
        with cols[idx % 4]:
            with st.container(border=True):
                st.markdown(f"<h2 style='text-align: center; color: #fe3004; margin: 0;'>Letter {letter_char}</h2>", unsafe_allow_html=True)
                p_img = get_letter_image_path(letter_char)
                if p_img and os.path.exists(p_img):
                    st.image(p_img, use_container_width=True)
                else:
                    st.info("📷 Photo upload pending", icon="⏳")
                
                # Find matching posture tip
                match_drill = next((d for d in alphabet_list if d["letter"] == letter_char), None)
                if match_drill:
                    st.caption(f"💡 {match_drill['hint']}")