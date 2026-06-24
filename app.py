import cv2
import streamlit as st
from ultralytics import YOLO
import numpy as np
import tempfile

# ====== 網頁基本設定 ======
st.set_page_config(page_title="AI Basketball Master", layout="wide")
st.title("🏀 AI Basketball Master - Pro Dashboard")

# 載入 AI 模型
@st.cache_resource
def load_model():
    return YOLO('yolov8n.pt')

model = load_model()

# 初始化 Streamlit 全域變數
if "makes" not in st.session_state:
    st.session_state.makes = 0
if "attempts" not in st.session_state:
    st.session_state.attempts = 0
if "cooldown" not in st.session_state:
    st.session_state.cooldown = 0
if "shot_map_points" not in st.session_state:
    st.session_state.shot_map_points = []

# 線段相交演算法（CCW 幾何判定）
def is_intersect(A, B, C, D):
    def ccw(p1, p2, p3):
        return (p3[1] - p1[1]) * (p2[0] - p1[0]) > (p2[1] - p1[1]) * (p3[0] - p1[0])
    return ccw(A, C, D) != ccw(B, C, D) and ccw(A, B, C) != ccw(A, B, D)

# 繪製右側專業半場籃球場
def draw_basketball_court():
    court = np.zeros((300, 400, 3), dtype=np.uint8) + 25  # 深灰色背景
    cv2.rectangle(court, (10, 10), (390, 290), (150, 150, 150), 1)  # 球場邊框
    cv2.line(court, (170, 25), (230, 25), (255, 255, 255), 2)       # 籃板
    cv2.circle(court, (200, 33), 8, (0, 165, 255), 2)               # 籃框
    cv2.rectangle(court, (140, 10), (260, 100), (200, 200, 200), 1) # 禁區
    cv2.circle(court, (200, 100), 40, (200, 200, 200), 1)           # 罰球線圓圈
    cv2.ellipse(court, (200, 33), (160, 160), 0, 0, 180, (200, 200, 200), 1) # 三分線
    return court

# ====== 網頁版面配置：左邊影像，右邊數據 ======
col1, col2 = st.columns([2, 1])

with col2:
    st.subheader("📊 數據統計分析")
    score_metric = st.empty()
    accuracy_metric = st.empty()
    
    if st.button("🔄 重設所有數據"):
        st.session_state.makes = 0
        st.session_state.attempts = 0
        st.session_state.shot_map_points = []
        st.rerun()

    st.write("---")
    st.subheader("📍 投籃分佈熱區圖")
    base_court = draw_basketball_court()
    shot_map_placeholder = st.image(base_court, channels="BGR")

with col1:
    st.subheader("⚙️ 模式設定")
    mode = st.radio("選擇影像來源：", ["📷 即時 Webcam 模式", "📂 上傳球場影片模式 (.mp4)"])
    
    video_source = None
    if mode == "📷 即時 Webcam 模式":
        if st.checkbox("啟動鏡頭", value=True):
            video_source = 0
    else:
        uploaded_file = st.file_uploader("請上傳你的籃球投籃影片：", type=["mp4", "mov", "avi"])
        if uploaded_file is not None:
            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(uploaded_file.read())
            video_source = tfile.name

    frame_placeholder = st.empty()

# ====== 核心運算串流處理 ======
if video_source is not None:
    cap = cv2.VideoCapture(video_source)
    if mode == "📷 即時 Webcam 模式":
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
    ball_history = []
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
            
        if mode == "📷 即時 Webcam 模式":
            frame = cv2.flip(frame, 1)
            
        h, w, _ = frame.shape
        
        # 內建虛擬籃框位置 [x1, y1, x2, y2]
        hoop_box = [int(w * 0.35), int(h * 0.3), int(w * 0.65), int(h * 0.5)]
        hx1, hy1, hx2, hy2 = hoop_box
        
        current_ball_pos = None
        current_player_feet = None

        # AI 偵測：同時找人(0)與球(32)
        results = model(frame, classes=[0, 32], verbose=False, imgsz=320)
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                if cls == 32:  # 籃球
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                    current_ball_pos = ((x1 + x2) // 2, (y1 + y2) // 2)
                elif cls == 0:  # 人物
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 100, 0), 1)
                    current_player_feet = ((x1 + x2) // 2, y2)
                
        if current_ball_pos:
            ball_history.append(current_ball_pos)
            if len(ball_history) > 8:
                ball_history.pop(0)
        else:
            if len(ball_history) > 0:
                ball_history.pop(0)
                
        for i in range(1, len(ball_history)):
            cv2.line(frame, ball_history[i-1], ball_history[i], (255, 0, 255), 3)
            
        if st.session_state.cooldown > 0:
            st.session_state.cooldown -= 1
            
        # ====== 數據統計判定邏輯 ======
        if st.session_state.cooldown == 0 and len(ball_history) >= 2:
            p_prev, p_now = ball_history[-2], ball_history[-1]
            
            if p_now[1] > p_prev[1]:  # 確保球是往下掉的
                # 1. 出手判定
                release_line_y = hy1 - 80
                if is_intersect(p_prev, p_now, (hx1 - 50, release_line_y), (hx2 + 50, release_line_y)):
                    st.session_state.attempts += 1
                
                # 2. 進球判定 (已補上右括號)
                if is_intersect(p_prev, p_now, (hx1, hy1), (hx2, hy1)):
                    st.session_state.makes += 1
                    if st.session_state.attempts < st.session_state.makes:
                        st.session_state.attempts = st.session_state.makes
                    st.session_state.cooldown = 15
                    
                    target_pos = current_player_feet if current_player_feet else p_now
                    mx = int((target_pos[0] / w) * 360) + 20
                    my = int((target_pos[1] / h) * 200) + 60
                    
                    mx = max(15, min(385, mx))
                    my = max(15, min(285, my))
                    st.session_state.shot_map_points.append((mx, my))

        # ====== 畫面渲染與推送 ======
        cv2.rectangle(frame, (hx1, hy1), (hx2, hy2), (0, 255, 100), 2)
        cv2.putText(frame, "AI DETECTION AREA", (hx1, hy1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 100), 1)
        
        score_metric.metric("進球總數 / 總投籃數", f"🔥 {st.session_state.makes} / {st.session_state.attempts}")
        acc = (st.session_state.makes / st.session_state.attempts * 100) if st.session_state.attempts > 0 else 0
        accuracy_metric.metric("目前命中率", f"🎯 {acc:.1f} %")
        
        court_copy = base_court.copy()
        for mx, my in st.session_state.shot_map_points:
            cv2.circle(court_copy, (mx, my), 6, (0, 255, 0), -1)
        shot_map_placeholder.image(court_copy, channels="BGR")
        
        # 必定推送最新影像到網頁
        frame_placeholder.image(frame, channels="BGR")
        
    cap.release()
