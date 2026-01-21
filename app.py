import streamlit as st
import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from moviepy import VideoFileClip
import whisper
import tempfile
import textwrap

# =========================
# CONFIG & ASSETS
# =========================
# Ensure these paths point to valid .ttf files on your local machine
FONTS = {
    "Noto Sans (Telugu/Hindi Support)": r"C:\projects\video text generator\fonts\NotoSansTelugu_Condensed-Regular.ttf",
    "Arial (Standard)": "arial.ttf",
    "Verdana": "verdana.ttf"
}

@st.cache_resource
def load_whisper():
    return whisper.load_model("base")

model = load_whisper()

# =========================
# SIDEBAR SETTINGS
# =========================
st.sidebar.title("🎨 Subtitle Customization")

# 1. Language Selection
lang_map = {"English": "en", "Telugu": "te", "Hindi": "hi"}
selected_lang = st.sidebar.selectbox("Audio Language", list(lang_map.keys()))

# 2. Position Selection
text_pos = st.sidebar.selectbox("Text Position", ["Bottom", "Middle", "Top"])

# 3. Font Style & SIZE (Added Slider)
font_style = st.sidebar.selectbox("Font Style", list(FONTS.keys()))
font_size = st.sidebar.slider("Text Size", min_value=15, max_value=120, value=35)

# 4. Text Colors
normal_color_hex = st.sidebar.color_picker("Normal Text Color", "#FFFFFF")
highlight_color_hex = st.sidebar.color_picker("Highlight Color", "#FFFF00") # Default Yellow

# Helper to convert Hex to RGBA
def hex_to_rgba(hex_str):
    h = hex_str.lstrip('#')
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4)) + (255,)

NORMAL_COLOR = hex_to_rgba(normal_color_hex)
HIGHLIGHT_COLOR = hex_to_rgba(highlight_color_hex)
SHADOW_COLOR = (0, 0, 0, 220)

# =========================
# DRAWING LOGIC
# =========================

def get_wrapped_text(text, font, max_width):
    lines = []
    words = text.split(' ')
    current_line = []
    for word in words:
        test_line = ' '.join(current_line + [word])
        bbox = font.getbbox(test_line)
        if (bbox[2] - bbox[0]) <= max_width:
            current_line.append(word)
        else:
            lines.append(' '.join(current_line))
            current_line = [word]
    lines.append(' '.join(current_line))
    return lines

def draw_styled_subtitles(frame, timestamp, segments, position):
    h, w, _ = frame.shape
    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
    draw = ImageDraw.Draw(pil_img)
    
    try:
        font = ImageFont.truetype(FONTS[font_style], font_size)
    except:
        font = ImageFont.load_default()

    active_segment = None
    for segment in segments:
        if segment['start'] <= timestamp <= segment['end']:
            active_segment = segment
            break

    if active_segment:
        words = active_segment.get('words', [])
        max_w = w * 0.90 # 90% width for better use of space
        full_phrase = active_segment['text'].strip()
        wrapped_lines = get_wrapped_text(full_phrase, font, max_w)
        
        # Calculate height for positioning
        line_spacing = font_size // 4
        total_text_h = len(wrapped_lines) * (font_size + line_spacing)
        
        if position == "Top":
            start_y = 60
        elif position == "Middle":
            start_y = (h // 2) - (total_text_h // 2)
        else:
            start_y = h - total_text_h - 80

        word_idx = 0
        for i, line in enumerate(wrapped_lines):
            line_words = line.split()
            line_bbox = draw.textbbox((0, 0), line, font=font)
            line_w = line_bbox[2] - line_bbox[0]
            current_x = (w - line_w) // 2
            current_y = start_y + (i * (font_size + line_spacing))

            for word_str in line_words:
                if word_idx < len(words):
                    word_data = words[word_idx]
                    is_active = word_data['start'] <= timestamp <= word_data['end']
                    fill_color = HIGHLIGHT_COLOR if is_active else NORMAL_COLOR
                    
                    # Transparent Background Shadow
                    draw.text((current_x+2, current_y+2), word_str, font=font, fill=SHADOW_COLOR)
                    # Main Text
                    draw.text((current_x, current_y), word_str, font=font, fill=fill_color)
                    
                    word_w_bbox = draw.textbbox((0, 0), word_str + " ", font=font)
                    current_x += (word_w_bbox[2] - word_w_bbox[0])
                    word_idx += 1

    return cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)

# =========================
# VIDEO PROCESSING
# =========================

def process_video(input_path, output_path, position, language_code):
    st.info(f"AI Syncing Word Timestamps for {selected_lang}...")
    result = model.transcribe(input_path, language=language_code, word_timestamps=True)
    
    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    temp_fd, silent_path = tempfile.mkstemp(suffix=".mp4")
    os.close(temp_fd)
    out = cv2.VideoWriter(silent_path, fourcc, fps, (width, height))

    frame_count = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    progress = st.progress(0)

    while True:
        ret, frame = cap.read()
        if not ret: break
        
        current_time = frame_count / fps
        frame = draw_styled_subtitles(frame, current_time, result['segments'], position)
        out.write(frame)
        
        frame_count += 1
        if frame_count % 30 == 0:
            progress.progress(min(frame_count / total_frames, 1.0))

    cap.release()
    out.release()

    # Audio Merge with MoviePy
    with VideoFileClip(input_path) as original:
        with VideoFileClip(silent_path) as processed:
            final = processed.with_audio(original.audio) # MoviePy 2.0+ syntax
            final.write_videofile(output_path, codec="libx264", audio_codec="aac")
    
    if os.path.exists(silent_path): os.remove(silent_path)

# =========================
# MAIN APP
# =========================
st.title("🎬 AI Video Subtitle Generator")
st.write("Professional synchronization with word-level highlighting.")

uploaded = st.file_uploader("Upload Video File", type=["mp4", "mov", "avi"])

if uploaded and st.button("Generate Final Video"):
    with st.spinner("Processing... This involves AI transcription and frame drawing."):
        t_dir = tempfile.mkdtemp()
        in_p = os.path.join(t_dir, "input.mp4")
        out_p = os.path.join(t_dir, "final_output.mp4")
        
        with open(in_p, "wb") as f:
            f.write(uploaded.read())
            
        process_video(in_p, out_p, text_pos, lang_map[selected_lang])
        
        st.video(out_p)
        with open(out_p, "rb") as f:
            st.download_button("⬇️ Download Result", f, file_name="synced_video.mp4")