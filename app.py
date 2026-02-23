import streamlit as st
import cv2
import av
from fer import FER
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase

st.set_page_config(layout="wide")

# --------------------------
# SESSION STATE
# --------------------------
if "emotion" not in st.session_state:
    st.session_state.emotion = "neutral"

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

detector = FER(mtcnn=False)


# --------------------------
# VIDEO PROCESSOR
# --------------------------
class EmotionProcessor(VideoTransformerBase):

    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")

        # Mirror fix
        img = cv2.flip(img, 1)

        emotions = detector.detect_emotions(img)

        if emotions:
            x, y, w, h = emotions[0]["box"]

            cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)

            emotion = max(
                emotions[0]["emotions"],
                key=emotions[0]["emotions"].get
            )

            st.session_state.emotion = emotion

            cv2.putText(
                img,
                emotion,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        return img


# --------------------------
# LAYOUT
# --------------------------
left, right = st.columns([4, 1])

with right:
    st.markdown("### 📷 Live Camera")

    webrtc_streamer(
        key="emotion-camera",
        video_processor_factory=EmotionProcessor
    )


with left:
    st.title("🤖 Emotion Friend")

    st.write(f"Detected Emotion: **{st.session_state.emotion}**")

    # Show chat history
    for chat in st.session_state.chat_history:
        st.write(chat)

    user_input = st.text_input("Talk to me...")

    if st.button("Send"):
        if user_input:

            emotion = st.session_state.emotion

            if emotion == "happy":
                bot_reply = "You seem happy! 😊 What made you smile?"
            elif emotion == "sad":
                bot_reply = "I'm here for you 💙 Want to talk about it?"
            elif emotion == "angry":
                bot_reply = "Let's take a deep breath together 😌"
            elif emotion == "surprise":
                bot_reply = "That looks surprising 😮 Tell me more!"
            elif emotion == "fear":
                bot_reply = "You’re safe here. What’s worrying you?"
            else:
                bot_reply = "Tell me more about your day 🙂"

            st.session_state.chat_history.append(f"🧑 You: {user_input}")
            st.session_state.chat_history.append(f"🤖 Bot: {bot_reply}")
