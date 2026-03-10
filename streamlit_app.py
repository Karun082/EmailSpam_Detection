
import streamlit as st
import pickle, re
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

MODEL_PATH = "model/spam_bilstm_model.keras"
TOKENIZER_PATH = "tokenizer.pkl"

@st.cache_resource
def load_all():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(TOKENIZER_PATH, "rb") as f:
        saved = pickle.load(f)
    tokenizer = saved["tokenizer"]
    max_len = saved.get("max_len", 128)
    return model, tokenizer, max_len

model, tokenizer, MAX_LEN = load_all()

def clean_text(s):
    s = s.lower()
    s = re.sub(r"<.*?>", " ", s)
    s = re.sub(r"http\S+|www\S+|@\S+", " ", s)
    s = re.sub(r"[^a-z0-9\s']", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def predict_message(text):
    cleaned = clean_text(text)
    seq = tokenizer.texts_to_sequences([cleaned])
    pad = pad_sequences(seq, maxlen=MAX_LEN, padding='post')
    prob = float(model.predict(pad)[0][0])
    label = "SPAM" if prob >= 0.5 else "HAM"
    return label, prob

st.set_page_config(page_title="📧 Spam Detector", page_icon="🚨")
st.title("📧 Spam Detector (Bi-LSTM)")
st.write("Deep Learning based Spam Classification")

input_text = st.text_area("Enter message:", height=150)

if st.button("Detect"):
    if input_text.strip() == "":
        st.warning("Enter some text!")
    else:
        label, prob = predict_message(input_text)
        if label == "SPAM":
            st.error(f"🚨 SPAM detected! (Confidence={prob:.4f})")
        else:
            st.success(f"🟢 Safe message (HAM). (Confidence={prob:.4f})")
