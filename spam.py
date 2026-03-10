# spam.py
# ===============================================================
# 📧 SPAM EMAIL DETECTION + Streamlit UI generator (single file)
# ===============================================================
import sys, os, re, pickle, warnings
warnings.filterwarnings("ignore")

# ------------------ Imports ------------------
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
from tqdm.notebook import tqdm

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from pathlib import Path

# ------------------ Config ------------------
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

MAX_VOCAB = 10000
MAX_LEN = 128
EMBED_DIM = 128
BATCH_SIZE = 32
EPOCHS = 4
TEST_SIZE = 0.15

MODEL_DIR = Path("model")
TOKENIZER_PATH = Path("tokenizer.pkl")
MODEL_DIR.mkdir(exist_ok=True)

# ------------------ Dataset Load ------------------
local_path = Path("spam.csv")
if local_path.exists():
    print("📂 Found local spam.csv — loading it.")
    df = pd.read_csv(local_path, encoding="latin-1", low_memory=False)
else:
    print("🌐 No spam.csv found, downloading sample dataset...")
    url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
    df = pd.read_csv(url, sep='\t', header=0, names=['label','text'])

df.columns = [c.lower().strip() for c in df.columns]
if 'text' not in df.columns or 'label' not in df.columns:
    df = df.iloc[:, :2]
    df.columns = ['label', 'text']

# ------------------ Text Cleaning ------------------
def clean_text(s):
    if not isinstance(s, str):
        return ""
    s = s.lower()
    s = re.sub(r"<.*?>", " ", s)
    s = re.sub(r"http\S+|www\S+|@\S+", " ", s)
    s = re.sub(r"[^a-z0-9\s']", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def map_label(x):
    return 1 if str(x).lower().strip() in ('spam','1','true','t','yes','y') else 0

df['text'] = df['text'].astype(str).apply(clean_text)
df['label'] = df['label'].apply(map_label)
df = df[df['text'].str.strip() != ""].reset_index(drop=True)

print(f"📊 Total Samples: {len(df)}")
print(df.head())

# ------------------ Split Data ------------------
X = df['text'].values
y = df['label'].values

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=SEED, stratify=y_temp)

print(f"Training: {len(X_train)} | Validation: {len(X_val)} | Test: {len(X_test)}")

# ------------------ Tokenization ------------------
tokenizer = Tokenizer(num_words=MAX_VOCAB, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train)

def seq_pad(texts):
    return pad_sequences(
        tokenizer.texts_to_sequences(texts),
        maxlen=MAX_LEN,
        padding='post',
        truncating='post'
    )

X_train_pad = seq_pad(X_train)
X_val_pad = seq_pad(X_val)
X_test_pad = seq_pad(X_test)

# Save tokenizer
with open(TOKENIZER_PATH, 'wb') as f:
    pickle.dump({'tokenizer': tokenizer, 'max_len': MAX_LEN}, f)

# ------------------ Build Bi-LSTM Model ------------------
vocab_size = min(MAX_VOCAB, len(tokenizer.word_index) + 1)

model = Sequential([
    Embedding(input_dim=vocab_size, output_dim=EMBED_DIM, input_length=MAX_LEN),
    Bidirectional(LSTM(64)),
    Dropout(0.5),
    Dense(32, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
model.summary()

# ------------------ Train Model ------------------
callbacks = [
    EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
    ModelCheckpoint(str(MODEL_DIR / "best_model.keras"), save_best_only=True)
]

history = model.fit(
    X_train_pad, y_train,
    validation_data=(X_val_pad, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1
)

# ------------------ Evaluate ------------------
loss, acc = model.evaluate(X_test_pad, y_test, verbose=0)
print(f"🎯 Test Accuracy: {acc:.4f} | Test Loss: {loss:.4f}")

# ------------------ Save Model ------------------
model.save(MODEL_DIR / "spam_bilstm_model.keras")
print("\n💾 Model saved successfully to:", MODEL_DIR / "spam_bilstm_model.keras")

# ------------------ Streamlit App Code Generator ------------------
streamlit_code = r'''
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
'''

with open("streamlit_app.py", "w", encoding="utf-8") as f:
    f.write(streamlit_code)

print("\n🚀 Streamlit App written to streamlit_app.py")
print("Run it with: streamlit run streamlit_app.py")
