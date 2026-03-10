# 📧 Spam Email Detector — Bi-LSTM Deep Learning Model

A deep learning-based spam/ham classifier built with a Bidirectional LSTM (Bi-LSTM) model, trained on SMS/email data and served through an interactive Streamlit web app.

---

## 🚀 Demo

> Enter any message into the web app and instantly classify it as **SPAM** 🚨 or **HAM** ✅ with a confidence score.

---

## 🧠 Model Architecture

| Layer | Details |
|---|---|
| Embedding | Vocab size: 10,000 · Dim: 128 · MaxLen: 128 |
| Bidirectional LSTM | 64 units |
| Dropout | 0.5 |
| Dense | 32 units · ReLU |
| Dropout | 0.3 |
| Output | 1 unit · Sigmoid |

- **Loss:** Binary Crossentropy  
- **Optimizer:** Adam  
- **Early Stopping:** Monitors `val_loss`, patience = 3

---

## 📁 Project Structure

```
spam-detector/
├── spam.csv                  # Training dataset
├── spam.py                   # Model training script
├── streamlit_app.py          # Streamlit web app
├── tokenizer.pkl             # Saved tokenizer + max_len
├── model/
│   ├── spam_bilstm_model.keras   # Trained model
│   └── best_model.keras          # Best checkpoint
└── README.md
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/spam-detector.git
cd spam-detector
```

### 2. Install dependencies

```bash
pip install tensorflow scikit-learn pandas numpy streamlit tqdm matplotlib
```

> Python 3.8+ recommended.

---

## 🏋️ Train the Model

Make sure `spam.csv` is in the project root, then run:

```bash
python spam.py
```

This will:
- Load and preprocess the dataset
- Tokenize and pad sequences
- Train the Bi-LSTM model
- Save the model to `model/spam_bilstm_model.keras`
- Save the tokenizer to `tokenizer.pkl`
- Generate `streamlit_app.py`

### Dataset Format

The CSV should have at minimum two columns: `label` and `text`.

| label | text |
|---|---|
| spam | Congratulations! You've won a free prize... |
| ham | Hey, are we still meeting at 6? |

Labels can be `spam`/`ham`, `1`/`0`, `true`/`false`, `yes`/`no`.

---

## 🌐 Run the Web App

After training, launch the Streamlit app:

```bash
streamlit run streamlit_app.py
```

Then open your browser at `http://localhost:8501`.

> **Note:** The `model/` folder and `tokenizer.pkl` must exist before running the app. Train the model first.

---

## 📊 Training Configuration

| Parameter | Value |
|---|---|
| Max Vocabulary | 10,000 |
| Max Sequence Length | 128 |
| Embedding Dimension | 128 |
| Batch Size | 32 |
| Max Epochs | 4 |
| Test Split | 15% |
| Random Seed | 42 |

---

## 🧹 Text Preprocessing

All messages go through the following cleaning pipeline:

1. Lowercase conversion
2. HTML tag removal
3. URL, mention (`@user`) stripping
4. Non-alphanumeric character removal
5. Whitespace normalization

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `tensorflow` | Model building & training |
| `scikit-learn` | Train/test split, metrics |
| `pandas` / `numpy` | Data handling |
| `streamlit` | Web UI |
| `tqdm` | Progress bars |
| `matplotlib` | Plotting |

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

## 🙌 Acknowledgements

- Dataset: [UCI SMS Spam Collection](https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection)
- Built with [TensorFlow/Keras](https://www.tensorflow.org/) and [Streamlit](https://streamlit.io/)
