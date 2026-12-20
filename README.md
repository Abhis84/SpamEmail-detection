# AI Spam & Phishing Detector

A Python machine learning desktop and CLI application that uses TF-IDF and Naive Bayes to classify messages as **SPAM** or **HAM** and flag potential phishing indicators.

## Features

- **ML Spam Classification**: Trains `MultinomialNB` and `LogisticRegression` on `spam.csv` using TF-IDF (`ngram_range=(1, 2)`), selecting the best model by Spam F1-score.
- **Phishing Detection**: Flags whole-word phishing keywords, zero-width character obfuscation, IP-based URLs, URL shorteners, and `@`-obfuscated URLs.
- **Desktop GUI & CLI**: Includes a Tkinter GUI (`app.py`) with sample emails, confidence scores, persistent spam/ham counters, and UTF-8 logging to `history.txt`, plus a headless `--text` CLI mode.

## Project Structure

- `app.py` — Tkinter desktop GUI and `--text` CLI entrypoint
- `train_model.py` — Data preprocessing, model training/evaluation, and artifact export (`spam_model.pkl`, `vectorizer.pkl`)
- `text_utils.py` — Shared text normalization (`clean_text`) and phishing heuristics (`analyze_phishing`)
- `test_spam_detector.py` — Unit tests for preprocessing, phishing detection, and classification
- `spam.csv` — Labeled spam/ham dataset
- `requirements.txt` — Python dependencies (`pandas`, `scikit-learn`, `joblib`)

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Usage

**Train the model:**
```bash
.venv/bin/python train_model.py
```

**Run the desktop GUI:**
```bash
.venv/bin/python app.py
```

**Classify a message from the terminal:**
```bash
.venv/bin/python app.py --text "Your bank account has been suspended. Verify immediately."
```

**Run tests:**
```bash
.venv/bin/python -m unittest -v test_spam_detector.py
```
