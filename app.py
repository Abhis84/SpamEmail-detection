import argparse
from datetime import datetime
from pathlib import Path
import random
import sys
import tkinter as tk
from tkinter import messagebox

import joblib

from text_utils import analyze_phishing, clean_text

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "spam_model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"
HISTORY_PATH = BASE_DIR / "history.txt"

SAMPLE_EMAILS = [
    "Congratulations! You won $5000 cash prize. Click now!",
    "Meeting tomorrow at 10 AM in lab 3.",
    "Your bank account has been suspended. Verify immediately.",
    "Let's complete the project today.",
    "Claim your lottery prize now!",
    "Amazon order delivered successfully.",
]


def load_artifacts():
    """Load the trained spam classifier and TF-IDF vectorizer."""
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        raise FileNotFoundError(
            "Model files not found. Run 'python train_model.py' first to generate "
            f"'{MODEL_PATH.name}' and '{VECTORIZER_PATH.name}'."
        )
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


def load_counts_from_history() -> tuple[int, int]:
    """Read cumulative spam/ham counts from history.txt if it exists."""
    if not HISTORY_PATH.exists():
        return 0, 0
    spam = 0
    ham = 0
    try:
        with open(HISTORY_PATH, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                stripped = line.strip()
                if stripped == "Result: SPAM":
                    spam += 1
                elif stripped == "Result: HAM":
                    ham += 1
    except OSError:
        return 0, 0
    return spam, ham


def classify_email(email_text: str, model, vectorizer) -> dict:
    """Classify an email using the ML model and phishing heuristics."""
    cleaned = clean_text(email_text)
    vector = vectorizer.transform([cleaned])
    prediction = int(model.predict(vector)[0])
    probability = model.predict_proba(vector)[0]
    confidence = float(max(probability) * 100.0)
    phishing_detected, phishing_reasons = analyze_phishing(email_text)

    return {
        "prediction": prediction,
        "label": "SPAM" if prediction == 1 else "HAM",
        "confidence": confidence,
        "phishing": phishing_detected,
        "phishing_reasons": phishing_reasons,
    }


def save_history(email_text: str, result: dict) -> None:
    """Append classification result to history.txt using UTF-8."""
    with open(HISTORY_PATH, "a", encoding="utf-8") as file:
        file.write(f"\n[{datetime.now()}]\n")
        file.write(email_text.strip() + "\n")
        file.write(f"Result: {result['label']}\n")
        file.write(f"Confidence: {result['confidence']:.2f}%\n")
        if result["phishing"]:
            reasons = ", ".join(result["phishing_reasons"])
            file.write(f"Phishing Alert: {reasons}\n")
        file.write("---\n")


def run_gui(model, vectorizer) -> int:
    """Launch the Tkinter desktop GUI."""
    spam_count, ham_count = load_counts_from_history()

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(
            f"Cannot start GUI (no display available): {exc}\n"
            "Tip: Run with --text \"Your email text\" to classify from the terminal.",
            file=sys.stderr,
        )
        return 1

    root.title("Advanced Spam Detection System")
    root.geometry("950x750")
    root.configure(bg="#0f172a")

    def detect_email():
        nonlocal spam_count, ham_count
        email = text_box.get("1.0", "end-1c")
        if email.strip() == "":
            messagebox.showwarning("Warning", "Please enter an email.")
            return

        result = classify_email(email, model, vectorizer)

        if result["prediction"] == 1:
            spam_count += 1
            result_label.config(text="SPAM EMAIL DETECTED", fg="red")
        elif result["phishing"]:
            ham_count += 1
            result_label.config(
                text="SUSPICIOUS EMAIL (POSSIBLE PHISHING)",
                fg="orange",
            )
        else:
            ham_count += 1
            result_label.config(text="SAFE EMAIL (HAM)", fg="lime")

        confidence_label.config(text=f"Confidence: {result['confidence']:.2f}%")

        if result["phishing"]:
            reasons = ", ".join(result["phishing_reasons"][:4])
            phishing_label.config(
                text=f"Possible Phishing Attempt ({reasons})",
                fg="orange",
            )
        else:
            phishing_label.config(
                text="No phishing indicators detected",
                fg="cyan",
            )

        stats_label.config(text=f"Spam: {spam_count}     Ham: {ham_count}")
        save_history(email, result)

    def clear_text():
        text_box.delete("1.0", tk.END)
        result_label.config(text="")
        confidence_label.config(text="")
        phishing_label.config(text="")

    def random_email():
        email = random.choice(SAMPLE_EMAILS)
        text_box.delete("1.0", tk.END)
        text_box.insert(tk.END, email)

    heading = tk.Label(
        root,
        text="AI Spam & Phishing Detector",
        font=("Arial", 28, "bold"),
        bg="#0f172a",
        fg="cyan",
    )
    heading.pack(pady=20)

    sub = tk.Label(
        root,
        text="Machine Learning Based Email Security System",
        font=("Arial", 14),
        bg="#0f172a",
        fg="white",
    )
    sub.pack()

    text_box = tk.Text(
        root,
        height=14,
        width=85,
        font=("Arial", 12),
        bg="#e2e8f0",
    )
    text_box.pack(pady=20)

    button_frame = tk.Frame(root, bg="#0f172a")
    button_frame.pack()

    detect_btn = tk.Button(
        button_frame,
        text="Detect Email",
        font=("Arial", 14, "bold"),
        bg="orange",
        fg="black",
        padx=15,
        pady=10,
        command=detect_email,
    )
    detect_btn.grid(row=0, column=0, padx=10)

    clear_btn = tk.Button(
        button_frame,
        text="Clear",
        font=("Arial", 14, "bold"),
        bg="red",
        fg="white",
        padx=15,
        pady=10,
        command=clear_text,
    )
    clear_btn.grid(row=0, column=1, padx=10)

    random_btn = tk.Button(
        button_frame,
        text="Random Email",
        font=("Arial", 14, "bold"),
        bg="green",
        fg="white",
        padx=15,
        pady=10,
        command=random_email,
    )
    random_btn.grid(row=0, column=2, padx=10)

    result_label = tk.Label(
        root,
        text="",
        font=("Arial", 22, "bold"),
        bg="#0f172a",
    )
    result_label.pack(pady=15)

    confidence_label = tk.Label(
        root,
        text="",
        font=("Arial", 18),
        bg="#0f172a",
        fg="white",
    )
    confidence_label.pack()

    phishing_label = tk.Label(
        root,
        text="",
        font=("Arial", 16, "bold"),
        bg="#0f172a",
    )
    phishing_label.pack(pady=10)

    stats_label = tk.Label(
        root,
        text=f"Spam: {spam_count}     Ham: {ham_count}",
        font=("Arial", 18),
        bg="#0f172a",
        fg="cyan",
    )
    stats_label.pack(pady=12)

    footer = tk.Label(
        root,
        text="ML Mini Project | Linux GUI Based System",
        font=("Arial", 12),
        bg="#0f172a",
        fg="gray",
    )
    footer.pack(side="bottom", pady=15)

    root.mainloop()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="AI Spam & Phishing Detector")
    parser.add_argument(
        "--text",
        type=str,
        help="Classify a single message in the terminal without opening the GUI.",
    )
    args = parser.parse_args()

    try:
        model, vectorizer = load_artifacts()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.text is not None:
        if not args.text.strip():
            print("Error: --text must not be empty.", file=sys.stderr)
            return 1
        result = classify_email(args.text, model, vectorizer)
        print(f"Result: {result['label']} ({result['confidence']:.2f}% confidence)")
        if result["phishing"]:
            print(f"Phishing Alert: {', '.join(result['phishing_reasons'])}")
        else:
            print("Phishing Alert: None")
        return 0

    return run_gui(model, vectorizer)


if __name__ == "__main__":
    raise SystemExit(main())
