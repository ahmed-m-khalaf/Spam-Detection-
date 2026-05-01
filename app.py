#!/usr/bin/env python3
"""
app.py - Spam Detection - Premium GUI Application
==================================================
Tkinter GUI matching the project requirements:
  - One input text box
  - One "Process" button
  - Five output text boxes (one per algorithm)
"""

import os
import pickle
import tkinter as tk
from tkinter import messagebox, font

from preprocessor import TextPreprocessor

# -- Configuration --
MODELS_DIR = "models"
MODEL_NAMES = [
    "Logistic Regression",
    "Naive Bayes",
    "Random Forest",
    "SVM",
    "Neural Network",
]
MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Naive Bayes":         "naive_bayes.pkl",
    "Random Forest":       "random_forest.pkl",
    "SVM":                 "svm.pkl",
    "Neural Network":      "neural_network.pkl",
}

# -- Premium Theme (Dark Mode) --
COLORS = {
    "bg":         "#0f172a",    # Dark slate
    "card":       "#1e293b",    # Lighter slate
    "accent":     "#3b82f6",    # Blue
    "accent_h":   "#60a5fa",    # Light blue
    "text":       "#f8fafc",    # White-ish
    "text_dim":   "#94a3b8",    # Muted blue-grey
    "border":     "#334155",    # Slate border
    "input_bg":   "#0f172a",    # Deep dark
    "result_bg":  "#fffbeb",    # Very light yellow (matches screenshot)
    "result_brd": "#fde68a",    # Gold border
    "green":      "#22c55e",    # Success
    "red":        "#ef4444",    # Error
}

FONT_FAMILY = "Segoe UI"

class SpamDetectorApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("AI Spam Message Detector")
        self.configure(bg=COLORS["bg"])
        
        # Window size & centering
        w, h = 800, 720
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        self.geometry(f"{w}x{h}+{(sw-w)//2}+{(sh-h)//2}")
        self.minsize(700, 650)

        # Preprocessor & Models
        self.preprocessor = TextPreprocessor()
        self.models = {}
        self._load_assets()

        # Build UI
        self._setup_styles()
        self._build_ui()

    def _setup_styles(self):
        self.title_font = font.Font(family=FONT_FAMILY, size=24, weight="bold")
        self.label_font = font.Font(family=FONT_FAMILY, size=11, weight="bold")
        self.text_font  = font.Font(family=FONT_FAMILY, size=12)
        self.btn_font   = font.Font(family=FONT_FAMILY, size=12, weight="bold")

    def _load_assets(self):
        """Check for and load pickle files."""
        pp_path = os.path.join(MODELS_DIR, "preprocessor.pkl")
        if not os.path.exists(pp_path):
            messagebox.showerror("System Error", 
                "Models not found!\n\nPlease run 'python train_models.py' first.")
            self.destroy()
            return

        try:
            self.preprocessor.load(pp_path)
            for name, fname in MODEL_FILES.items():
                path = os.path.join(MODELS_DIR, fname)
                with open(path, "rb") as f:
                    self.models[name] = pickle.load(f)
        except Exception as e:
            messagebox.showerror("Load Error", f"Failed to load models: {e}")
            self.destroy()

    def _build_ui(self):
        # Header
        header = tk.Frame(self, bg=COLORS["card"], pady=20)
        header.pack(fill="x")
        
        tk.Label(header, text="Spam Detection System", font=self.title_font, 
                 fg=COLORS["text"], bg=COLORS["card"]).pack()
        tk.Label(header, text="Unified 5-Model Multi-Algorithm Analysis", font=(FONT_FAMILY, 10),
                 fg=COLORS["accent_h"], bg=COLORS["card"]).pack()

        # Main Container
        main_frame = tk.Frame(self, bg=COLORS["bg"], padx=40, pady=25)
        main_frame.pack(fill="both", expand=True)

        # --- Input Section (matches screenshot layout) ---
        input_container = tk.Frame(main_frame, bg=COLORS["bg"])
        input_container.pack(fill="x", pady=(0, 30))

        tk.Label(input_container, text="Input Message:", font=self.label_font,
                 fg=COLORS["text_dim"], bg=COLORS["bg"]).pack(anchor="w", pady=(0, 8))

        input_row = tk.Frame(input_container, bg=COLORS["bg"])
        input_row.pack(fill="x")

        # Text Area with Border
        text_wrapper = tk.Frame(input_row, bg=COLORS["border"], padx=1, pady=1)
        text_wrapper.pack(side="left", fill="both", expand=True)
        
        self.input_box = tk.Text(text_wrapper, height=4, font=self.text_font,
                                 bg=COLORS["input_bg"], fg=COLORS["text"],
                                 relief="flat", padx=10, pady=10,
                                 insertbackground="white", undo=True)
        self.input_box.pack(fill="both", expand=True)

        # Buttons on the right
        btn_col = tk.Frame(input_row, bg=COLORS["bg"], padx=15)
        btn_col.pack(side="right", fill="y")

        self.process_btn = tk.Button(btn_col, text="Process", command=self._process,
                                     font=self.btn_font, bg=COLORS["accent"], fg="white",
                                     activebackground=COLORS["accent_h"], activeforeground="white",
                                     relief="flat", cursor="hand2", width=12, pady=8)
        self.process_btn.pack(side="top", pady=(0, 10))

        tk.Button(btn_col, text="Clear", command=self._clear,
                  font=(FONT_FAMILY, 10), bg=COLORS["card"], fg=COLORS["text_dim"],
                  activebackground=COLORS["border"], activeforeground="white",
                  relief="flat", cursor="hand2", width=12).pack(side="top")

        # --- Results Section ---
        results_label = tk.Label(main_frame, text="Classification Results (5 Models):", 
                                 font=self.label_font, fg=COLORS["text_dim"], bg=COLORS["bg"])
        results_label.pack(anchor="w", pady=(10, 15))

        self.result_entries = {}
        for name in MODEL_NAMES:
            row = tk.Frame(main_frame, bg=COLORS["bg"], pady=6)
            row.pack(fill="x")

            # Algorithm Name
            tk.Label(row, text=f"{name}:", font=(FONT_FAMILY, 10, "bold"),
                     fg=COLORS["text"], bg=COLORS["bg"], width=20, anchor="w").pack(side="left")

            # Result Box (Styled like the screenshot)
            entry_wrapper = tk.Frame(row, bg=COLORS["result_brd"], padx=1, pady=1)
            entry_wrapper.pack(side="left", fill="x", expand=True)

            entry = tk.Entry(entry_wrapper, font=(FONT_FAMILY, 11, "bold"),
                             bg=COLORS["result_bg"], fg=COLORS["bg"],
                             relief="flat", justify="center", state="readonly",
                             readonlybackground=COLORS["result_bg"])
            entry.pack(fill="x", ipady=8)
            self.result_entries[name] = entry

        # Footer / Status
        self.status_var = tk.StringVar(value="Ready for analysis")
        status_bar = tk.Label(self, textvariable=self.status_var, font=(FONT_FAMILY, 9),
                              fg=COLORS["text_dim"], bg=COLORS["card"], pady=5, padx=10, anchor="w")
        status_bar.pack(side="bottom", fill="x")

    def _clear(self):
        self.input_box.delete("1.0", "end")
        for entry in self.result_entries.values():
            entry.config(state="normal")
            entry.delete(0, "end")
            entry.config(state="readonly")
        self.status_var.set("Cleared")

    def _process(self):
        text = self.input_box.get("1.0", "end").strip()
        if not text:
            messagebox.showwarning("Empty Input", "Please enter a message to analyze.")
            return

        self.status_var.set("Analyzing text...")
        self.update_idletasks()

        try:
            # Transform input
            X_vec = self.preprocessor.transform([text])

            for name in MODEL_NAMES:
                model = self.models[name]
                pred = model.predict(X_vec)[0]
                label = "SPAM" if pred == 1 else "NORMAL"
                
                # Probability (if available)
                conf_str = ""
                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(X_vec)[0]
                    conf_str = f" ({proba[pred]:.1%})"
                elif hasattr(model, "decision_function"):
                    # For LinearSVC, we can show the score
                    score = model.decision_function(X_vec)[0]
                    conf_str = " (High)" if abs(score) > 0.5 else " (Low)"

                color = COLORS["red"] if pred == 1 else COLORS["green"]
                
                entry = self.result_entries[name]
                entry.config(state="normal")
                entry.delete(0, "end")
                entry.insert(0, f"{label}{conf_str}")
                entry.config(state="readonly", readonlybackground=COLORS["result_bg"], fg=color)

            self.status_var.set("Analysis complete.")
        except Exception as e:
            messagebox.showerror("Processing Error", str(e))
            self.status_var.set("Error occurred")

if __name__ == "__main__":
    app = SpamDetectorApp()
    app.mainloop()

