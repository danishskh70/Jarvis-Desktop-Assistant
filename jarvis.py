import os
import queue
import re
import threading

import customtkinter as ctk
import pyttsx3
from google import genai
from dotenv import load_dotenv

# Load API key from .env
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file!")

MODEL = "gemini-3.5-flash-lite"
MAX_HISTORY = 9  # odd: window always starts with a user message

# ---------------- Voice Function ----------------
voice_enabled = True
speech_queue = queue.Queue()

def speech_worker():
    engine = pyttsx3.init()
    while True:
        text = speech_queue.get()
        if voice_enabled:
            engine.say(text)
            engine.runAndWait()

def speak(text):
    if voice_enabled and text.strip():
        speech_queue.put(text)

# ---------------- Context Memory ----------------
history = []

# ---------------- Gemini SDK Client ----------------
client = genai.Client(api_key=GEMINI_API_KEY)

# ---------------- Fetch AI Response ----------------
ui_queue = queue.Queue()

def fetch_response(query):
    history.append({"role": "user", "parts": [{"text": query}]})
    ui_queue.put(f"User: {query}\n\nJarvis: ")
    answer, pending = "", ""

    try:
        for chunk in client.models.generate_content_stream(
            model=MODEL, contents=history[-MAX_HISTORY:]
        ):
            piece = chunk.text or ""
            answer += piece
            pending += piece
            ui_queue.put(piece)

            # Speak finished sentences while the rest is still arriving
            *sentences, pending = re.split(r"(?<=[.!?])\s+", pending)
            for sentence in sentences:
                speak(sentence)

        if not answer.strip():
            raise ValueError("empty response")

        speak(pending)
        history.append({"role": "model", "parts": [{"text": answer}]})
        ui_queue.put("\n\n")

    except Exception as e:
        history.pop()  # keep user/model turns alternating
        ui_queue.put(f"An error occurred: {e}\n\n")

    finally:
        ui_queue.put(None)  # done

# ---------------- GUI ----------------
busy = False

def poll_ui():
    # Only the main thread touches widgets
    global busy
    while not ui_queue.empty():
        text = ui_queue.get()
        if text is None:
            busy = False
            submit_btn.configure(state='normal')
            continue
        output_text.configure(state='normal')
        output_text.insert(ctk.END, text)
        output_text.see(ctk.END)
        output_text.configure(state='disabled')
    root.after(50, poll_ui)

def on_submit(event=None):
    global busy
    query = entry.get().strip()
    if not query or busy:
        return
    busy = True
    submit_btn.configure(state='disabled')
    entry.delete(0, ctk.END)
    threading.Thread(target=fetch_response, args=(query,), daemon=True).start()

def toggle_voice():
    global voice_enabled
    voice_enabled = not voice_enabled
    btn_voice.configure(text="🔊" if voice_enabled else "🔇")

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")

root = ctk.CTk()
root.title("AI Gemini Jarvis")
root.geometry("900x650")

output_text = ctk.CTkTextbox(root, height=35, width=105, wrap="word")
output_text.pack(padx=10, pady=(10,0), fill='both', expand=True)
output_text.configure(state='disabled')

input_frame = ctk.CTkFrame(root, height=80)
input_frame.pack(side='bottom', fill='x', padx=10, pady=10)

entry = ctk.CTkEntry(input_frame, placeholder_text="Ask Jarvis anything...", width=650, height=45, corner_radius=20)
entry.pack(side='left', padx=(10,5), pady=10)
entry.bind("<Return>", on_submit)

submit_btn = ctk.CTkButton(input_frame, text="Ask", width=80, height=45, corner_radius=20, command=on_submit)
submit_btn.pack(side='left', padx=5, pady=10)

btn_voice = ctk.CTkButton(input_frame, text="🔊", width=60, height=45, corner_radius=20, command=toggle_voice)
btn_voice.pack(side='left', padx=5, pady=10)

threading.Thread(target=speech_worker, daemon=True).start()
poll_ui()
root.mainloop()
