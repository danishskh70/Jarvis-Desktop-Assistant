import json
import math
import os
import queue
import re
import signal
import subprocess
import sys
import tempfile
import threading
from datetime import datetime

import customtkinter as ctk
import edge_tts
from google import genai
from dotenv import load_dotenv

# Reuse the skill's Wikipedia fetcher
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "skill", "scripts"))
import wiki

# Load API key from .env
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file!")

MODEL = "gemini-3.5-flash-lite"
MAX_HISTORY = 19  # odd: window always starts with a user message
VOICE = "en-GB-RyanNeural"  # list others: edge-tts --list-voices
SYSTEM = (
    "You are Jarvis, a calm voice assistant. Your replies are spoken aloud. "
    "Answer in one to three short sentences, plain text, no markdown. "
    "Give detail or code only when asked. You cannot control the computer yet; say so if asked. "
    "Slang and jokes never change facts. "
    "Never invent news or recent events; without search results, say you do not know.\n\n"
)
PERSONA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "persona.txt")
if os.path.exists(PERSONA_FILE):
    with open(PERSONA_FILE, encoding="utf-8") as f:
        SYSTEM += f.read()

# ---------------- Voice Function ----------------
voice_enabled = True
speech_queue = queue.Queue()
player = None
speaking = False  # read by the animation

def clean_for_speech(text):
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)  # links: keep label
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"^\s*(#{1,6}|[-*+]|>)\s+", "", text)
    return re.sub(r"[*`_|#]+", " ", text).strip()

def speech_worker():
    global player, speaking
    while True:
        text = speech_queue.get()
        if not voice_enabled:
            continue
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp3") as f:
                edge_tts.Communicate(text, VOICE).save_sync(f.name)
                if voice_enabled:
                    player = subprocess.Popen(["mpg123", "-q", f.name])
                    speaking = True
                    player.wait()
        except Exception as e:
            print(f"Voice error: {e}")
        finally:
            speaking = False

def speak(text):
    text = clean_for_speech(text)
    if voice_enabled and re.search(r"\w", text):
        speech_queue.put(text)

def stop_speech():
    while not speech_queue.empty():
        speech_queue.get()
    if player and player.poll() is None:
        player.terminate()

# ---------------- Context Memory ----------------
CHAT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chats")
CURRENT_CHAT = os.path.join(CHAT_DIR, "current.json")

def load_history():
    try:
        with open(CURRENT_CHAT, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return []
    except (OSError, ValueError) as e:
        print(f"Chat file unreadable, kept as .bad: {e}")
        os.replace(CURRENT_CHAT, CURRENT_CHAT + ".bad")
        return []

def save_history():
    os.makedirs(CHAT_DIR, exist_ok=True)
    with open(CURRENT_CHAT + ".tmp", "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=1)
    os.replace(CURRENT_CHAT + ".tmp", CURRENT_CHAT)

def export_chat():
    if not history:
        return None
    os.makedirs(CHAT_DIR, exist_ok=True)
    path = os.path.join(CHAT_DIR, f"chat-{datetime.now():%Y%m%d-%H%M%S}.md")
    with open(path, "w", encoding="utf-8") as f:
        for turn in history:
            name = "You" if turn["role"] == "user" else "Jarvis"
            f.write(f"**{name}:** {turn['parts'][0]['text']}\n\n")
    return path

history = load_history()

# ---------------- Gemini SDK Client ----------------
client = genai.Client(api_key=GEMINI_API_KEY)

# ---------------- Wikipedia ----------------
QUESTION = re.compile(r"^(?:who|what)(?:'s|\s+is|\s+are|\s+was|\s+were)\s+(?:(?:a|an|the)\s+)?(.+?)[?.!]*$", re.I)
NOT_WIKI = re.compile(r"\b(my|your|this|that|it|latest|today|now|current|time|date|weather|price|news|best|difference)\b|\d\s*[-+*/x]\s*\d", re.I)

def normalize(text):
    return re.sub(r"[^a-z0-9]", "", text.lower()).rstrip("s")

def wiki_answer(query):
    """Return (summary, url) for a clear 'what/who is X' question, else None."""
    match = QUESTION.match(query)
    if not match or NOT_WIKI.search(match.group(1)):
        return None
    topic = match.group(1)
    try:
        page = wiki.fetch(topic)["query"]["pages"][0]
    except Exception:
        return None  # offline or no result: let AI answer
    title = re.sub(r"\s*\(.*?\)", "", page["title"])
    acronym = "".join(word[0] for word in re.split(r"[\s-]+", title) if word)
    if normalize(topic) not in (normalize(title), normalize(acronym)):
        return None  # wrong page is worse than no page
    intro = page.get("extract", "").split("\n")[0]
    if not intro or "may refer to" in intro:
        return None
    for _ in range(2):  # drop bracketed pronunciations, dates
        intro = re.sub(r"\s*\([^()]*\)", "", intro)
    summary = " ".join(re.split(r"(?<=[.!?])\s+(?=[A-Z])", intro)[:2])
    return summary, page["fullurl"]

# ---------------- Live Questions ----------------
LIVE = re.compile(r"\b(today|tonight|yesterday|latest|current|news|updates?|score|happen(s|ed)?|controversy|weather|price)\b", re.I)

search_enabled = True  # turned off after first failure (free keys have no quota)
NO_SEARCH = (
    "\nLive search is unavailable. For recent events, say you cannot check live, "
    "then share what you know and call it possibly outdated."
)

# ---------------- Fetch AI Response ----------------
ui_queue = queue.Queue()

def fetch_response(query):
    global search_enabled
    history.append({"role": "user", "parts": [{"text": query}]})
    ui_queue.put(("user", query))
    answer = ""

    source, summary = "AI", ""
    try:
        contents = history[-MAX_HISTORY:]
        found = wiki_answer(query)
        if found:
            summary, url = found
            source = f"Wikipedia {url}"
            # Facts from Wikipedia, wording from the persona
            contents = contents[:-1] + [{"role": "user", "parts": [{"text":
                f"{query}\n\nAnswer using only these facts:\n{summary}"}]}]

        config = {"system_instruction": SYSTEM + f"\nNow: {datetime.now():%A %d %B %Y, %H:%M}."}
        if not found and LIVE.search(query):
            if search_enabled:
                config["tools"] = [{"google_search": {}}]
                source = "AI + Google Search"
            else:
                config["system_instruction"] += NO_SEARCH
                source = "AI, no live search"

        def stream():
            nonlocal answer
            for chunk in client.models.generate_content_stream(
                model=MODEL, contents=contents, config=config,
            ):
                answer += chunk.text or ""
                ui_queue.put(("answer", f"{answer}\n\nSource: {source}"))

        try:
            stream()
        except Exception as e:
            if "tools" not in config or answer:
                raise
            print(f"Live search off: {str(e)[:80]}")
            search_enabled = False
            del config["tools"]
            config["system_instruction"] += NO_SEARCH
            source = "AI, no live search"
            stream()

        if not answer.strip():
            raise ValueError("empty response")

        speak(re.sub(r"```.*?```", "", answer, flags=re.S))  # one piece: smoother
        history.append({"role": "model", "parts": [{"text": answer}]})

    except Exception as e:
        if summary and not answer:  # AI down: still give the Wikipedia facts
            ui_queue.put(("answer", f"{summary}\n\nSource: {source}"))
            speak(summary)
            history.append({"role": "model", "parts": [{"text": summary}]})
        else:
            history.pop()  # keep user/model turns alternating
            ui_queue.put(("answer", f"{answer}\n\nAn error occurred: {e}"))

    finally:
        try:
            save_history()
        except OSError as e:
            print(f"Save failed: {e}")
        ui_queue.put(("done", ""))

# ---------------- Voice Input ----------------
recorder = None
recording_file = os.path.join(tempfile.gettempdir(), "jarvis_mic.wav")

def transcribe():
    try:
        with open(recording_file, "rb") as f:
            audio = f.read()
        response = client.models.generate_content(
            model=MODEL,
            contents=[{"role": "user", "parts": [
                {"inline_data": {"mime_type": "audio/wav", "data": audio}},
                {"text": "Transcribe this speech. Return only the words. If there is no speech, return nothing."},
            ]}],
        )
        ui_queue.put(("heard", (response.text or "").strip()))
    except Exception as e:
        print(f"Mic error: {e}")
        ui_queue.put(("heard", ""))
    finally:
        if os.path.exists(recording_file):
            os.remove(recording_file)

def toggle_mic(event=None):
    global recorder, busy
    if recorder:
        recorder.send_signal(signal.SIGINT)
        recorder.wait()
        recorder = None
        btn_mic.configure(text="Talk", state="disabled")
        threading.Thread(target=transcribe, daemon=True).start()
    elif not busy:
        stop_speech()  # mic must not hear Jarvis
        busy = True
        submit_btn.configure(state="disabled")
        recorder = subprocess.Popen(
            ["arecord", "-q", "-f", "S16_LE", "-r", "16000", "-c", "1", recording_file]
        )
        btn_mic.configure(text="Stop")

# ---------------- Animation ----------------
STATES = {  # label, colour, pulse speed
    "idle": ("Ready", "#3aa7ff", 0.04),
    "listening": ("Listening", "#ff5c7a", 0.18),
    "thinking": ("Thinking", "#b388ff", 0.12),
    "speaking": ("Speaking", "#3dffd0", 0.25),
}
phase = 0.0

def animate():
    global phase
    state = "listening" if recorder else "speaking" if speaking else "thinking" if busy else "idle"
    label, colour, speed = STATES[state]
    phase += speed
    cx, cy = orb.winfo_width() / 2, 95
    beat = math.sin(phase)
    orb.delete("all")
    for i, base in enumerate((72, 58, 44)):  # rings
        r = base + beat * (4 + i * 2)
        orb.create_oval(cx - r, cy - r, cx + r, cy + r, outline=colour, width=1)
    for i in range(3):  # rotating arcs
        r = 82 + i * 7
        orb.create_arc(cx - r, cy - r, cx + r, cy + r, style="arc", outline=colour, width=2,
                       start=(phase * 40 * (-1) ** i + i * 120) % 360, extent=55)
    core = 24 + beat * (8 if state == "speaking" else 3)
    orb.create_oval(cx - core, cy - core, cx + core, cy + core, fill=colour, outline="")
    if state in ("speaking", "listening"):  # sound bars
        for side in (-1, 1):
            for i in range(12):
                x = cx + side * (125 + i * 11)
                h = 4 + abs(math.sin(phase * 2 + i * 0.7)) * (34 - i * 2)
                orb.create_line(x, cy - h / 2, x, cy + h / 2, fill=colour, width=4, capstyle="round")
    orb.create_text(cx, 192, text=label, fill=colour, font=("Ubuntu", 12))
    root.after(33, animate)

# ---------------- Chat buttons ----------------
def show_note(text):
    box.configure(state="normal")
    box.insert("end", text + "\n\n", "note")
    box.see("end")
    box.configure(state="disabled")

def show_history():
    box.configure(state="normal")
    for turn in history:
        user = turn["role"] == "user"
        box.insert("end", "You\n" if user else "Jarvis\n", "you" if user else "jarvis")
        render_markdown(box, turn["parts"][0]["text"])
        box.insert("end", "\n")
    box.see("end")
    box.configure(state="disabled")

def save_chat():
    path = export_chat()
    show_note(f"Saved: {path}" if path else "Nothing to save yet.")

def new_chat():
    if busy:
        return
    stop_speech()
    export_chat()  # old chat is kept as a file
    history.clear()
    save_history()
    box.configure(state="normal")
    box.delete("1.0", "end")
    box.configure(state="disabled")

# ---------------- GUI ----------------
busy = False

INLINE = re.compile(r"(\*\*[^*\n]+\*\*|`[^`\n]+`|\[[^\]\n]+\]\([^)\n]+\))")

def render_markdown(box, md):
    in_code = False
    for line in md.split("\n"):
        if line.lstrip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            box.insert("end", line + "\n", "code")
            continue
        heading = re.match(r"#{1,6}\s+(.*)", line)
        if heading:
            box.insert("end", heading.group(1).replace("**", "") + "\n", "heading")
            continue
        if line.lstrip().startswith("|"):  # table row
            if not re.fullmatch(r"[\s|:-]+", line):
                box.insert("end", line + "\n", "code")
            continue
        line = re.sub(r"^(\s*)[-*+]\s+", r"\1•  ", line)
        for part in INLINE.split(line):
            if part.startswith("**") and part.endswith("**") and len(part) > 4:
                box.insert("end", part[2:-2], "bold")
            elif part.startswith("`") and part.endswith("`") and len(part) > 2:
                box.insert("end", part[1:-1], "code")
            elif INLINE.fullmatch(part):
                label, url = part[1:-1].split("](", 1)
                box.insert("end", f"{label} ({url})")
            else:
                box.insert("end", part)
        box.insert("end", "\n")

def poll_ui():
    # Only the main thread touches widgets
    global busy
    latest = None
    done = False
    while not ui_queue.empty():
        kind, text = ui_queue.get()
        if kind == "heard":
            busy = False
            submit_btn.configure(state="normal")
            btn_mic.configure(state="normal")
            if text:
                entry.delete(0, ctk.END)
                entry.insert(0, text)
                on_submit()
        elif kind == "user":
            box.configure(state="normal")
            box.insert("end", "You\n", "you")
            box.insert("end", text + "\n\n")
            box.insert("end", "Jarvis\n", "jarvis")
            box.mark_set("answer", "end-1c")
            box.mark_gravity("answer", "left")
            box.see("end")
            box.configure(state="disabled")
        elif kind == "answer":
            latest = text  # redraw once per tick
        else:
            done = True
    if latest is not None:
        follow = box.yview()[1] > 0.99  # do not yank a reader who scrolled up
        box.configure(state="normal")
        box.delete("answer", "end-1c")
        render_markdown(box, latest)
        box.configure(state="disabled")
        if follow:
            box.see("end")
    if done:
        box.configure(state="normal")
        box.insert("end", "\n")
        box.configure(state="disabled")
        busy = False
        submit_btn.configure(state="normal")
    root.after(50, poll_ui)

def on_submit(event=None):
    global busy
    query = entry.get().strip()
    if not query or busy:
        return
    busy = True
    submit_btn.configure(state='disabled')
    entry.delete(0, ctk.END)
    stop_speech()
    threading.Thread(target=fetch_response, args=(query,), daemon=True).start()

def toggle_voice():
    global voice_enabled
    voice_enabled = not voice_enabled
    if not voice_enabled:
        stop_speech()
    btn_voice.configure(text="🔊" if voice_enabled else "🔇")

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")

root = ctk.CTk()
root.title("J.A.R.V.I.S")
root.geometry("900x760")
root.configure(fg_color="#070b14")

top = ctk.CTkFrame(root, fg_color="transparent")
top.pack(fill="x", padx=10, pady=(8, 0))
ctk.CTkLabel(top, text="J.A.R.V.I.S", font=("Ubuntu", 18, "bold"), text_color="#3aa7ff").pack(side="left")
ctk.CTkButton(top, text="New chat", width=90, command=new_chat, fg_color="#132038").pack(side="right", padx=4)
ctk.CTkButton(top, text="Save chat", width=90, command=save_chat, fg_color="#132038").pack(side="right", padx=4)

orb = ctk.CTkCanvas(root, height=208, bg="#070b14", highlightthickness=0)
orb.pack(fill="x", padx=10)

input_frame = ctk.CTkFrame(root, height=80)
input_frame.pack(side='bottom', fill='x', padx=10, pady=10)

entry = ctk.CTkEntry(input_frame, placeholder_text="Ask Jarvis anything...", width=560, height=45, corner_radius=20)
entry.pack(side='left', padx=(10,5), pady=10)
entry.bind("<Return>", on_submit)

submit_btn = ctk.CTkButton(input_frame, text="Ask", width=80, height=45, corner_radius=20, command=on_submit)
submit_btn.pack(side='left', padx=5, pady=10)

btn_voice = ctk.CTkButton(input_frame, text="🔊", width=60, height=45, corner_radius=20, command=toggle_voice)
btn_voice.pack(side='left', padx=5, pady=10)

output_text = ctk.CTkTextbox(root, height=35, width=105, wrap="word")
output_text.pack(padx=10, pady=(10,0), fill='both', expand=True)
output_text.configure(state='disabled')

# Plain Tk text widget inside CTkTextbox: needed for font tags
output_text.configure(fg_color="#0d1424")
box = output_text._textbox
box.tag_configure("note", font=("Ubuntu", 11), foreground="#7d8aa5")
box.configure(font=("Ubuntu", 13), spacing1=2, spacing3=2, padx=8)
box.tag_configure("you", font=("Ubuntu", 12, "bold"), foreground="#8ab4f8")
box.tag_configure("jarvis", font=("Ubuntu", 12, "bold"), foreground="#81c995")
box.tag_configure("heading", font=("Ubuntu", 16, "bold"), spacing1=8)
box.tag_configure("bold", font=("Ubuntu", 13, "bold"))
box.tag_configure("code", font=("Ubuntu Mono", 13), background="#111111", foreground="#e8e8e8")

btn_mic = ctk.CTkButton(input_frame, text="Talk", width=80, height=45, corner_radius=20, command=toggle_mic)
btn_mic.pack(side='left', padx=5, pady=10)
root.bind("<F2>", toggle_mic)

threading.Thread(target=speech_worker, daemon=True).start()
show_history()
animate()
poll_ui()
root.mainloop()
