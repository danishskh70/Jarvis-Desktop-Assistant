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
        btn_mic.configure(text="TALK", state="disabled")
        threading.Thread(target=transcribe, daemon=True).start()
    elif not busy:
        stop_speech()  # mic must not hear Jarvis
        busy = True
        submit_btn.configure(state="disabled")
        recorder = subprocess.Popen(
            ["arecord", "-q", "-f", "S16_LE", "-r", "16000", "-c", "1", recording_file]
        )
        btn_mic.configure(text="STOP")

# ---------------- HUD ----------------
BG, PANEL, LINE, DIM = "#02060d", "#061221", "#123a55", "#7fa6bd"
CYAN, TEXT = "#00e5ff", "#d9f6ff"
MONO = "Ubuntu Mono"
STATES = {  # label, colour, speed
    "idle": ("STANDING BY", CYAN, 0.03),
    "listening": ("LISTENING", "#ff4d6d", 0.16),
    "thinking": ("PROCESSING", "#b794ff", 0.14),
    "speaking": ("SPEAKING", "#2fffc4", 0.22),
}
phase = 0.0
calm = False  # MOTION button: still picture for those who prefer less movement

def mix(colour, amount):
    """Blend colour into the background: cheap glow and transparency."""
    a, b = (int(colour[i:i + 2], 16) for i in (1, 3, 5)), (int(BG[i:i + 2], 16) for i in (1, 3, 5))
    return "#" + "".join(f"{round(x * amount + y * (1 - amount)):02x}" for x, y in zip(a, b))

def ring(cx, cy, r, **kw):
    orb.create_oval(cx - r, cy - r, cx + r, cy + r, **kw)

def arc(cx, cy, r, start, extent, colour, width):
    orb.create_arc(cx - r, cy - r, cx + r, cy + r, style="arc", start=start % 360,
                   extent=extent, outline=colour, width=width)

def animate():
    global phase
    state = "listening" if recorder else "speaking" if speaking else "thinking" if busy else "idle"
    label, colour, speed = STATES[state]
    phase += 0 if calm else speed
    w, h = orb.winfo_width(), 250
    cx, cy = w / 2, 112
    beat = math.sin(phase * 2)
    turn = phase * 40
    orb.delete("all")

    for x in range(int(cx) % 40, w, 40):  # grid
        orb.create_line(x, 0, x, h, fill=mix(CYAN, 0.05))
    for y in range(12, h, 40):
        orb.create_line(0, y, w, y, fill=mix(CYAN, 0.05))
    for x, y, dx, dy in ((4, 4, 1, 1), (w - 4, 4, -1, 1), (4, h - 4, 1, -1), (w - 4, h - 4, -1, -1)):
        orb.create_line(x + 26 * dx, y, x, y, x, y + 26 * dy, fill=CYAN, width=2)

    for i in range(72):  # tick ring
        a = math.radians(i * 5 + turn * 0.2)
        inner = 92 if i % 6 == 0 else 97
        orb.create_line(cx + inner * math.cos(a), cy + inner * math.sin(a),
                        cx + 102 * math.cos(a), cy + 102 * math.sin(a),
                        fill=colour if i % 6 == 0 else mix(colour, 0.4))
    for i in range(3):
        arc(cx, cy, 84, turn + i * 120, 70, mix(colour, 0.25), 7)  # glow
        arc(cx, cy, 84, turn + i * 120, 70, colour, 2)
    for i in range(2):
        arc(cx, cy, 70, -turn * 1.6 + i * 180, 110, mix(colour, 0.7), 1)
    ring(cx, cy, 56, outline=mix(colour, 0.5), dash=(2, 6))
    if state == "thinking":  # radar sweep
        for i in range(10):
            arc(cx, cy, 42, -turn * 3 + i * 9, 10, mix(colour, 1 - i / 10), 14)
    core = 24 + beat * (8 if state == "speaking" else 3)
    for grow, amount in ((18, 0.08), (12, 0.16), (6, 0.32)):
        ring(cx, cy, core + grow, fill="", outline=mix(colour, amount), width=6)
    ring(cx, cy, core, fill=mix(colour, 0.85), outline=colour, width=2)
    ring(cx, cy, core * 0.4, fill=TEXT, outline="")

    active = state in ("speaking", "listening")
    for side in (-1, 1):  # waveform
        for i in range(20):
            x = cx + side * (125 + i * 10)
            size = 3 + (abs(math.sin(phase * 3 + i * 0.6)) * (44 - i * 2) if active else 0)
            orb.create_line(x, cy - size / 2, x, cy + size / 2, fill=mix(colour, 1 - i / 24), width=3)

    orb.create_text(cx, 236, text=label, fill=colour, font=(MONO, 14, "bold"))
    for x, anchor, lines in (
        (18, "w", (f"MODEL  {MODEL.upper()}", f"TURNS  {len(history) // 2:03d}")),
        (w - 18, "e", (f"VOICE  {'ON' if voice_enabled else 'OFF'}", f"SEARCH {'ON' if search_enabled else 'OFF'}")),
    ):
        for n, line in enumerate(lines):
            orb.create_text(x, 24 + n * 18, text=line, anchor=anchor, fill=DIM, font=(MONO, 11))
    clock.configure(text=f"{datetime.now():%a %d %b  %H:%M:%S}".upper())
    root.after(250 if calm else 40 if state != "idle" else 80, animate)

def toggle_motion():
    global calm
    calm = not calm
    btn_motion.configure(text="MOTION OFF" if calm else "MOTION ON")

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
        box.insert("end", "> YOU\n" if user else "> JARVIS\n", "you" if user else "jarvis")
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
            box.insert("end", "> YOU\n", "you")
            box.insert("end", text + "\n\n")
            box.insert("end", "> JARVIS\n", "jarvis")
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
    btn_voice.configure(text="VOICE ON" if voice_enabled else "VOICE OFF")

ctk.set_appearance_mode("dark")

root = ctk.CTk()
root.title("J.A.R.V.I.S")
root.geometry("940x820")
root.minsize(760, 640)
root.configure(fg_color=BG)

def hud_button(parent, text, command, width=100):
    """Outlined, labelled, 44px tall, reachable with Tab and Enter."""
    button = ctk.CTkButton(parent, text=text, command=command, width=width, height=44,
                           corner_radius=2, border_width=1, border_color=LINE, fg_color=PANEL,
                           hover_color="#0c2a44", text_color=CYAN, font=(MONO, 14, "bold"))
    button._canvas.configure(takefocus=1)
    button.bind("<FocusIn>", lambda e: button.configure(border_color=TEXT))
    button.bind("<FocusOut>", lambda e: button.configure(border_color=LINE))
    for key in ("<Return>", "<space>"):
        button.bind(key, lambda e: button.invoke())
    return button

top = ctk.CTkFrame(root, fg_color="transparent")
top.pack(fill="x", padx=14, pady=(10, 4))
ctk.CTkLabel(top, text="J.A.R.V.I.S", font=(MONO, 24, "bold"), text_color=CYAN).pack(side="left")
clock = ctk.CTkLabel(top, text="", font=(MONO, 13), text_color=DIM)
clock.pack(side="left", padx=16)
hud_button(top, "NEW CHAT", new_chat).pack(side="right", padx=(6, 0))
hud_button(top, "SAVE CHAT", save_chat).pack(side="right", padx=(6, 0))
btn_motion = hud_button(top, "MOTION ON", toggle_motion, 110)
btn_motion.pack(side="right")

orb = ctk.CTkCanvas(root, height=250, bg=BG, highlightthickness=0)
orb.pack(fill="x", padx=14)

input_frame = ctk.CTkFrame(root, fg_color="transparent")
input_frame.pack(side="bottom", fill="x", padx=14, pady=(0, 4))
hint = ctk.CTkLabel(root, text="ENTER send   F2 talk   ESC silence", font=(MONO, 12), text_color=DIM)
hint.pack(side="bottom", before=input_frame, pady=(0, 6))

# Buttons pack first so a narrow window shrinks the input, not the buttons
btn_voice = hud_button(input_frame, "VOICE ON", toggle_voice, 110)
btn_voice.pack(side="right", padx=(8, 0), pady=8)
btn_mic = hud_button(input_frame, "TALK", toggle_mic, 90)
btn_mic.pack(side="right", padx=(8, 0), pady=8)
submit_btn = hud_button(input_frame, "SEND", on_submit, 90)
submit_btn.pack(side="right", padx=(8, 0), pady=8)
entry = ctk.CTkEntry(input_frame, placeholder_text="Speak or type a command...", height=44,
                     corner_radius=2, border_width=1, border_color=LINE, fg_color=PANEL,
                     text_color=TEXT, placeholder_text_color=DIM, font=("Ubuntu", 15))
entry.pack(side="left", fill="x", expand=True, pady=8)
entry.bind("<Return>", on_submit)
entry.bind("<FocusIn>", lambda e: entry.configure(border_color=CYAN))
entry.bind("<FocusOut>", lambda e: entry.configure(border_color=LINE))

output_text = ctk.CTkTextbox(root, wrap="word", fg_color=PANEL, text_color=TEXT, corner_radius=2,
                             border_width=1, border_color=LINE, scrollbar_button_color=LINE)
output_text.pack(padx=14, pady=(8, 0), fill="both", expand=True)
output_text.configure(state="disabled")

# Plain Tk text widget inside CTkTextbox: needed for font tags
box = output_text._textbox
box.configure(font=("Ubuntu", 14), spacing1=3, spacing3=3, padx=12)
box.tag_configure("note", font=(MONO, 12), foreground=DIM)
box.tag_configure("you", font=(MONO, 13, "bold"), foreground="#8fbcff")
box.tag_configure("jarvis", font=(MONO, 13, "bold"), foreground=CYAN)
box.tag_configure("heading", font=("Ubuntu", 17, "bold"), spacing1=8)
box.tag_configure("bold", font=("Ubuntu", 14, "bold"))
box.tag_configure("code", font=(MONO, 14), background="#000000", foreground="#2fffc4")

root.bind("<F2>", toggle_mic)
root.bind("<Escape>", lambda e: stop_speech())
entry.focus_set()

threading.Thread(target=speech_worker, daemon=True).start()
show_history()
animate()
poll_ui()
root.mainloop()
