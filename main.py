import os
CUDA_DLL_DIR = r"C:\whisper-libs"
cuda_dll_handle = os.add_dll_directory(CUDA_DLL_DIR)

import tkinter as tk
from tkinter import ttk, messagebox
import threading
import re
import queue
import time

import numpy as np
import sounddevice as sd
import pyautogui
from faster_whisper import WhisperModel


# Settings

RATE = 16000
BLOCK_SIZE = 800

SILENCE_LIMIT = 0.5
MIN_RECORD_SECONDS = 0.7
MAX_RECORD_SECONDS = 12

VOLUME_THRESHOLD = 0.015

MODEL_ID = "Seif-Eldeen-Sameh/whisper-medium-arabic-codeswitched-ct2"

model = None
listening = False
stop_event = threading.Event()

audio_queue = queue.Queue()


# Voice Commands

NUMBERS = {
    "one": 1, "first": 1, "واحد": 1, "واحدة": 1, "الاولى": 1,
    "two": 2, "second": 2, "اتنين": 2, "اثنين": 2, "التانية": 2,
    "three": 3, "third": 3, "تلاتة": 3, "ثلاثة": 3, "التالتة": 3,
    "four": 4, "fourth": 4, "اربعة": 4, "الرابعة": 4,
    "five": 5, "fifth": 5, "خمسة": 5, "الخامسة": 5,
    "six": 6, "sixth": 6, "ستة": 6, "السادسة": 6,
    "seven": 7, "seventh": 7, "سبعة": 7, "السابعة": 7,
    "eight": 8, "eighth": 8, "تمانية": 8, "ثمانية": 8,
    "التامنة": 8, "الثامنة": 8,
    "nine": 9, "ninth": 9, "تسعة": 9, "التاسعة": 9,
    "ten": 10, "tenth": 10, "عشرة": 10, "العاشرة": 10
}


def normalize(text):

    text = text.lower()

    text = text.replace("أ", "ا")
    text = text.replace("إ", "ا")
    text = text.replace("آ", "ا")

    text = re.sub(r"[^\w\s]", " ", text)

    return " ".join(text.split())


def recognize_command(text):

    text = normalize(text)
    words = text.split()

    if any(word in ["next", "التالي", "التالية"] for word in words):
        return "next"

    if any(word in ["الصابق", "previous", "back", "السابق", "السابقة", "ارجع"] for word in words):
        return "previous"

    if any(word in ["start", "ابدا"] for word in words) or "شغل العرض" in text:
        return "start"

    if any(word in ["stop", "توقف"] for word in words) or "وقف العرض" in text or "انهاء العرض" in text:
        return "stop"

    for i, word in enumerate(words):

        if word in ["slide", "page", "سلايد", "شريحة", "الشريحة"]:

            if i + 1 < len(words):

                number_word = words[i + 1]

                if number_word.isdigit():
                    return ("goto", int(number_word))

                if number_word in NUMBERS:
                    return ("goto", NUMBERS[number_word])

    return None


# PowerPoint Actions

def execute_command(command):

    if command == "next":
        pyautogui.press("right")
        return "Next slide"

    if command == "previous":
        pyautogui.press("left")
        return "Previous slide"

    if command == "start":
        pyautogui.press("f5")
        return "Presentation started"

    if command == "stop":
        pyautogui.press("esc")
        return "Presentation stopped"

    if isinstance(command, tuple) and command[0] == "goto":

        number = command[1]

        if 1 <= number <= 200:
            pyautogui.write(str(number))
            pyautogui.press("enter")

            return f"Going to slide {number}"

        return "Slide number is too large"

    return "Command not recognized"


# Load Model
def load_model():
    global model

    status_label.config(text="Loading model on RTX 4050...")
    start_button.config(state="disabled")

    def work():
        global model

        try:
            model = WhisperModel(
                MODEL_ID,
                device="cuda",
                device_index=0,
                compute_type="float16"
            )

            root.after(
                0,
                lambda: status_label.config(
                    text="Model ready on RTX 4050 GPU"
                )
            )

            root.after(
                0,
                lambda: start_button.config(state="normal")
            )

        except Exception as error:
            model = None

            root.after(
                0,
                lambda: status_label.config(text="GPU loading failed")
            )

            root.after(
                0,
                lambda e=str(error): messagebox.showerror("GPU Error", e)
            )

    threading.Thread(target=work, daemon=True).start()

# Process Audio

def process_audio(audio):

    try:

        print("Transcribing...")

        segments, info = model.transcribe(
            audio,
            language=None,
            task="transcribe",
            beam_size=1,
            best_of=1,
            temperature=0,
            vad_filter=False,
            condition_on_previous_text=False
        )

        text = " ".join(
            segment.text for segment in segments
        ).strip()

        print("Heard:", text)

        if not text:
            return

        command = recognize_command(text)

        root.after(
            0,
            lambda t=text: heard_label.config(
                text=f"Heard: {t}"
            )
        )

        if command:

            result = execute_command(command)

            root.after(
                0,
                lambda r=result: status_label.config(
                    text=r
                )
            )

        else:

            root.after(
                0,
                lambda: status_label.config(
                    text="Command not recognized"
                )
            )

    except Exception as error:

        print("Transcription Error:", error)

        root.after(
            0,
            lambda e=str(error): status_label.config(
                text=f"Error: {e}"
            )
        )


# Continuous Listening 

def listen():

    print("Continuous listening started")

    audio_buffer = []

    silence_time = 0
    speech_started = False
    speech_time = 0

    # Clear old audio
    while not audio_queue.empty():

        try:
            audio_queue.get_nowait()
        except queue.Empty:
            break

    def audio_callback(indata, frames, time_info, status):

        if not stop_event.is_set():

            audio_queue.put(indata.copy())

    try:

        with sd.InputStream(
            samplerate=RATE,
            channels=1,
            dtype="float32",
            callback=audio_callback,
            blocksize=BLOCK_SIZE
        ):

            while not stop_event.is_set():

                try:

                    audio = audio_queue.get(timeout=0.3)

                except queue.Empty:
                    continue

                volume = np.sqrt(np.mean(audio ** 2))

                chunk_time = len(audio) / RATE

                if volume > VOLUME_THRESHOLD:

                    speech_started = True
                    silence_time = 0
                    speech_time += chunk_time

                    audio_buffer.append(audio)

                elif speech_started:

                    audio_buffer.append(audio)
                    silence_time += chunk_time

                # Finish sentence after silence
                should_process = (
                    speech_started and (
                        silence_time >= SILENCE_LIMIT
                        or speech_time >= MAX_RECORD_SECONDS
                    )
                )

                if should_process:

                    if audio_buffer:

                        full_audio = np.concatenate(
                            audio_buffer
                        ).flatten()

                        duration = len(full_audio) / RATE

                        if duration >= MIN_RECORD_SECONDS:

                            # Process in the same worker thread
                            process_audio(full_audio)

                    audio_buffer = []

                    silence_time = 0
                    speech_time = 0
                    speech_started = False

    except Exception as error:

        print("Listening Error:", error)

        root.after(
            0,
            lambda e=str(error): status_label.config(
                text=f"Error: {e}"
            )
        )

    root.after(0, listening_stopped)


# Start / Stop 

def start_listening():

    global listening

    if model is None:

        messagebox.showwarning(
            "Warning",
            "Model is still loading."
        )

        return

    if listening:
        return

    listening = True
    stop_event.clear()

    start_button.config(state="disabled")
    stop_button.config(state="normal")

    status_label.config(text="Listening continuously...")

    threading.Thread(
        target=listen,
        daemon=True
    ).start()


def stop_listening():

    stop_event.set()

    status_label.config(text="Stopping...")


def listening_stopped():

    global listening

    listening = False

    start_button.config(state="normal")
    stop_button.config(state="disabled")


# GUI 

root = tk.Tk()

root.title("Voice PowerPoint Controller")
root.geometry("500x300")
root.resizable(False, False)
root.attributes("-topmost", True)

title_label = ttk.Label(
    root,
    text="Voice Controlled PowerPoint",
    font=("Arial", 16, "bold")
)

title_label.pack(pady=20)


start_button = ttk.Button(
    root,
    text="Start Listening",
    command=start_listening,
    state="disabled"
)

start_button.pack(pady=5)


stop_button = ttk.Button(
    root,
    text="Stop Listening",
    command=stop_listening,
    state="disabled"
)

stop_button.pack(pady=5)


status_label = ttk.Label(
    root,
    text="Loading Arabic-English model..."
)

status_label.pack(pady=15)


heard_label = ttk.Label(
    root,
    text="Heard: ---",
    wraplength=450
)

heard_label.pack(pady=5)


def close_app():

    stop_event.set()
    root.destroy()

root.protocol("WM_DELETE_WINDOW", close_app)

# Automatic model loading
load_model()
root.mainloop()