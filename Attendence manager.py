"""
Modern College Attendance Manager — fixed for concurrent face_recognition calls and correct overlay scaling.
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog, simpledialog
import cv2
import face_recognition
import numpy as np
from PIL import Image, ImageTk, ImageDraw
import os
import json
import time
from datetime import datetime, timedelta
import threading
import queue
from pathlib import Path
import pickle
import hashlib
import secrets
import logging

# -----------------------------
# App directories & ensure created
# -----------------------------
APP_DIR = Path(".")
DB_DIR = APP_DIR / "db"
DB_DIR.mkdir(parents=True, exist_ok=True)
ATT_DIR = APP_DIR / "attendance"
ATT_DIR.mkdir(parents=True, exist_ok=True)
ENCODINGS_FILE = APP_DIR / "encodings.pkl"
CONFIG_FILE = APP_DIR / "config.json"
LOG_FILE = APP_DIR / "attendance.log"

# -----------------------------
# Camera / display constants
# -----------------------------
PREFERRED_WIDTH = 1280
PREFERRED_HEIGHT = 720
DISPLAY_WIDTH = 800   # main preview target width
DISPLAY_HEIGHT = 600  # main preview target height
RECO_FRAME_W = 320    # recognition small frame width
RECO_FRAME_H = 240    # recognition small frame height
THUMBNAIL_SIZE = (400, 500)
JPEG_QUALITY = 95

# Recognition tuning
DEFAULT_RECOGNITION_INTERVAL = 1.5
IDLE_RECOGNITION_INTERVAL = 3.0
RECOGNITION_TOLERANCE = 0.55

# Security / hashing
PWD_HASH_ITER = 150_000
SALT_BYTES = 16

# Logging setup
logger = logging.getLogger("attendance_manager")
logger.setLevel(logging.DEBUG)
fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
fh.setLevel(logging.DEBUG)
ch = logging.StreamHandler()
ch.setLevel(logging.INFO)
formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
fh.setFormatter(formatter)
ch.setFormatter(formatter)
if not logger.handlers:
    logger.addHandler(fh)
    logger.addHandler(ch)

# -----------------------------
# face_recognition lock (serialize native calls)
# -----------------------------
face_recognition_lock = threading.Lock()

# -----------------------------
# Utilities
# -----------------------------
def load_json(path: Path, default=None):
    try:
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        logger.exception("Failed loading JSON %s", path)
    return default

def save_json(path: Path, data):
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception:
        logger.exception("Failed saving JSON %s", path)

def pbkdf2_hash_password(password: str, salt: bytes = None):
    if salt is None:
        salt = secrets.token_bytes(SALT_BYTES)
    key = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PWD_HASH_ITER)
    return {"salt": salt.hex(), "key": key.hex(), "iter": PWD_HASH_ITER}

def pbkdf2_verify(password: str, hashed: dict):
    try:
        salt = bytes.fromhex(hashed["salt"])
        iter_count = hashed.get("iter", PWD_HASH_ITER)
        key = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iter_count)
        return key.hex() == hashed["key"]
    except Exception:
        return False

# -----------------------------
# CSV attendance helpers
# -----------------------------
def attendance_csv_path_for_date(date: datetime = None):
    if date is None:
        date = datetime.now()
    fname = f"attendance_{date.strftime('%Y-%m-%d')}.csv"
    return ATT_DIR / fname

def ensure_attendance_csv(date: datetime = None):
    path = attendance_csv_path_for_date(date)
    if not path.exists():
        try:
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write("Name,ID,Time,Status\n")
        except Exception:
            logger.exception("Failed creating attendance CSV %s", path)
    return path

def is_attendance_marked_today_csv(user_id: str):
    path = attendance_csv_path_for_date()
    if not path.exists():
        return False
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(",")
                if len(parts) >= 2 and parts[1] == user_id:
                    return True
    except Exception:
        logger.exception("Failed checking CSV for %s", user_id)
    return False

def append_attendance_csv(name: str, user_id: str, status: str = "Present"):
    path = ensure_attendance_csv()
    t = datetime.now().strftime("%H:%M:%S")
    try:
        with open(path, "a", encoding="utf-8", newline="") as f:
            line = f'{name},{user_id},{t},{status}\n'
            f.write(line)
        logger.info("Attendance appended to CSV: %s (%s)", name, user_id)
    except Exception:
        logger.exception("Failed appending attendance to CSV %s", path)

# -----------------------------
# Encodings cache
# -----------------------------
def load_encodings():
    encs = {"encodings": [], "names": [], "ids": []}
    try:
        if ENCODINGS_FILE.exists():
            with open(ENCODINGS_FILE, "rb") as f:
                encs = pickle.load(f)
    except Exception:
        logger.exception("Failed loading encodings cache")
    return encs

def save_encodings(encs):
    try:
        with open(ENCODINGS_FILE, "wb") as f:
            pickle.dump(encs, f)
    except Exception:
        logger.exception("Failed saving encodings cache")

def rebuild_encodings_from_images():
    encs = {"encodings": [], "names": [], "ids": []}
    for img_file in DB_DIR.glob("*.jpg"):
        try:
            stem = img_file.stem
            parts = stem.split("-")
            if len(parts) >= 2:
                name = "-".join(parts[:-1])
                uid = parts[-1]
                with face_recognition_lock:
                    image = face_recognition.load_image_file(str(img_file))
                    e = face_recognition.face_encodings(image)
                if e:
                    encs["encodings"].append(e[0])
                    encs["names"].append(name)
                    encs["ids"].append(uid)
        except Exception:
            logger.exception("Failed building encoding for %s", img_file)
    save_encodings(encs)
    return encs

# -----------------------------
# CameraManager: owns VideoCapture (shared)
# -----------------------------
class CameraManager:
    def __init__(self, camera_index=0):
        self.camera_index = camera_index
        self.capture = None
        self.display_queue = queue.Queue(maxsize=1)
        self.recognition_queue = queue.Queue(maxsize=1)
        self.running = False
        self.thread = None
        self.lock = threading.Lock()
        self.backoff = 0.5
        

    def open_capture(self):
        cap = None
        try:
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        except Exception:
            try:
                cap = cv2.VideoCapture(self.camera_index)
            except Exception:
                cap = None
        if cap is None or not cap.isOpened():
            try:
                cap = cv2.VideoCapture(self.camera_index)
            except Exception:
                cap = None
        if cap is None or not getattr(cap, "isOpened", lambda: False)():
            logger.error("Unable to open camera index %s", self.camera_index)
            return None
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, PREFERRED_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, PREFERRED_HEIGHT)
            cap.set(cv2.CAP_PROP_FPS, 30)
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            except Exception:
                pass
        except Exception:
            logger.exception("Failed to set camera props")
        return cap

    def start(self):
        with self.lock:
            if self.running:
                return
            self.running = True
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()
            logger.info("CameraManager started")

    def stop(self):
        with self.lock:
            self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
        try:
            if self.capture:
                self.capture.release()
        except Exception:
            pass
        self.capture = None
        logger.info("CameraManager stopped")

    def _loop(self):
        self.capture = self.open_capture()
        consecutive_failures = 0
        while True:
            with self.lock:
                if not self.running:
                    break
            if self.capture is None or not getattr(self.capture, "isOpened", lambda: False)():
                time.sleep(self.backoff)
                self.backoff = min(5.0, self.backoff * 1.5)
                self.capture = self.open_capture()
                continue
            try:
                ret, frame = self.capture.read()
            except Exception:
                ret = False
                frame = None
            if not ret or frame is None or frame.size == 0:
                consecutive_failures += 1
                time.sleep(0.05)
                if consecutive_failures > 8:
                    try:
                        self.capture.release()
                    except Exception:
                        pass
                    self.capture = None
                    consecutive_failures = 0
                continue
            consecutive_failures = 0
            self.backoff = 0.5
            # update display queue with latest
            try:
                if self.display_queue.full():
                    try:
                        self.display_queue.get_nowait()
                    except Exception:
                        pass
                self.display_queue.put_nowait(frame)
            except Exception:
                pass
            # put small frame for recognition
            try:
                small = cv2.resize(frame, (RECO_FRAME_W, RECO_FRAME_H), interpolation=cv2.INTER_LINEAR)
                if self.recognition_queue.full():
                    try:
                        self.recognition_queue.get_nowait()
                    except Exception:
                        pass
                self.recognition_queue.put_nowait(small)
            except Exception:
                pass
            time.sleep(0.01)

    def read_latest_for_registration(self):
        # try direct read
        try:
            if self.capture and getattr(self.capture, "isOpened", lambda: False)():
                ret, frame = self.capture.read()
                if ret and frame is not None and frame.size > 0:
                    return frame.copy()
        except Exception:
            logger.exception("Direct capture read failed")
        # fallback to latest display_queue
        try:
            latest = None
            while True:
                try:
                    latest = self.display_queue.get_nowait()
                except queue.Empty:
                    break
            return latest.copy() if latest is not None else None
        except Exception:
            logger.exception("Failed reading fallback frame")
        return None

# -----------------------------
# Main Application
# -----------------------------
class AttendanceApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Modern Attendance Manager")
        self.root.geometry("1400x800")
        self.root.minsize(1200, 700)

        self.root.state("zoomed")

        # theme
        self.colors = {
            "bg_primary": "#0a0e27",
            "bg_secondary": "#1a1f3a",
            "bg_card": "#252b45",
            "accent_primary": "#6366f1",
            "accent_success": "#10b981",
            "accent_info": "#3b82f6",
            "text_primary": "#ffffff",
            "text_muted": "#94a3b8"
        }
        self.root.configure(bg=self.colors["bg_primary"])

        # config - ensure admin present
        self.config = load_json(CONFIG_FILE, default={})
        if "camera_index" not in self.config:
            self.config["camera_index"] = 0
        if "admin" not in self.config:
            self.config["admin"] = {"username": "admin", "password": pbkdf2_hash_password("123456")}
            save_json(CONFIG_FILE, self.config)

        # camera manager
        self.camera_manager = CameraManager(camera_index=self.config.get("camera_index", 0))
        self.camera_manager.start()

        # encodings
        enc_cache = load_encodings()
        if not enc_cache["encodings"]:
            enc_cache = rebuild_encodings_from_images()
        self.known_encodings = enc_cache["encodings"]
        self.known_names = enc_cache["names"]
        self.known_ids = enc_cache["ids"]

        # recognition state
        # current_faces items: { "name":..., "id":..., "box_small":(top,right,bottom,left), "distance":... }
        self.current_faces = []
        self.recognition_interval = IDLE_RECOGNITION_INTERVAL

        # UI
        self.create_ui()

        # start loops
        self.updating = True
        self.root.after(30, self.update_display_loop)
        self.recognition_thread = threading.Thread(target=self.recognition_worker, daemon=True)
        self.recognition_thread.start()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def create_ui(self):
        header = tk.Frame(self.root, bg=self.colors["bg_secondary"], height=90)
        header.pack(fill=tk.X)
        header.pack_propagate(False)

        title_frame = tk.Frame(header, bg=self.colors["bg_secondary"])
        title_frame.pack(side=tk.LEFT, padx=30, pady=25)

        tk.Label(title_frame, text="Attendance Manager", font=("Segoe UI", 22, "bold"),
                 bg=self.colors["bg_secondary"], fg=self.colors["text_primary"]).pack(side=tk.LEFT)
        tk.Label(title_frame, text="Face Recognition System", font=("Segoe UI", 11),
                 bg=self.colors["bg_secondary"], fg=self.colors["text_muted"]).pack(side=tk.LEFT, padx=(12,0))

        status_frame = tk.Frame(header, bg=self.colors["bg_secondary"])
        status_frame.pack(side=tk.RIGHT, padx=30, pady=25)
        self.status_label = tk.Label(status_frame, text="Camera: starting...", font=("Segoe UI", 12, "bold"),
                                     bg=self.colors["bg_secondary"], fg=self.colors["text_primary"])
        self.status_label.pack(side=tk.LEFT)

        main = tk.Frame(self.root, bg=self.colors["bg_primary"])
        main.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        left = tk.Frame(main, bg=self.colors["bg_card"])
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0,15))

        cam_container = tk.Frame(left, bg=self.colors["bg_primary"], width=DISPLAY_WIDTH, height=DISPLAY_HEIGHT)
        cam_container.pack(padx=20, pady=20)
        cam_container.pack_propagate(False)

        inner = tk.Frame(cam_container, bg=self.colors["accent_primary"])
        inner.place(x=3, y=3, width=DISPLAY_WIDTH-6, height=DISPLAY_HEIGHT-6)

        self.camera_label = tk.Label(inner, bg="#000000", text="Initializing camera...", fg="white", font=("Segoe UI", 14))
        self.camera_label.place(x=2, y=2, width=DISPLAY_WIDTH-10, height=DISPLAY_HEIGHT-10)

        # Controls (make buttons larger)
        controls = tk.Frame(left, bg=self.colors["bg_card"])
        controls.pack(fill=tk.X, padx=20, pady=(0,20))

        cam_sel = tk.Frame(controls, bg=self.colors["bg_card"])
        cam_sel.pack(side=tk.LEFT, padx=6)
        tk.Label(cam_sel, text="Camera:", bg=self.colors["bg_card"], fg=self.colors["text_primary"]).pack(side=tk.LEFT)
        self.camera_var = tk.StringVar(value=f"Camera {self.camera_manager.camera_index}")
        self.camera_combo = ttk.Combobox(cam_sel, textvariable=self.camera_var, width=16, state="readonly")
        self.camera_combo.pack(side=tk.LEFT, padx=6)
        self.refresh_camera_list()
        self.camera_combo.bind("<<ComboboxSelected>>", self.on_camera_change)

        btn_frame = tk.Frame(controls, bg=self.colors["bg_card"])
        btn_frame.pack(side=tk.RIGHT, padx=6)
        # Use consistent larger button style
        btn_font = ("Segoe UI", 12, "bold")
        # create buttons then pack with geometry options (ipadx/ipady belong to pack)
        b_register = tk.Button(btn_frame, text="Register", command=self.open_register_window,
                               bg=self.colors["accent_success"], fg="white", font=btn_font)
        b_records = tk.Button(btn_frame, text="Records", command=self.open_records,
                              bg=self.colors["accent_info"], fg="white", font=btn_font)
        b_stats = tk.Button(btn_frame, text="Statistics", command=self.open_statistics,
                            bg=self.colors["accent_primary"], fg="white", font=btn_font)
        b_settings = tk.Button(btn_frame, text="Settings", command=self.open_settings,
                               bg=self.colors["bg_secondary"], fg="white", font=btn_font)

        # Pack with padding and internal padding (ipadx/ipady)
        pack_opts = {"ipadx": 12, "ipady": 8, "padx": 6, "pady": 2}
        b_register.pack(side=tk.LEFT, **pack_opts)
        b_records.pack(side=tk.LEFT, **pack_opts)
        b_stats.pack(side=tk.LEFT, **pack_opts)
        b_settings.pack(side=tk.LEFT, **pack_opts)

        right = tk.Frame(main, bg=self.colors["bg_card"], width=380)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)

        tk.Label(right, text="Student Information", bg=self.colors["bg_card"], fg=self.colors["text_primary"],
                 font=("Segoe UI", 16, "bold")).pack(pady=(20,6))
        self.profile_canvas = tk.Canvas(right, width=200, height=200, bg=self.colors["bg_secondary"], highlightthickness=0)
        self.profile_canvas.pack(pady=(6,12))
        self.name_var = tk.StringVar(value="Waiting for detection...")
        self.id_var = tk.StringVar(value="-")
        tk.Label(right, textvariable=self.name_var, bg=self.colors["bg_card"], fg=self.colors["text_primary"],
                 font=("Segoe UI", 12, "bold")).pack()
        tk.Label(right, textvariable=self.id_var, bg=self.colors["bg_card"], fg=self.colors["text_muted"]).pack()

        tk.Label(right, text="Recent Activity", bg=self.colors["bg_card"], fg=self.colors["text_primary"],
                 font=("Segoe UI", 12, "bold")).pack(pady=(16,6))
        self.activity_listbox = tk.Listbox(right, height=12, bg=self.colors["bg_secondary"], fg=self.colors["text_primary"])
        self.activity_listbox.pack(fill=tk.BOTH, padx=8, pady=(0,10), expand=True)

    def refresh_camera_list(self):
        cameras = []
        for i in range(5):
            try:
                cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
                if cap.isOpened():
                    ret, _ = cap.read()
                    if ret:
                        cameras.append(f"Camera {i}")
                cap.release()
            except Exception:
                pass
        if cameras:
            self.camera_combo['values'] = cameras
            idx = self.camera_manager.camera_index
            if f"Camera {idx}" in cameras:
                self.camera_var.set(f"Camera {idx}")
            else:
                self.camera_var.set(cameras[0])
                self.camera_manager.camera_index = int(cameras[0].split()[-1])
        else:
            self.camera_combo['values'] = ["No cameras found"]
            self.camera_var.set("No cameras found")

    def on_camera_change(self, event=None):
        selected = self.camera_var.get()
        if selected and "Camera" in selected:
            new_index = int(selected.split()[-1])
            if new_index != self.camera_manager.camera_index:
                logger.info("Switching camera to %d", new_index)
                self.camera_manager.stop()
                self.camera_manager = CameraManager(camera_index=new_index)
                self.camera_manager.start()
                self.config["camera_index"] = new_index
                save_json(CONFIG_FILE, self.config)

    def update_display_loop(self):
        frame = None
        try:
            while True:
                try:
                    frame = self.camera_manager.display_queue.get_nowait()
                except queue.Empty:
                    break
        except Exception:
            logger.exception("Error draining display_queue")

        if frame is not None:
            disp = frame.copy()
            try:
                # scale boxes from recognition small frame to current disp size
                disp_h, disp_w = disp.shape[:2]
                for f in self.current_faces:
                    box_small = f.get("box_small")
                    if not box_small:
                        continue
                    top_s, right_s, bottom_s, left_s = box_small
                    # scale factors from small->display
                    scale_x = disp_w / float(RECO_FRAME_W)
                    scale_y = disp_h / float(RECO_FRAME_H)
                    left = int(left_s * scale_x)
                    right = int(right_s * scale_x)
                    top = int(top_s * scale_y)
                    bottom = int(bottom_s * scale_y)
                    # clamp
                    left = max(0, min(left, disp_w-1))
                    right = max(0, min(right, disp_w-1))
                    top = max(0, min(top, disp_h-1))
                    bottom = max(0, min(bottom, disp_h-1))
                    cv2.rectangle(disp, (left, top), (right, bottom), (0,255,0), 2)
                    text = f"{f.get('name') or 'Unknown'} ({f.get('id') or '-'})"
                    cv2.putText(disp, text, (left, max(15, top-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
            except Exception:
                logger.exception("Overlay drawing failed")
                disp = frame

            try:
                rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(rgb)
                # resize to fit preview area, keep aspect
                image.thumbnail((DISPLAY_WIDTH-10, DISPLAY_HEIGHT-10), Image.Resampling.BILINEAR)
                imgtk = ImageTk.PhotoImage(image=image)
                self.camera_label.configure(image=imgtk)
                self.camera_label.image = imgtk
                self.status_label.config(text=f"Camera: running (index {self.camera_manager.camera_index})")
            except Exception:
                logger.exception("Failed rendering preview")
        else:
            if self.camera_manager.capture is None:
                self.status_label.config(text="Camera: not available")
        if self.updating:
            self.root.after(30, self.update_display_loop)

    def recognition_worker(self):
        last_time = 0
        while getattr(self, "updating", False):
            now = time.time()
            if now - last_time < self.recognition_interval:
                time.sleep(0.1)
                continue
            last_time = now
            # get latest recognition frame
            frame = None
            try:
                latest = None
                while True:
                    try:
                        latest = self.camera_manager.recognition_queue.get_nowait()
                    except queue.Empty:
                        break
                frame = latest
            except Exception:
                frame = None
            if frame is None:
                time.sleep(0.2)
                continue
            try:
                # convert and run detection & encoding under lock
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                with face_recognition_lock:
                    face_locs = face_recognition.face_locations(rgb, model="hog", number_of_times_to_upsample=0)
                if not face_locs:
                    self.recognition_interval = IDLE_RECOGNITION_INTERVAL
                    self.current_faces = []
                    continue
                self.recognition_interval = DEFAULT_RECOGNITION_INTERVAL
                with face_recognition_lock:
                    encs = face_recognition.face_encodings(rgb, face_locs, num_jitters=1)
                detected = []
                if len(encs) > 0 and len(self.known_encodings) > 0:
                    for loc, enc in zip(face_locs, encs):
                        dists = face_recognition.face_distance(self.known_encodings, enc)
                        if len(dists) > 0:
                            best_idx = int(np.argmin(dists))
                            best_dist = float(dists[best_idx])
                            name = None
                            uid = None
                            if best_dist < RECOGNITION_TOLERANCE:
                                name = self.known_names[best_idx]
                                uid = self.known_ids[best_idx]
                                if not is_attendance_marked_today_csv(uid):
                                    append_attendance_csv(name, uid, "Present")
                                    # UI update on main thread
                                    self.root.after(0, self._add_activity, f"{datetime.now().strftime('%H:%M')} - {name} ({uid})")
                            # store raw small-frame box
                            detected.append({"name": name, "id": uid, "box_small": loc, "distance": best_dist})
                        else:
                            detected.append({"name": None, "id": None, "box_small": loc, "distance": None})
                else:
                    for loc in face_locs:
                        detected.append({"name": None, "id": None, "box_small": loc, "distance": None})
                self.current_faces = detected
                if detected:
                    first = detected[0]
                    if first.get("name"):
                        self.root.after(0, self._update_profile_display, first["name"], first["id"])
                    else:
                        self.root.after(0, self._update_profile_display, "Unknown", "-")
            except Exception:
                logger.exception("Recognition worker error")

    def _update_profile_display(self, name, uid):
        self.name_var.set(name)
        self.id_var.set(uid)
        path = DB_DIR / f"{name}-{uid}.jpg"
        self.profile_canvas.delete("all")
        if path.exists():
            try:
                img = Image.open(path).resize((200,200), Image.Resampling.LANCZOS)
                mask = Image.new("L", (200,200), 0)
                draw = ImageDraw.Draw(mask)
                draw.ellipse((0,0,200,200), fill=255)
                out = Image.new("RGB",(200,200),(30,41,59))
                out.paste(img, (0,0), mask)
                photo = ImageTk.PhotoImage(out)
                self.profile_canvas.create_image(100,100, image=photo)
                self.profile_canvas.image = photo
            except Exception:
                logger.exception("Failed loading profile image")
                self.profile_canvas.create_text(100,100, text="👤", fill="white", font=("Segoe UI", 48))
        else:
            self.profile_canvas.create_text(100,100, text="👤", fill="white", font=("Segoe UI", 48))

    def _add_activity(self, text):
        try:
            self.activity_listbox.insert(0, text)
            if self.activity_listbox.size() > 20:
                self.activity_listbox.delete(20)
        except Exception:
            logger.exception("Failed adding activity")

    # UI windows
    def open_register_window(self):
        RegisterWindow(self.root, self.camera_manager, self._on_new_registration, app=self)

    def _on_new_registration(self, name, uid, orig_path):
        # compute encoding and update cache (under lock)
        try:
            with face_recognition_lock:
                image = face_recognition.load_image_file(str(orig_path))
                encs = face_recognition.face_encodings(image)
            if encs:
                enc = encs[0]
                self.known_encodings.append(enc)
                self.known_names.append(name)
                self.known_ids.append(uid)
                save_encodings({"encodings": self.known_encodings, "names": self.known_names, "ids": self.known_ids})
                logger.info("Added encoding for %s (%s)", name, uid)
            else:
                logger.warning("No encoding found for registered image %s", orig_path)
        except Exception:
            logger.exception("Failed adding encoding after registration")

    def open_records(self):
        AttendanceViewer(self.root)

    def open_statistics(self):
        StatisticsWindow(self.root)

    def open_settings(self):
        SettingsWindow(self.root, self.config, CONFIG_FILE)

    def on_close(self):
        self.updating = False
        try:
            self.camera_manager.stop()
        except Exception:
            pass
        try:
            self.root.destroy()
        except Exception:
            pass

    def run(self):
        self.root.mainloop()

# -----------------------------
# Register window (with face_recognition calls wrapped in lock)
# -----------------------------
class RegisterWindow:
    def __init__(self, parent, camera_manager: CameraManager, callback, app: AttendanceApp = None):
        self.parent = parent
        self.camera_manager = camera_manager
        self.callback = callback
        self.app = app

        self.win = tk.Toplevel(parent)
        self.win.title("Register Student")
        win_w = DISPLAY_WIDTH + 420
        win_h = DISPLAY_HEIGHT + 80
        self.win.geometry(f"{win_w}x{win_h}")
        self.win.transient(parent)
        self.win.grab_set()
        self.win.protocol("WM_DELETE_WINDOW", self.on_close)

        self.captured_image = None
        self.running = True

        self.create_ui()
        self.win.after(100, self.update_preview_loop)

    def create_ui(self):
        main = tk.Frame(self.win, bg="#0a0e27")
        main.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)

        left = tk.Frame(main, bg="#0a0e27")
        left.pack(side=tk.LEFT, padx=8, pady=8)

        tk.Label(left, text="Camera Preview", bg="#0a0e27", fg="white", font=("Segoe UI", 14)).pack(pady=6)
        preview_frame = tk.Frame(left, bg="#8b5cf6", width=DISPLAY_WIDTH, height=DISPLAY_HEIGHT, bd=6, relief=tk.RAISED)
        preview_frame.pack()
        preview_frame.pack_propagate(False)

        inner = tk.Frame(preview_frame, bg="#000000", width=DISPLAY_WIDTH-12, height=DISPLAY_HEIGHT-12)
        inner.place(x=6, y=6)
        inner.pack_propagate(False)

        self.preview_label = tk.Label(inner, bg="#000000", text="Loading camera...", fg="white", font=("Segoe UI", 14))
        self.preview_label.place(x=0, y=0, width=DISPLAY_WIDTH-12, height=DISPLAY_HEIGHT-12)

        right = tk.Frame(main, bg="#252b45", width=380)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=8, pady=8)
        right.pack_propagate(False)

        tk.Label(right, text="Student Details", bg="#252b45", fg="white", font=("Segoe UI", 16, "bold")).pack(pady=8)
        tk.Label(right, text="Full Name", bg="#252b45", fg="white").pack(anchor="w", padx=12)
        self.name_entry = tk.Entry(right, font=("Segoe UI", 12))
        self.name_entry.pack(fill=tk.X, padx=12, pady=6)
        tk.Label(right, text="Student ID", bg="#252b45", fg="white").pack(anchor="w", padx=12)
        self.id_entry = tk.Entry(right, font=("Segoe UI", 12))
        self.id_entry.pack(fill=tk.X, padx=12, pady=6)

        # Larger buttons (consistent)
        btn_font = ("Segoe UI", 12, "bold")
        tk.Button(right, text="Capture", command=self.capture_image, bg="#10b981", fg="white",
                  font=btn_font, width=18, height=2).pack(padx=12, pady=6)
        tk.Button(right, text="Save", command=self.save_student, bg="#6366f1", fg="white",
                  font=btn_font, width=18, height=2).pack(padx=12, pady=6)
        tk.Button(right, text="Retake", command=self.retake, bg="#f97316", fg="white",
                  font=btn_font, width=18, height=2).pack(padx=12, pady=6)
        tk.Button(right, text="Close", command=self.on_close, font=btn_font, width=18, height=2).pack(padx=12, pady=6)

    def update_preview_loop(self):
        if not getattr(self, "running", False):
            return
        frame = None
        try:
            latest = None
            while True:
                try:
                    latest = self.camera_manager.display_queue.get_nowait()
                except queue.Empty:
                    break
            frame = latest
        except Exception:
            frame = None

        if frame is not None:
            try:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(rgb)
                image.thumbnail((DISPLAY_WIDTH-12, DISPLAY_HEIGHT-12), Image.Resampling.BILINEAR)
                imgtk = ImageTk.PhotoImage(image=image)
                self.preview_label.configure(image=imgtk, text="")
                self.preview_label.image = imgtk
            except Exception:
                logger.exception("Failed updating register preview")
        if self.running:
            self.win.after(50, self.update_preview_loop)

    def capture_image(self):
        frame = self.camera_manager.read_latest_for_registration()
        if frame is None:
            messagebox.showerror("Error", "No camera frame available to capture.")
            return
        # keep a copy detached from camera buffers
        self.captured_image = frame.copy()
        messagebox.showinfo("Captured", "Image captured. Click Save to register.")

    def retake(self):
        self.captured_image = None
        messagebox.showinfo("Retake", "You can capture a new photo now.")

    def save_student(self):
        name = self.name_entry.get().strip()
        uid = self.id_entry.get().strip()
        if not name or not uid:
            messagebox.showerror("Error", "Please provide both name and ID.")
            return
        if self.captured_image is None:
            messagebox.showerror("Error", "No captured image. Click Capture first.")
            return
        try:
            # Convert a copy to RGB
            frame_copy = self.captured_image.copy()
            rgb = cv2.cvtColor(frame_copy, cv2.COLOR_BGR2RGB)

            # Run face detection/encoding under the global lock to avoid concurrent native calls
            with face_recognition_lock:
                face_locs = face_recognition.face_locations(rgb, model="hog", number_of_times_to_upsample=1)

            h, w = frame_copy.shape[:2]
            crop = None
            if face_locs:
                # find largest face
                areas = [(b - t)*(r - l) for (t,r,b,l) in face_locs]
                idx = int(np.argmax(areas))
                top, right, bottom, left = face_locs[idx]
                face_h = bottom - top
                desired_h = int(face_h * 2.2)
                desired_w = int(desired_h * 0.75)
                cx = (left + right)//2
                left_crop = max(0, cx - desired_w//2)
                top_crop = max(0, top - int(face_h*0.3))
                right_crop = min(w, left_crop + desired_w)
                bottom_crop = min(h, top_crop + desired_h)
                # validate
                if right_crop - left_crop > 10 and bottom_crop - top_crop > 10:
                    crop = frame_copy[top_crop:bottom_crop, left_crop:right_crop].copy()
            if crop is None:
                # fallback center crop sized to THUMBNAIL_SIZE
                cw, ch = THUMBNAIL_SIZE
                cx, cy = w//2, h//2
                left_crop = max(0, cx - cw//2)
                top_crop = max(0, cy - ch//2)
                right_crop = min(w, left_crop + cw)
                bottom_crop = min(h, top_crop + ch)
                crop = frame_copy[top_crop:bottom_crop, left_crop:right_crop].copy()

            if crop is None or crop.size == 0:
                messagebox.showerror("Error", "Failed to prepare crop for saving. Try retake.")
                return

            # Save thumbnail-quality image for recognition database
            fname = f"{name}-{uid}.jpg"
            path = DB_DIR / fname
            try:
                thumb = cv2.resize(crop, THUMBNAIL_SIZE, interpolation=cv2.INTER_LANCZOS4)
                cv2.imwrite(str(path), thumb, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
            except Exception:
                # final fallback: write the original full captured image
                try:
                    cv2.imwrite(str(path), frame_copy, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
                except Exception:
                    logger.exception("Failed to write student image")
                    messagebox.showerror("Error", "Failed to save student image. See logs.")
                    return

            # notify app to add encoding (this function acquires lock itself)
            if callable(self.callback):
                try:
                    # call on main thread
                    self.win.after(0, self.callback, name, uid, path)
                except Exception:
                    try:
                        self.callback(name, uid, path)
                    except Exception:
                        logger.exception("Callback failed after registration")
            messagebox.showinfo("Saved", f"Student {name} ({uid}) saved.")
            self.on_close()
        except Exception:
            logger.exception("Failed saving student")
            messagebox.showerror("Error", "Failed to save student. See logs.")

    def on_close(self):
        self.running = False
        try:
            self.win.destroy()
        except Exception:
            pass

# -----------------------------
# Attendance viewer & statistics (CSV)
# -----------------------------
class AttendanceViewer:
    """
    Improved Attendance Records viewer with:
    - Dark themed header
    - Date controls (previous / next / manual)
    - Search/filter by name or ID (live)
    - Refresh and Export filtered/full CSV
    - Styled Treeview with alternating rows and click-to-sort columns
    """
    def __init__(self, parent):
        self.parent = parent
        self.win = tk.Toplevel(parent)
        self.win.title("Attendance Records")
        self.win.geometry("1050x720")
        self.win.configure(bg="#0f172a")
        self.win.transient(parent)
        self.win.grab_set()

        self._sort_col = None
        self._sort_desc = False

        self.create_ui()
        self.load_data()

    def create_ui(self):
        colors = {
            "bg": "#0f172a",
            "card": "#111827",
            "muted": "#94a3b8",
            "accent": "#6366f1",
            "accent2": "#10b981",
            "text": "white"
        }

        # Header
        header = tk.Frame(self.win, bg=colors["card"], height=84)
        header.pack(fill=tk.X)
        header.pack_propagate(False)

        left_h = tk.Frame(header, bg=colors["card"])
        left_h.pack(side=tk.LEFT, padx=20, pady=12)
        tk.Label(left_h, text="📊 Attendance Records", font=("Segoe UI", 18, "bold"),
                 bg=colors["card"], fg=colors["text"]).pack(anchor="w")
        tk.Label(left_h, text="View, filter and export daily attendance", font=("Segoe UI", 10),
                 bg=colors["card"], fg=colors["muted"]).pack(anchor="w")

        # Controls
        ctrl = tk.Frame(header, bg=colors["card"])
        ctrl.pack(side=tk.RIGHT, padx=20, pady=12)

        # Date navigation
        date_frame = tk.Frame(ctrl, bg=colors["card"])
        date_frame.pack(side=tk.LEFT, padx=(0,12))
        self.date_var = tk.StringVar(value=datetime.now().date().isoformat())
        tk.Button(date_frame, text="◀", command=self._prev_date, bg=colors["card"], fg=colors["text"],
                  relief=tk.FLAT).pack(side=tk.LEFT, padx=2)
        self.date_entry = tk.Entry(date_frame, textvariable=self.date_var, width=12, justify="center",
                                   font=("Segoe UI", 11))
        self.date_entry.pack(side=tk.LEFT, padx=4)
        tk.Button(date_frame, text="▶", command=self._next_date, bg=colors["card"], fg=colors["text"],
                  relief=tk.FLAT).pack(side=tk.LEFT, padx=2)
        tk.Button(date_frame, text="Refresh", command=self.load_data, bg=colors["accent"], fg="white",
                  font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT, padx=(8,0))

        # Search box
        search_frame = tk.Frame(ctrl, bg=colors["card"])
        search_frame.pack(side=tk.LEFT, padx=(10,8))
        tk.Label(search_frame, text="Search:", bg=colors["card"], fg=colors["muted"], font=("Segoe UI", 10)).pack(side=tk.LEFT)
        self.search_var = tk.StringVar()
        self.search_var.trace_add("write", lambda *_: self._apply_filter())
        search_entry = tk.Entry(search_frame, textvariable=self.search_var, width=22, font=("Segoe UI", 11))
        search_entry.pack(side=tk.LEFT, padx=6)

        # Export button
        export_btn = tk.Button(ctrl, text="Export (filtered/full)", command=self.export_csv_prompt,
                               bg="#10b981", fg="white", font=("Segoe UI", 10, "bold"))
        export_btn.pack(side=tk.LEFT, padx=(10,0))

        # Table area
        body = tk.Frame(self.win, bg=colors["bg"])
        body.pack(fill=tk.BOTH, expand=True, padx=16, pady=12)

        # Styled treeview container
        style = ttk.Style(self.win)
        style.theme_use("clam")
        style.configure("Records.Treeview",
                        background=colors["card"],
                        fieldbackground=colors["card"],
                        foreground=colors["text"],
                        rowheight=26,
                        font=("Segoe UI", 10))
        style.configure("Records.Treeview.Heading",
                        font=("Segoe UI", 11, "bold"),
                        foreground=colors["text"],
                        background=colors["card"])
        style.map("Records.Treeview", background=[("selected", colors["accent"])])
        # create alternating row tags
        self.tree = ttk.Treeview(body, columns=("Name", "ID", "Time", "Status"),
                                 show="headings", style="Records.Treeview")
        for col in ("Name", "ID", "Time", "Status"):
            self.tree.heading(col, text=col, command=lambda c=col: self._on_heading_click(c))
            self.tree.column(col, anchor="center")
        vsb = ttk.Scrollbar(body, orient="vertical", command=self.tree.yview)
        hsb = ttk.Scrollbar(body, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, weight=1)

        # note: for striping we will set tags on insertion
        self._rows_data = []  # store raw rows for filtering/sorting

    # Date helpers
    def _prev_date(self):
        try:
            d = datetime.fromisoformat(self.date_var.get()).date()
        except Exception:
            d = datetime.now().date()
        d = d - timedelta(days=1)
        self.date_var.set(d.isoformat())
        self.load_data()

    def _next_date(self):
        try:
            d = datetime.fromisoformat(self.date_var.get()).date()
        except Exception:
            d = datetime.now().date()
        d = d + timedelta(days=1)
        self.date_var.set(d.isoformat())
        self.load_data()

    # Load and render CSV into tree (keeps original order)
    def load_data(self):
        # clear
        for i in self.tree.get_children():
            self.tree.delete(i)
        self._rows_data.clear()

        date_str = self.date_var.get()
        path = ATT_DIR / f"attendance_{date_str}.csv"
        if not path.exists():
            return

        try:
            with open(path, "r", encoding="utf-8") as f:
                lines = f.readlines()
            for row in lines[1:]:
                parts = row.strip().split(",")
                if len(parts) >= 4:
                    self._rows_data.append(parts[:4])
        except Exception:
            logger.exception("Failed loading CSV %s", path)
            messagebox.showerror("Error", "Failed loading attendance. See logs.")
            return

        # apply filtering and sorting then display
        self._apply_filter()

    def _apply_filter(self):
        pattern = self.search_var.get().strip().lower()
        rows = self._rows_data
        if pattern:
            rows = [r for r in rows if pattern in r[0].lower() or pattern in r[1].lower()]
        # sort if needed
        if self._sort_col:
            idx = {"Name": 0, "ID": 1, "Time": 2, "Status": 3}[self._sort_col]
            rows = sorted(rows, key=lambda r: r[idx], reverse=self._sort_desc)
        # display
        for i in self.tree.get_children():
            self.tree.delete(i)
        for idx, r in enumerate(rows):
            tag = "odd" if idx % 2 == 0 else "even"
            self.tree.insert("", tk.END, values=r, tags=(tag,))
        # configure tag styles (striping)
        self.tree.tag_configure("odd", background="#0b1220")
        self.tree.tag_configure("even", background="#0f172a")

    # Sorting handler
    def _on_heading_click(self, col):
        if self._sort_col == col:
            self._sort_desc = not self._sort_desc
        else:
            self._sort_col = col
            self._sort_desc = False
        self._apply_filter()

    # Prompt user whether to export filtered or full CSV
    def export_csv_prompt(self):
        date_str = self.date_var.get()
        path = ATT_DIR / f"attendance_{date_str}.csv"
        if not path.exists():
            messagebox.showwarning("No data", "No CSV for that date")
            return
        # simple dialog: ask for export scope
        choice = messagebox.askquestion("Export", "Export filtered rows only? (No = full CSV)", icon="question")
        export_filtered = (choice == "yes")
        save = filedialog.asksaveasfilename(defaultextension=".csv", initialfile=path.name)
        if not save:
            return
        try:
            if not export_filtered:
                with open(path, "r", encoding="utf-8") as src, open(save, "w", encoding="utf-8") as dst:
                    dst.write(src.read())
            else:
                # write header then current displayed rows
                headers = "Name,ID,Time,Status\n"
                with open(save, "w", encoding="utf-8") as dst:
                    dst.write(headers)
                    for iid in self.tree.get_children():
                        vals = self.tree.item(iid, "values")
                        dst.write(",".join(vals) + "\n")
            messagebox.showinfo("Exported", "CSV exported successfully.")
        except Exception:
            logger.exception("Export failed")
            messagebox.showerror("Error", "Export failed; see logs.")

class StatisticsWindow:
    """
    Improved Statistics window
    - Attractive stat cards
    - 7-day mini bar chart
    - Export summary button
    """
    def __init__(self, parent):
        self.parent = parent
        self.win = tk.Toplevel(parent)
        self.win.title("Attendance Statistics")
        self.win.geometry("760x520")
        self.win.configure(bg="#0f172a")
        self.win.transient(parent)
        self.win.grab_set()
        self.create_ui()
        self.refresh_stats()

    def create_ui(self):
        bg = "#0f172a"
        card_bg = "#111827"
        accent = "#6366f1"
        text = "white"
        muted = "#94a3b8"

        header = tk.Frame(self.win, bg=card_bg, height=80)
        header.pack(fill=tk.X)
        header.pack_propagate(False)
        tk.Label(header, text="📈 Attendance Statistics", font=("Segoe UI", 18, "bold"),
                 bg=card_bg, fg=text).pack(side=tk.LEFT, padx=20, pady=16)
        tk.Button(header, text="Refresh", command=self.refresh_stats, bg=accent, fg="white",
                  font=("Segoe UI", 10, "bold")).pack(side=tk.RIGHT, padx=20, pady=16)

        body = tk.Frame(self.win, bg=bg)
        body.pack(fill=tk.BOTH, expand=True, padx=20, pady=12)

        # Top stat cards
        top_frame = tk.Frame(body, bg=bg)
        top_frame.pack(fill=tk.X, pady=(0,12))

        self._card_total = self._make_card(top_frame, "Total Students", "—")
        self._card_today = self._make_card(top_frame, "Today's Attendance", "—", color="#10b981")
        self._card_week = self._make_card(top_frame, "Last 7 days", "—", color="#8b5cf6")

        # Chart + details
        lower = tk.Frame(body, bg=bg)
        lower.pack(fill=tk.BOTH, expand=True)

        left = tk.Frame(lower, bg=bg, width=420)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        left.pack_propagate(False)

        right = tk.Frame(lower, bg=bg, width=300)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)

        tk.Label(left, text="Last 7 days attendance", bg=bg, fg=muted, font=("Segoe UI", 11)).pack(anchor="w", pady=(0,8))
        # Canvas for bar chart
        self.chart_canvas = tk.Canvas(left, bg="#071025", height=220, highlightthickness=0)
        self.chart_canvas.pack(fill=tk.X, pady=(0,12))

        # Right side details and export
        tk.Label(right, text="Summary", bg=bg, fg=muted, font=("Segoe UI", 11, "bold")).pack(anchor="nw", padx=6, pady=(6,8))
        self.summary_text = tk.Text(right, width=34, height=12, bg="#081226", fg="white", wrap=tk.WORD, bd=0)
        self.summary_text.pack(padx=10, pady=(0,8))
        tk.Button(right, text="Export Summary", command=self.export_summary, bg="#10b981", fg="white",
                  font=("Segoe UI", 10, "bold")).pack(pady=(6,0))

    def _make_card(self, parent, title, value, color=None):
        card_bg = "#0b1220"
        frame = tk.Frame(parent, bg=card_bg, relief=tk.RAISED, bd=1)
        frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=8)
        tk.Label(frame, text=title, bg=card_bg, fg="#94a3b8", font=("Segoe UI", 10)).pack(anchor="w", padx=12, pady=(12,0))
        val_lbl = tk.Label(frame, text=value, bg=card_bg, fg=(color if color else "white"),
                           font=("Segoe UI", 20, "bold"))
        val_lbl.pack(anchor="w", padx=12, pady=(6,12))
        return val_lbl

    def refresh_stats(self):
        # compute stats
        total_students = len(list(DB_DIR.glob("*.jpg")))
        today_file = attendance_csv_path_for_date(datetime.now())
        today_count = 0
        if today_file.exists():
            try:
                with open(today_file, "r", encoding="utf-8") as f:
                    today_count = max(0, len(f.readlines()) - 1)
            except Exception:
                logger.exception("Failed reading today file")
        last7 = []
        dates = []
        for i in range(6, -1, -1):
            d = datetime.now().date() - timedelta(days=i)
            dates.append(d.isoformat())
            p = ATT_DIR / f"attendance_{d.isoformat()}.csv"
            c = 0
            if p.exists():
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        c = max(0, len(f.readlines()) - 1)
                except Exception:
                    logger.exception("Failed reading %s", p)
            last7.append(c)

        # update cards
        self._card_total.config(text=str(total_students))
        self._card_today.config(text=str(today_count))
        self._card_week.config(text=str(sum(last7)))

        # update chart
        self._draw_bar_chart(dates, last7)

        # update summary text
        avg = round((sum(last7)/7) if last7 else 0, 1)
        summary = (
            f"Total students in DB: {total_students}\n"
            f"Today's attendance: {today_count}\n"
            f"Last 7 days total: {sum(last7)}\n"
            f"Average per day (7 days): {avg}\n\n"
            "Day-by-day:\n"
        )
        for d, c in zip(dates, last7):
            summary += f"  {d}: {c}\n"
        self.summary_text.delete("1.0", tk.END)
        self.summary_text.insert(tk.END, summary)

    def _draw_bar_chart(self, labels, values):
        self.chart_canvas.delete("all")
        w = int(self.chart_canvas.winfo_width() or self.chart_canvas['width'])
        h = int(self.chart_canvas.winfo_height() or 220)
        padding = 24
        left = padding
        right = w - padding
        top = padding
        bottom = h - padding
        # safety
        if right - left < 10:
            return
        maxv = max(values) if values else 1
        n = len(values)
        bar_w = max(12, (right - left) // (n * 2))
        gap = (right - left - n * bar_w) // max(1, n - 1) if n > 1 else 0
        x = left
        for i, v in enumerate(values):
            # compute height
            bar_h = 0 if maxv == 0 else int((v / maxv) * (bottom - top))
            y0 = bottom - bar_h
            y1 = bottom
            color = "#6366f1" if v > 0 else "#223049"
            # bar
            self.chart_canvas.create_rectangle(x, y0, x + bar_w, y1, fill=color, outline="")
            # label (date short) under bar
            lbl = labels[i].split("-")[2]  # day number
            self.chart_canvas.create_text(x + bar_w//2, bottom + 12, text=lbl, fill="#94a3b8", font=("Segoe UI", 9))
            # value on top
            self.chart_canvas.create_text(x + bar_w//2, y0 - 10, text=str(v), fill="white", font=("Segoe UI", 9, "bold"))
            x += bar_w + gap

    def export_summary(self):
        save = filedialog.asksaveasfilename(defaultextension=".txt", initialfile="attendance_summary.txt")
        if not save:
            return
        try:
            with open(save, "w", encoding="utf-8") as f:
                f.write(self.summary_text.get("1.0", tk.END))
            messagebox.showinfo("Exported", "Summary exported successfully.")
        except Exception:
            logger.exception("Export summary failed")
            messagebox.showerror("Error", "Export failed; see logs.")


# -----------------------------
# Settings window (change admin password)
# -----------------------------
class SettingsWindow:
    """
    Modern settings window
    - Dark theme, consistent with main UI
    - Shows admin username
    - Change admin password
    - Rebuild face encodings cache
    - Quick open: db, attendance, log file
    """
    def __init__(self, parent, config, config_path):
        self.parent = parent
        self.config = config
        self.config_path = config_path

        self.win = tk.Toplevel(parent)
        self.win.title("Settings")
        self.win.geometry("600x420")
        self.win.configure(bg="#0f172a")
        self.win.transient(parent)
        self.win.grab_set()

        self._create_ui()

    def _create_ui(self):
        bg = "#0f172a"
        card_bg = "#111827"
        accent = "#6366f1"
        accent_green = "#10b981"
        text = "white"
        muted = "#94a3b8"

        # Header
        header = tk.Frame(self.win, bg=card_bg, height=80)
        header.pack(fill=tk.X)
        header.pack_propagate(False)

        tk.Label(header,
                 text="⚙ Settings",
                 bg=card_bg,
                 fg=text,
                 font=("Segoe UI", 18, "bold")).pack(anchor="w", padx=20, pady=(14, 0))

        tk.Label(header,
                 text="Manage admin account, encodings, and data folders",
                 bg=card_bg,
                 fg=muted,
                 font=("Segoe UI", 10)).pack(anchor="w", padx=20)

        body = tk.Frame(self.win, bg=bg)
        body.pack(fill=tk.BOTH, expand=True, padx=20, pady=16)

        # Use a grid with two columns
        body.grid_columnconfigure(0, weight=1)
        body.grid_columnconfigure(1, weight=1)

        # -------- Admin card --------
        admin_card = tk.Frame(body, bg=card_bg, bd=1, relief=tk.RIDGE)
        admin_card.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)

        tk.Label(admin_card, text="Admin Account",
                 bg=card_bg, fg=text, font=("Segoe UI", 13, "bold")).pack(anchor="w", padx=14, pady=(12, 2))

        tk.Label(admin_card, text="Configure login credentials used for registration.",
                 bg=card_bg, fg=muted, font=("Segoe UI", 9)).pack(anchor="w", padx=14, pady=(0, 10))

        username = self.config.get("admin", {}).get("username", "admin")
        row_admin = tk.Frame(admin_card, bg=card_bg)
        row_admin.pack(fill=tk.X, padx=14, pady=(4, 8))
        tk.Label(row_admin, text="Username:", bg=card_bg, fg=muted,
                 font=("Segoe UI", 10)).pack(side=tk.LEFT)
        tk.Label(row_admin, text=username, bg=card_bg, fg=text,
                 font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT, padx=(6, 0))

        tk.Button(admin_card,
                  text="Change admin password",
                  command=self.change_password,
                  bg=accent,
                  fg="white",
                  activebackground="#4f46e5",
                  activeforeground="white",
                  relief=tk.FLAT,
                  font=("Segoe UI", 10, "bold"),
                  padx=10, pady=6).pack(padx=14, pady=(6, 14), anchor="w")

        # -------- Encodings / maintenance card --------
        enc_card = tk.Frame(body, bg=card_bg, bd=1, relief=tk.RIDGE)
        enc_card.grid(row=0, column=1, sticky="nsew", padx=8, pady=8)

        tk.Label(enc_card, text="Face Encodings",
                 bg=card_bg, fg=text, font=("Segoe UI", 13, "bold")).pack(anchor="w", padx=14, pady=(12, 2))

        tk.Label(enc_card,
                 text="If recognition behaves strangely after adding/removing\n"
                      "students, rebuild the face encodings cache.",
                 bg=card_bg, fg=muted, font=("Segoe UI", 9), justify="left"
                 ).pack(anchor="w", padx=14, pady=(0, 10))

        tk.Button(enc_card,
                  text="Rebuild encodings from DB images",
                  command=self.rebuild_encodings,
                  bg=accent_green,
                  fg="white",
                  activebackground="#059669",
                  activeforeground="white",
                  relief=tk.FLAT,
                  font=("Segoe UI", 10, "bold"),
                  padx=10, pady=6).pack(padx=14, pady=(6, 6), anchor="w")

        tk.Label(enc_card,
                 text=f"DB folder: {DB_DIR}",
                 bg=card_bg, fg=muted, font=("Segoe UI", 8),
                 wraplength=250, justify="left").pack(anchor="w", padx=14, pady=(4, 8))

        # -------- Data / folders card --------
        data_card = tk.Frame(body, bg=card_bg, bd=1, relief=tk.RIDGE)
        data_card.grid(row=1, column=0, columnspan=2, sticky="nsew", padx=8, pady=8)

        tk.Label(data_card, text="Data & Folders",
                 bg=card_bg, fg=text, font=("Segoe UI", 13, "bold")).pack(anchor="w", padx=14, pady=(12, 2))

        tk.Label(data_card,
                 text="Quickly open folders and logs used by this application.",
                 bg=card_bg, fg=muted, font=("Segoe UI", 9)).pack(anchor="w", padx=14, pady=(0, 10))

        row_btns = tk.Frame(data_card, bg=card_bg)
        row_btns.pack(anchor="w", padx=14, pady=(4, 10))

        btn_style = dict(bg="#1f2937", fg="white",
                         activebackground="#374151",
                         activeforeground="white",
                         relief=tk.FLAT,
                         font=("Segoe UI", 9, "bold"),
                         padx=10, pady=4)

        tk.Button(row_btns, text="Open db folder",
                  command=lambda: self.open_folder(DB_DIR), **btn_style).pack(side=tk.LEFT, padx=(0, 8))

        tk.Button(row_btns, text="Open attendance folder",
                  command=lambda: self.open_folder(ATT_DIR), **btn_style).pack(side=tk.LEFT, padx=(0, 8))

        tk.Button(row_btns, text="Open log file",
                  command=self.open_log_file, **btn_style).pack(side=tk.LEFT, padx=(0, 8))

        # Close button at bottom-right
        footer = tk.Frame(self.win, bg=bg)
        footer.pack(fill=tk.X, pady=(0, 8))
        tk.Button(footer, text="Close",
                  command=self.win.destroy,
                  bg="#1f2937", fg="white",
                  activebackground="#374151",
                  activeforeground="white",
                  relief=tk.FLAT,
                  font=("Segoe UI", 10, "bold"),
                  padx=14, pady=6).pack(side=tk.RIGHT, padx=20)

    # ----------------- Actions -----------------

    def change_password(self):
        # Same logic as before, but kept here so UI just looks nicer
        current = simpledialog.askstring("Current Password",
                                         "Enter current admin password:",
                                         show="*",
                                         parent=self.win)
        if current is None:
            return
        if not pbkdf2_verify(current, self.config["admin"]["password"]):
            messagebox.showerror("Error", "Current password is incorrect.", parent=self.win)
            return

        newpwd = simpledialog.askstring("New Password",
                                        "Enter new password:",
                                        show="*",
                                        parent=self.win)
        if not newpwd:
            return
        confirm = simpledialog.askstring("Confirm Password",
                                         "Confirm new password:",
                                         show="*",
                                         parent=self.win)
        if newpwd != confirm:
            messagebox.showerror("Error", "Passwords do not match.", parent=self.win)
            return

        self.config["admin"]["password"] = pbkdf2_hash_password(newpwd)
        save_json(self.config_path, self.config)
        messagebox.showinfo("Success", "Admin password updated successfully.", parent=self.win)

    def rebuild_encodings(self):
        try:
            rebuild_encodings_from_images()
            messagebox.showinfo(
                "Encodings rebuilt",
                "Face encodings cache has been rebuilt from images in the db folder.",
                parent=self.win
            )
        except Exception:
            logger.exception("Rebuild encodings failed")
            messagebox.showerror("Error", "Failed to rebuild encodings. Check logs for details.", parent=self.win)

    def open_folder(self, path: Path):
        try:
            path.mkdir(parents=True, exist_ok=True)
            # Windows: os.startfile; other OS may need different handling
            if hasattr(os, "startfile"):
                os.startfile(str(path))
            else:
                messagebox.showinfo("Folder path", f"Folder: {path}", parent=self.win)
        except Exception:
            logger.exception("Open folder failed")
            messagebox.showerror("Error", f"Could not open folder:\n{path}", parent=self.win)

    def open_log_file(self):
        try:
            log_path = LOG_FILE
            if not log_path.exists():
                # create empty log file
                log_path.write_text("", encoding="utf-8")
            if hasattr(os, "startfile"):
                os.startfile(str(log_path))
            else:
                messagebox.showinfo("Log file path", f"Log file: {log_path}", parent=self.win)
        except Exception:
            logger.exception("Open log file failed")
            messagebox.showerror("Error", "Could not open log file.", parent=self.win)


# -----------------------------
# Run
# -----------------------------
if __name__ == "__main__":
    try:
        # ensure folders exist
        DB_DIR.mkdir(parents=True, exist_ok=True)
        ATT_DIR.mkdir(parents=True, exist_ok=True)
        app = AttendanceApp()
        app.run()
    except Exception:
        logger.exception("Application crashed")
