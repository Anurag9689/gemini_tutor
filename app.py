import streamlit as st
import fitz  # PyMuPDF
from google import genai
from google.genai import types
import json
import os
import time
from PIL import Image
import threading
from dotenv import load_dotenv
import re
import logging
import soundfile as sf # For FLAC support
import numpy as np # Required for audio processing

# --- CONFIGURATION ---
load_dotenv()

# 1. SETUP LOGGING
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("app_debug.log", mode='a'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# 2. AUTHENTICATION
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    st.error("🚨 API Key Error: GEMINI_API_KEY not found in .env file.")
    st.stop()

try:
    client = genai.Client(api_key=API_KEY)
except Exception as e:
    st.error(f"Failed to initialize Gemini Client: {e}")
    st.stop()

# Global Lock
API_CALL_LOCK = threading.Lock()
PROJECT_ROOT = "book_projects"
os.makedirs(PROJECT_ROOT, exist_ok=True)

# --- 1. STATE & PROJECT MANAGEMENT ---

class ProjectManager:
    def __init__(self, project_id=None, pdf_path=None):
        """
        Initialize with EITHER an existing project_id (folder name) OR a new pdf_path
        """
        if pdf_path:
            # Creating new project
            self.filename = os.path.basename(pdf_path).replace(".pdf", "")
            self.project_dir = os.path.join(PROJECT_ROOT, self.filename)
            self.pdf_path = os.path.join(self.project_dir, "source.pdf")
            
            os.makedirs(self.project_dir, exist_ok=True)
            
            # Copy PDF to project folder if it's new
            if not os.path.exists(self.pdf_path):
                import shutil
                shutil.copy(pdf_path, self.pdf_path)
        else:
            # Loading existing project
            self.filename = project_id
            self.project_dir = os.path.join(PROJECT_ROOT, self.filename)
            self.pdf_path = os.path.join(self.project_dir, "source.pdf")

        self.state_file = os.path.join(self.project_dir, "state.json")
        self.cache_dir = os.path.join(self.project_dir, "cache")
        os.makedirs(self.cache_dir, exist_ok=True)
        self.state = self._load_or_create_state()

    def _load_or_create_state(self):
        if os.path.exists(self.state_file):
            with open(self.state_file, "r") as f:
                return json.load(f)
        
        # New Project State
        try:
            doc = fitz.open(self.pdf_path)
            total_pages = len(doc)
            doc.close()
        except Exception:
            total_pages = 0

        initial_state = {
            "meta": {
                "title": self.filename,
                "total_pages": total_pages,
                "created_at": time.time()
            },
            "current_page": 0,
            "processed_pages": []
        }
        self.save_state(initial_state)
        return initial_state

    def save_state(self, state=None):
        if state: self.state = state
        with open(self.state_file, "w") as f:
            json.dump(self.state, f, indent=4)

    def get_page_assets(self, page_num):
        page_dir = os.path.join(self.cache_dir, f"page_{page_num}")
        os.makedirs(page_dir, exist_ok=True)
        
        # Check for FLAC first, then WAV (legacy support)
        flac_path = os.path.join(page_dir, "podcast.flac")
        wav_path = os.path.join(page_dir, "podcast.wav")
        
        audio_path = flac_path if os.path.exists(flac_path) else wav_path
        
        return {
            "dir": page_dir,
            "script": os.path.join(page_dir, "script.txt"),
            "audio": audio_path,
            "audio_flac": flac_path, # Explicit path for writer
            "image": os.path.join(page_dir, "page.png")
        }

    @staticmethod
    def list_projects():
        projects = []
        if os.path.exists(PROJECT_ROOT):
            for dirname in os.listdir(PROJECT_ROOT):
                dirpath = os.path.join(PROJECT_ROOT, dirname)
                state_path = os.path.join(dirpath, "state.json")
                if os.path.isdir(dirpath) and os.path.exists(state_path):
                    with open(state_path, "r") as f:
                        data = json.load(f)
                        projects.append({
                            "id": dirname,
                            "title": data['meta']['title'],
                            "pages": data['meta']['total_pages'],
                            "current": data['current_page'],
                            "progress": len(data.get('processed_pages', [])),
                            "last_updated": os.path.getmtime(state_path)
                        })
        # Sort by recently updated
        return sorted(projects, key=lambda x: x['last_updated'], reverse=True)

    def convert_all_to_flac(self):
        """Converts legacy WAV files to FLAC to save space."""
        converted_count = 0
        removed_size_mb = 0
        
        for page_num in self.state.get("processed_pages", []):
            assets = self.get_page_assets(page_num)
            wav_path = assets["audio"] # Might point to wav if flac doesn't exist
            flac_path = assets["audio_flac"]
            
            # If we found a wav file and no flac file
            if wav_path.endswith(".wav") and os.path.exists(wav_path) and not os.path.exists(flac_path):
                try:
                    # Read WAV
                    data, samplerate = sf.read(wav_path)
                    # Write FLAC
                    sf.write(flac_path, data, samplerate)
                    
                    # Calculate stats
                    wav_size = os.path.getsize(wav_path)
                    flac_size = os.path.getsize(flac_path)
                    removed_size_mb += (wav_size - flac_size) / (1024 * 1024)
                    
                    # Remove WAV
                    os.remove(wav_path)
                    converted_count += 1
                except Exception as e:
                    logger.error(f"Failed to convert {wav_path}: {e}")
                    
        return converted_count, removed_size_mb


# --- 2. WORKER LOGIC ---

def save_pcm_as_flac(pcm_data, filepath):
    """
    Saves raw PCM data (24kHz, 16-bit, Mono) as FLAC.
    """
    try:
        # Gemini sends 16-bit signed integer PCM
        audio_np = np.frombuffer(pcm_data, dtype=np.int16)
        sf.write(filepath, audio_np, 24000)
        return True
    except Exception as e:
        logger.error(f"Error saving FLAC file: {e}")
        return False

def extract_page_data(pdf_path, page_num):
    try:
        doc = fitz.open(pdf_path)
        page = doc.load_page(page_num)
        text = page.get_text()
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2)) 
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        doc.close()
        return text, img
    except Exception as e:
        logger.error(f"Error extracting page data: {e}")
        return "", None

def call_with_retry(func, *args, **kwargs):
    max_retries = 5
    with API_CALL_LOCK:
        for attempt in range(max_retries):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                error_str = str(e)
                if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                    logger.warning(f"⚠️ Quota Exceeded (Attempt {attempt+1}/{max_retries})")
                    match = re.search(r"retry in (\d+(\.\d+)?)s", error_str)
                    wait_time = float(match.group(1)) + 1 if match else 10 * (2 ** attempt)
                    logger.info(f"⏳ Sleeping {wait_time:.1f}s...")
                    time.sleep(wait_time)
                else:
                    raise e
        raise Exception("Max retries exceeded")

def generate_podcast_content(manager, page_num):
    assets = manager.get_page_assets(page_num)
    
    # Check if either FLAC or WAV exists
    if os.path.exists(assets["audio"]):
        return

    logger.info(f"🎬 Processing Page {page_num}...")
    text, img = extract_page_data(manager.pdf_path, page_num)
    if img: img.save(assets["image"])

    # 1. Script Generation
    system_instruction = """
    You are an expert educational podcast producer. Hosts: Liam (Male, Analytical), Dr. Anya (Female, Curious).
    Goal: Teach the book page content deeply.
    Rules: Analyze structure, explain diagrams, OUTPUT STRICTLY dialogue.
    Format:
    Liam: [Text]
    Dr. Anya: [Text]
    """
    
    logger.info(f"🧠 Generating Script (Page {page_num})...")
    try:
        response_script = call_with_retry(
            client.models.generate_content,
            model="gemini-3-pro-preview",
            contents=[system_instruction, f"Page Text: {text}", img],
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_level="high"),
                response_mime_type="text/plain"
            )
        )
        clean_transcript = response_script.text.replace("**", "").replace("##", "")
        with open(assets["script"], "w", encoding="utf-8") as f:
            f.write(clean_transcript)
    except Exception as e:
        logger.error(f"❌ Script Error: {e}")
        return

    # 2. Audio Generation
    logger.info(f"🗣️ Generating Audio (Page {page_num})...")
    try:
        response_audio = call_with_retry(
            client.models.generate_content,
            model="gemini-2.5-flash-preview-tts",
            contents=clean_transcript,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    multi_speaker_voice_config=types.MultiSpeakerVoiceConfig(
                        speaker_voice_configs=[
                            types.SpeakerVoiceConfig(speaker='Liam', voice_config=types.VoiceConfig(prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name='Kore'))),
                            types.SpeakerVoiceConfig(speaker='Dr. Anya', voice_config=types.VoiceConfig(prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name='Puck'))),
                        ]
                    )
                )
            )
        )
        raw_pcm_data = response_audio.candidates[0].content.parts[0].inline_data.data
        if raw_pcm_data:
            save_pcm_as_flac(raw_pcm_data, assets["audio_flac"])
            
            # Update State
            if page_num not in manager.state["processed_pages"]:
                manager.state["processed_pages"].append(page_num)
                manager.state["processed_pages"].sort() # Keep sorted
                manager.save_state()
            logger.info(f"🎉 Page {page_num} Done!")
    except Exception as e:
        logger.error(f"❌ Audio Error: {e}")

def background_worker(manager, start_page, num_pages=1):
    """
    Processes a specific batch of pages.
    """
    logger.info(f"🔧 Worker processing {num_pages} pages starting at {start_page}")
    for p in range(start_page, start_page + num_pages):
        if p < manager.state["meta"]["total_pages"]:
            try:
                generate_podcast_content(manager, p)
                if p not in manager.state["processed_pages"]: time.sleep(2)
            except Exception as e:
                logger.error(f"Worker Error page {p}: {e}")

# --- 3. UI VIEWS ---

def view_dashboard():
    st.title("📚 Library Dashboard")
    
    # Top Bar
    col1, col2 = st.columns([3, 1])
    with col1:
        st.write("Select a book to continue learning or upload a new one.")
    with col2:
        with st.popover("➕ New Project"):
            new_file = st.file_uploader("Upload PDF", type=["pdf"])
            if new_file:
                # Save temp
                temp_path = os.path.join(PROJECT_ROOT, "temp_upload.pdf")
                with open(temp_path, "wb") as f:
                    f.write(new_file.getbuffer())
                # Create Manager (which creates folder structure)
                pm = ProjectManager(pdf_path=temp_path)
                # Cleanup temp
                os.remove(temp_path)
                # Switch view
                st.session_state["active_project_id"] = pm.filename
                st.session_state["view"] = "project"
                st.rerun()

    st.divider()

    projects = ProjectManager.list_projects()
    
    if not projects:
        st.info("No books found. Upload a PDF to get started!")
        return

    # Project Grid
    for proj in projects:
        with st.container(border=True):
            c1, c2, c3 = st.columns([3, 2, 1])
            with c1:
                st.subheader(proj['title'])
                st.caption(f"ID: {proj['id']}")
            with c2:
                pct = proj['progress'] / max(proj['pages'], 1)
                st.progress(pct, text=f"Processed {proj['progress']} / {proj['pages']} pages")
                st.caption(f"Current Page: {proj['current'] + 1}")
            with c3:
                if st.button("Open Book ➔", key=f"btn_{proj['id']}", use_container_width=True):
                    st.session_state["active_project_id"] = proj['id']
                    st.session_state["view"] = "project"
                    st.rerun()

def view_project():
    project_id = st.session_state["active_project_id"]
    pm = ProjectManager(project_id=project_id)
    
    # Initialize page state from Project Manager if not set
    if "page" not in st.session_state or st.session_state.get("last_project") != project_id:
        st.session_state.page = pm.state["current_page"]
        st.session_state["last_project"] = project_id

    # --- SIDEBAR CONTROLS ---
    col2_width = 2
    with st.sidebar:
        if st.button("⬅ Back to Dashboard"):
            st.session_state["view"] = "dashboard"
            st.rerun()
        
        st.divider()
        st.header(pm.state['meta']['title'])
        
        # 1. Navigation Slider/Select
        processed_list = pm.state['processed_pages']
        max_proc = max(processed_list) if processed_list else 0
        
        # Allow jumping to any page up to the max processed + 1
        nav_options = list(range(0, pm.state['meta']['total_pages']))
        
        selected_page = st.selectbox(
            "Jump to Page", 
            options=nav_options, 
            index=st.session_state.page,
            format_func=lambda x: f"Page {x+1}" + (" ✅" if x in processed_list else "")
        )
        
        if selected_page != st.session_state.page:
            st.session_state.page = selected_page
            pm.state["current_page"] = selected_page
            pm.save_state()
            st.rerun()

        # 2. Image Resize
        st.divider()
        col2_width = st.slider("Page Width", 0.1, 2.8, 1.7, 0.1)
        
        # 3. FLAC Converter
        st.divider()
        with st.expander("⚙️ Storage Optimization"):
            if st.button("Convert WAVs to FLAC"):
                with st.spinner("Compressing audio..."):
                    count, saved_mb = pm.convert_all_to_flac()
                st.success(f"Converted {count} files. Saved {saved_mb:.2f} MB!")

    # --- MAIN CONTENT ---
    col1, col2 = st.columns([col2_width, 3 - col2_width])

    with col1:
        st.header(f"Page {st.session_state.page + 1}")
        text, img = extract_page_data(pm.pdf_path, st.session_state.page)
        if img:
            st.image(img, width='content')
        else:
            st.warning("No image content.")

    with col2:
        st.header("🎧 Podcast")
        
        assets = pm.get_page_assets(st.session_state.page)
        
        # Check if we have audio (FLAC or WAV)
        if os.path.exists(assets["audio"]):
            st.audio(assets["audio"]) # Streamlit handles FLAC automatically
            
            with st.expander("View Script"):
                if os.path.exists(assets["script"]):
                    with open(assets["script"], "r", encoding="utf-8") as f:
                        st.text(f.read())
            
            # --- NEXT PAGE ACTIONS ---
            # If we are at the edge of processed content, show manual triggers
            # Logic: If current page is processed, but next page is NOT processed
            next_page = st.session_state.page + 1
            if next_page < pm.state['meta']['total_pages'] and next_page not in processed_list:
                st.divider()
                st.info("End of processed content.")
                st.write("Generate next pages:")
                
                c_a, c_b, c_c = st.columns(3)
                if c_a.button("Process +1 Page"):
                    worker_thread = threading.Thread(target=background_worker, args=(pm, next_page, 1))
                    worker_thread.start()
                    st.toast("Started processing 1 page in background...")
                
                if c_b.button("Process +2 Pages"):
                    worker_thread = threading.Thread(target=background_worker, args=(pm, next_page, 2))
                    worker_thread.start()
                    st.toast("Started processing 2 pages in background...")

                if c_c.button("Process +3 Pages"):
                    worker_thread = threading.Thread(target=background_worker, args=(pm, next_page, 3))
                    worker_thread.start()
                    st.toast("Started processing 3 pages in background...")
                    
        else:
            # Page not processed yet
            st.info("🧠 This page hasn't been analyzed yet.")
            if st.button("Generate Podcast for this Page"):
                with st.spinner("Gemini 3 is thinking..."):
                    generate_podcast_content(pm, st.session_state.page)
                st.rerun()

        # Chat
        st.divider()
        st.subheader("💬 Chat")
        if "messages" not in st.session_state: st.session_state.messages = []
        
        for msg in st.session_state.messages:
            st.chat_message(msg["role"]).write(msg["content"])
            
        if prompt := st.chat_input("Ask about this page..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            st.chat_message("user").write(prompt)
            
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        with API_CALL_LOCK:
                            resp = client.models.generate_content(
                                model="gemini-3-pro-preview",
                                contents=[f"Context: {text}", f"Q: {prompt}", img],
                                config=types.GenerateContentConfig(thinking_config=types.ThinkingConfig(thinking_level="high"))
                            )
                        st.write(resp.text)
                        st.session_state.messages.append({"role": "assistant", "content": resp.text})
                    except Exception as e:
                        st.error(str(e))


# --- 4. APP ENTRY POINT ---

st.set_page_config(layout="wide", page_title="Gemini Book Tutor")

# View Router
if "view" not in st.session_state:
    st.session_state["view"] = "dashboard"

if st.session_state["view"] == "dashboard":
    view_dashboard()
else:
    view_project()