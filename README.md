# Gemini AI Book Tutor

A Streamlit application that turns PDF textbooks and technical papers into dual-host educational audio podcasts with contextual page-by-page Q&A, powered by Google Gemini.

> For a standalone interactive architecture walkthrough, open [readme.html](readme.html) in a browser.

## Features

- **Library Dashboard & Persistent State:** Upload PDFs via **New Project** and resume where you left off. Each book stores metadata, `current_page`, and `processed_pages` in `book_projects/<book>/state.json` alongside cached page assets (`page.png`, `script.txt`, `podcast.flac`).
- **Multimodal Page Reasoning:** Renders each PDF page at 2x resolution via PyMuPDF (`fitz`) and passes both extracted text and the page image to `gemini-3-pro-preview` (`thinking_level="high"`) to produce a structured two-host script (**Liam** and **Dr. Anya**).
- **Native Multi-Speaker Audio (FLAC):** Synthesizes dialogue audio with `gemini-2.5-flash-preview-tts` (`Kore` and `Puck` prebuilt voices) and saves 24 kHz mono `.flac` files using `soundfile` + `numpy`. Includes a sidebar **Convert WAVs to FLAC** optimizer for legacy `.wav` caches.
- **Background Pre-Generation & Rate-Limit Backoff:** Includes **Process +1 / +2 / +3 Pages** background worker buttons serialized with `API_CALL_LOCK` (`threading.Lock`) and automatic retry backoff for `429` / `RESOURCE_EXHAUSTED` responses.
- **Contextual Page Chat:** Ask follow-up questions about the currently open page; Gemini receives the page text and rendered image for grounded answers.

## Tech Stack

- **UI & Runtime:** Python 3.10+, Streamlit
- **AI & Audio:** `google-genai` (`gemini-3-pro-preview`, `gemini-2.5-flash-preview-tts`), `soundfile`, `numpy`
- **PDF & Imaging:** PyMuPDF (`pymupdf` / `fitz`), Pillow (`PIL`)
- **Configuration:** `python-dotenv`

## Repository Layout

```text
gemini_tutor/
├── .env.example        # Environment variable template
├── .gitignore          # Excludes secrets, logs, PDFs, and generated caches
├── README.md           # Project documentation
├── readme.html         # Interactive Tailwind + Chart.js architecture overview
├── app.py              # Streamlit application, ProjectManager, and Gemini workers
└── requirements.txt    # Python dependencies
```

## Setup & Usage

1. **Create a virtual environment and install dependencies:**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate   # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Get a Gemini API key:**

   Create an API key in [Google AI Studio](https://aistudio.google.com/) with access to `gemini-3-pro-preview` and `gemini-2.5-flash-preview-tts`.

3. **Configure environment variables:**

   ```bash
   cp .env.example .env
   ```

   Edit `.env` and set your key:

   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

4. **Run the Streamlit app:**

   ```bash
   python -m streamlit run app.py
   ```

   Open `http://localhost:8501` in your browser, upload a PDF from **New Project**, and click **Generate Podcast for this Page** or queue upcoming pages in the background.

## Troubleshooting

- **`400` / invalid model or API errors:** Confirm your API key has access to `gemini-3-pro-preview` and `gemini-2.5-flash-preview-tts`, and upgrade `google-genai`:

  ```bash
  pip install -U google-genai
  ```

- **`429 RESOURCE_EXHAUSTED` quota limits:** `call_with_retry` automatically retries up to 5 times using the server-suggested delay or exponential backoff, and logs progress to `app_debug.log`.
- **Generation latency:** High-thinking reasoning (`thinking_level="high"`) trades speed for deeper explanation of diagrams and math.

## Security & Local Data Notes

- `.env`, `service_account.json` (and similar credential files), `app_debug.log`, and `book_projects/` (uploaded PDFs and generated `.flac` / PNG / script caches) are excluded from Git via `.gitignore`. Never commit API keys, credentials, or copyrighted PDFs.
