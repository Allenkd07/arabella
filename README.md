# Arabella — real-time multilingual speech to text

**Arabella** stands for **A**SR **R**outing, **A**ssembly, **B**enchmarking, **E**valuation, **L**anguage **L**abelling & **A**nalysis. It transcribes what you say **live, as you speak**, in your language or a mix of languages, saves each transcript, and gives you a searchable history you can edit, play back and delete.

It is also a **free, open tool for teams building Indian voice apps: run several speech-to-text engines on your own recordings and see which one works best, and why each one fails** ([details](#compare-speech-to-text-engines-on-your-own-audio)).

- **Live demo:** *link added after deployment* (Render free tier: the first request after idle can take ~30 s)
- **Stack:** FastAPI · PostgreSQL · SQLAlchemy 2 + Alembic · React 19 + Vite + TypeScript · Gemini Live API (`gemini-3.5-transcribe-live`) · Docker · Render

---

## Contents

1. [Compare speech-to-text engines on your own audio](#compare-speech-to-text-engines-on-your-own-audio)
2. [Use it in a Pipecat voice agent](#use-it-in-a-pipecat-voice-agent)
3. [Features](#features)
4. [How it works](#how-it-works)
5. [Tech stack](#tech-stack)
6. [Project structure](#project-structure)
7. [Getting started](#getting-started)
8. [Configuration](#configuration)
9. [API reference](#api-reference)
10. [Data model](#data-model)
11. [Privacy, security and abuse protection](#privacy-security-and-abuse-protection)
12. [Testing](#testing)
13. [Deployment](#deployment)
14. [Design decisions](#design-decisions)
15. [Known limitations](#known-limitations)
16. [License](#license)

---

## Compare speech-to-text engines on your own audio

Public benchmarks for Indian languages test clean, single-language speech, and you can't run them on your own recordings. Arabella's evaluation harness answers the question a team actually has: **on *our* audio, which engine should we use, and what goes wrong?**

1. **Bring your audio:** a folder of recordings plus their correct transcripts (`transcripts.csv`, or a `.txt` next to each recording).
2. **Run each engine on it:** Gemini Live, Sarvam (REST) and Whisper (runs locally, free). Transcripts are cached, so each clip is paid for once.
3. **Score them side by side:** word and character error rate per language, speed, wait after speech and ₹ per minute, plus a **breakdown of every error**.
4. **Know how sure you can be:** each score comes with its likely range, and the recommendation says which engine to use, or that you don't have enough clips to tell.

```bash
cd backend
python -m evaluation import ~/calls --data ~/calls-eval --lang hi-en     # your recordings + transcripts
STT_PROVIDER=whisper python -m evaluation run --data ~/calls-eval --fast  # repeat with gemini, sarvam
python -m evaluation score --data ~/calls-eval --breakdown
```

**Fair to code-mixed speech.** "कल meeting है" and "kal meeting hai" are the same sentence. Errors that are only a different script or number format are counted separately, not mixed up with words the engine actually got wrong.

**Why each error happened.** Every word error goes into one bucket: *number* format, *script* (same word, other script, matched by sound so your own vocabulary needs no word list), *spelling* (vowel-length or nasal spelling variants such as करुंगी / करूंगी or കുറേ / കുറെ), *spacing*, *other script* (a script the reference never uses, usually a wrong language guess) or *wrong* (a different, missing or extra word). Wrong words are split into English and Indian-language words.

### Example: 20 clips of Hindi, Malayalam, English and Hindi-English

Short read-aloud clips; word error rate (lower is better).

| language | Gemini Live | Sarvam saaras:v4 | Whisper large-v3 | Whisper large-v3-turbo | turbo, told the language |
|---|---|---|---|---|---|
| English | 0.0% | 6.7% → **2.2%** after clean-up | 2.2% | 2.2% | 2.2% |
| Hindi | 4.8% | 4.8% | 16.7% | 47.6% | 28.6% |
| Hindi-English | 41.4% → **0.0%** after clean-up | 36.2% → **1.7%** after clean-up | 29.3% | 69.0% | 69.0% |
| Malayalam | 7.7% | 15.4% | 115.4% | 111.5% | 361.5% |
| **overall** | 16.4% → **1.2%** after clean-up | 17.5% → **3.5%** after clean-up | 32.2% | 52.6% | 86.0% |
| **processing** | not measured yet | 6 s per audio min (cloud) | 174 s per audio min (Apple M-series CPU, int8) | 122 s per audio min | similar |
| **₹ per minute** | see Google's pricing | 0.49 (pay as you go, excl. GST) | 0 (local) | 0 (local) | 0 (local) |

What the breakdown showed:
- **Gemini made no real recognition errors.** All 28 of its errors were format: 23 *script* (Hindi-English written all in Devanagari or all in Latin letters), 3 *number* (`5:00 p.m.` vs `5 pm`), 2 *spacing* in Malayalam. Arabella's deterministic clean-up (`TRANSCRIPT_SCRIPT=mixed`, `TRANSCRIPT_NUMBERS=normalized`) removes all but the Malayalam spacing, so the error rate drops from 16.4% to 1.2% with no extra model calls.
- **Sarvam is close behind Gemini, faster and priced per minute.** After clean-up only 2 of its 30 errors were real: `headphones` → `headphone`, and `so` written as `सो`, which clean-up can't safely convert because `सो` is also Hindi for "sleep". The rest were format: Hindi-English written all in Devanagari (`ऑर्डर कैंसिल`), times spelled out (`seven thirty`), and 4 Malayalam *spacing* errors where it joined words by sandhi (`കുട എടുക്കാൻ` → `കുടയെടുക്കാൻ`), which are valid spellings but still count towards the error rate. The whole 20-clip run cost ₹0.75.
- **Whisper turbo heard Malayalam but wrote it in the wrong alphabet.** All 29 of its Malayalam errors were *other script*: Cyrillic (`ഞാൻ നാളെ` → `нян нали`) and Tamil, because it guessed the wrong language. Telling it the language made it worse: forced to write Malayalam, turbo produced invented Chinese characters. Almost half its Hindi errors (9 of 20) were Urdu script, which the language hint fixes (47.6% → 28.6%).
- **The full large-v3 model is far better than turbo on Hindi and Hindi-English** (overall 32.2% vs 52.6%; 70% → 30% of English words in Hindi-English wrong; it no longer translated a clip into English), at about 1.4× turbo's processing time. Turbo garbled English words inside Hindi ("at 5 pm" → `अट फाइफ पे म`).
- **Neither Whisper model wrote Malayalam script.** On every clip where large-v3 *correctly detected* Malayalam it wrote the words in Gurmukhi (Punjabi's alphabet: `ഞാൻ നാളെ ഓഫീസിൽ` → `ਨਾਲ ਓਫੇਸਿਲ`); this was with int8 on CPU and may differ at higher precision. With the language forced it did the same, and on one clip ran for over a minute without finishing (Arabella refuses to cache a transcript that never finished).

The routing lesson: hints and engines must be chosen per language. Give Whisper the hint for Hindi, don't send Malayalam to Whisper at all, prefer large-v3 over turbo where speed allows, and keep a code-mix-capable engine (Gemini or Sarvam, with clean-up) for Hindi-English. These clips are short and clean, so they barely separate Gemini from Sarvam; the public sets below are harder. Full command reference: [Evaluation harness](#evaluation-harness).

### Example: public recordings of unscripted and code-mixed speech

Two public datasets, imported with `import`. Their references follow their own conventions, not Arabella's, so compare engines with each other rather than reading the numbers as absolute quality.

**[IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices)** (AI4Bharat, CC BY 4.0): 15 Hindi and 15 Malayalam clips of unscripted speech from different districts, 4.3 minutes, with their verbatim transcripts as `alternatives` (scored word by word: each stretch against whichever of the two transcripts is closer).

| | Gemini Live | Sarvam saaras:v4 | Whisper large-v3 |
|---|---|---|---|
| Hindi WER | 24.5% | **20.6%** | 37.5% (1 clip hung) |
| Malayalam WER | 35.3% | **26.7%** | 115.4% |
| **overall WER** | 29.2% | **23.3%** | 74.2% |
| words really wrong (Hindi / Malayalam) | 15.3% / 29.3% | **11.4% / 24.3%** | 22.6% / 269 of 285 errors in the wrong script |
| processing per audio min | 33 s | 4 s | 172 s |
| cost of the run | quota | ₹2.09 | 0 |

- **Sarvam made the fewest errors and was the fastest, but 30 clips are too few to be sure it beats Gemini** (it led in 98.9% of resamples, just under the 99% needed): its likely range is 15–34% against Gemini's 20–40%. Both are clearly better than Whisper large-v3. Gemini also left 3 of 30 clips with text it never finalized.
- **The references' conventions matter.** IndicVoices writes numbers as words (`तीन हजार चार सौ बारह`) where engines write digits, and English words in Devanagari. The breakdown counts the first as *number* errors (25 of Gemini's 79 Hindi edits), and `TRANSCRIPT_SCRIPT=mixed` makes Hindi WER *worse* here (Sarvam 20.6% → 22.8%), because it writes English words in Latin letters. Write your own references in the convention your app outputs.

**[MUCS 2021 Hindi-English](https://www.openslr.org/104/)** (OpenSLR 104, CC BY-SA 4.0): 11 code-mixed clips of 15–25 s from software tutorials, 3.3 minutes.

| | Gemini Live | Sarvam saaras:v4 | Whisper large-v3 |
|---|---|---|---|
| WER, engine's text | 41.5% | 43.3% | 37.9% (10 clips) |
| WER after `mixed,numbers` | 32.1% | **30.1%** | 36.2% |
| *script* errors left after clean-up | 39 | 46 | 28 |
| words really wrong | 72 of 402 (18%) | 69 of 402 (17%) | 53 of 367 (14%), plus 43 in Urdu script |

- **The three engines make about as many real errors on code-mixed tutorials; clean-up decides the ranking.** Whisper writes English words in Latin letters like the references, so it leads on the raw text. Gemini and Sarvam often write them in Devanagari (`text editor` → `टेक्स्ट एडिटर`), which the breakdown recognises by sound as *script* errors, but clean-up only converts words in its word list. Adding the 60 everyday words found this way (`button`, `click`, `page`, `to`, …) roughly halved the script errors left after clean-up and put Sarvam slightly ahead (too close to call on so few clips); the rest are mostly names and jargon from these tutorials (`benzene`, `Thunderbird`). The list was grown from these clips, so their clean-up numbers flatter it; the other sets barely change. **On 18 held-out clips** (5 minutes from the 6 MUCS speakers no other set uses), the 60 words still cut Sarvam's script errors after clean-up from 145 to 114 and WER from 36.9% to 32.1% (39.3% raw): they generalize, at about 40% of the gain they show on the clips they came from. Of the 114 left, 96 are a long tail of everyday words the list lacks (`open`, `color`, `program`, `default`, `type`, mostly once or twice each) and 18 are the references writing English in Devanagari (`क्लिक`) where clean-up writes `click`. A word list keeps chasing that tail; an engine that writes English in Latin letters itself (Sarvam `codemix`, below) avoids it.
- **Sarvam's `codemix` mode beats any clean-up here.** It writes English words in Latin letters itself ("मैं text editor से … copy करूंगी"): 27.4% WER with no clean-up, against 30.1% for `transcribe` with clean-up, and fewer words really wrong (65 against 69), at the same price and speed. On the 18 held-out clips the gap is far wider: 17.2% against 32.1%, with 65 words really wrong against 89 (English words wrong 8.6% against 15.7%). On the 20 clips above it scored 0.0% on Hindi-English, but in Malayalam it writes English loanwords and even place names in Latin letters (`ഈ bus Ernakulam-ലേക്ക് പോകുമോ`), so the default `SARVAM_MODE=auto` picks the mode per language.
- **MUCS references are noisy**: segment timings are sometimes off, and some references miss a sentence the speaker said. Good enough to compare engines, not for absolute numbers.

---

## Use it in a Pipecat voice agent

`backend/pipecat_arabella/` wraps Arabella's speech-to-text step (the engine or router from `STT_PROVIDER` / `STT_ROUTES`, plus the `TRANSCRIPT_*` clean-up) as a [Pipecat](https://github.com/pipecat-ai/pipecat) `STTService`, so a voice agent gets per-language routing, fallback and one output format by swapping one service.

```python
from pipecat_arabella.service import ArabellaSTTService

stt = ArabellaSTTService()  # put it after voice activity detection (VADProcessor or the transport's vad_analyzer)
```

- **One session per user turn:** it opens when voice activity detection hears speech (the 0.5 s before is sent too, so the first word is not cut) and ends when the user stops; silence between turns never reaches a paid engine.
- **Each turn starts from the language heard last**, as a soft hint: the engine still detects the language, but Sarvam's `auto` mode sends the turn in that language's mode, so a Malayalam speaker's English loanwords stay in Malayalam script after their first turn (`office-ൽ` → `ഓഫീസിൽ`) instead of each short turn being treated as the start of a new conversation.
- **Every transcript names its engine** in `frame.result` (`{"engine": "sarvam", "language": "hi-IN"}`), and the `on_turn_transcribed` event gives each turn's text, engine and how long after the end of speech its text arrived.
- **Demo:** `pip install -r requirements-pipecat.txt`, then `python -m pipecat_arabella.demo evaluation/data/clips/ml-02.wav evaluation/data/clips/ml-01.wav evaluation/data/clips/hi-en-01.wav` plays recordings as one speaker taking turns (or `--mic`, after `brew install portaudio && pip install "pipecat-ai[local]"`):

  ```
  Speech-to-text: STT_PROVIDER=router, STT_ROUTES=*=sarvam>gemini
  turn 1  engine sarvam   language ml-IN  text  1.0 s after speech  (4.0 s audio)
    ഇന്ന് നല്ല മഴയുണ്ട്. കുടയെടുക്കാൻ മറക്കരുത്.
  turn 2  engine sarvam   language ml-IN  text  0.9 s after speech  (3.4 s audio)
    ഞാൻ നാളെ ഓഫീസിൽ വരില്ല.
  turn 3  engine sarvam   language hi-IN  text  0.9 s after speech  (4.4 s audio)
    कल meeting है at 5 pm, please सब लोग time पे आना।
  ```
  With Gemini given a bad key and routed first (`*=gemini>sarvam`), Gemini fails to connect and Sarvam takes the turn without losing any audio.

---

## Features

**Live transcription**
- Words appear while you speak. Partial text is shown in a lighter shade and settles into final text at the end of each spoken segment.
- **Start talking immediately:** the mic starts the moment you tap it, while the connection is set up in parallel; audio from those first moments is queued and sent as soon as the session is ready.
- **Multilingual and code-switching:** Gemini auto-detects the spoken language, so you can switch mid-sentence (e.g. Hindi ↔ English, Malayalam ↔ English). Detected languages appear live above the transcript ("Hindi, English") within the first second of speech.
- A ribbon across the page that moves with your voice, plus a timer and clear status ("Listening…", "Finishing up…", "Couldn't start").

**Saving and history**
- **Auto-save:** a transcript is saved as soon as you stop, so nothing is lost if you navigate away. The recording session also keeps running if you switch pages mid-recording.
- **History** with full CRUD: entries grouped by date (Today, Yesterday, This week, by month), relative times, search with highlighted matches, inline expand, edit dialog, delete confirmation and pagination.
- **Listen:** text-to-speech playback with a voice chosen for the detected language, plus copy to clipboard.

**Experience**
- Light and dark themes (follows the system, with a manual switch; no flash on load).
- Responsive down to phone widths, keyboard accessible, and respects reduced-motion settings.

---

## How it works

```mermaid
flowchart TB
    subgraph Browser
        Mic["Microphone"] --> Worklet["AudioWorklet<br/>16 kHz PCM16, 100 ms chunks"]
        UI["React UI<br/>live transcript, history"]
    end

    subgraph Server["FastAPI container"]
        WS["/ws/transcribe<br/>WebSocket proxy + rate limiter"] --> Adapter["SpeechToTextProvider<br/>Gemini Live, Sarvam or Whisper, or a router"]
        REST["/api/transcriptions<br/>router → service → repository"]
    end

    Gemini["Gemini Live API"]
    DB[("PostgreSQL")]

    Worklet -- "audio over WSS" --> WS
    WS -. "interim / final + language" .-> UI
    UI -- "auto-save, CRUD over HTTPS" --> REST
    Adapter <-- "audio ⇄ text" --> Gemini
    REST --> DB
```

The same container also serves the built React app (gzip, long-lived cache for hashed assets), so the whole product is one deployable unit behind one URL.

1. **Capture.** The browser records the mic with echo cancellation, noise suppression and auto gain. An `AudioWorklet` running on the audio thread resamples it from the device rate (usually 48 kHz) to **16 kHz mono 16-bit PCM**, which is what the model expects, and sends a chunk every **100 ms**. Resampling in the worklet (rather than creating a 16 kHz `AudioContext`) works in every browser, including Firefox.
2. **Proxy.** Audio streams over a WebSocket to FastAPI, which forwards it to Gemini Live. The mic starts as soon as you tap it, and audio captured while the connection opens is queued, so nothing is lost. **The API key never reaches the browser.** The proxy runs two tasks concurrently (client → Gemini audio, Gemini → client text) and reacts to whichever finishes first. A provider failure is reported immediately instead of after the user presses stop.
3. **Transcribe.** Gemini returns a growing partial (`interim`) text and a finished (`final`) segment. The protocol carries a BCP-47 `language` field for providers that report one; the current model leaves it empty, so the browser identifies languages from the script of the text as it arrives (Devanagari → Hindi, Malayalam script → Malayalam, Latin → English, and 15 more).
4. **Save.** When the session ends, the frontend saves the transcript, its detected languages and its duration through the REST API.

### A live session, end to end

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant B as Browser
    participant S as FastAPI
    participant G as Gemini Live
    participant DB as PostgreSQL

    User->>B: Tap the mic
    par Start immediately
        B->>B: Start mic and AudioWorklet, queue audio
    and Connect
        B->>S: Open WebSocket /ws/transcribe (owner cookie)
    end
    alt Over a rate limit
        S-->>B: error, close 1008
        Note over B: Shows "Couldn't start"
    else Allowed
        S->>G: Open Live session (API key stays on the server)
        S-->>B: ready
        B->>S: Queued audio
        loop Every 100 ms while speaking
            B->>S: PCM16 audio chunk
            S->>G: Audio
            G-->>S: interim / final text + language
            S-->>B: interim / final
        end
        User->>B: Tap stop
        B->>S: stop
        S->>G: End of audio
        G-->>S: Last final segments
        S-->>B: Remaining text, then done once Gemini goes quiet
        B->>S: POST /api/transcriptions (auto-save)
        S->>DB: INSERT owner_id, text, languages, duration
        S-->>B: 201 Created
    end
```

The diagrams show Gemini, the engine the live app tries first. It runs `STT_PROVIDER=router` with `STT_ROUTES=*=gemini>sarvam`: if Gemini fails before sending any text (quota, outage), Sarvam takes over and gets the audio so far. Sarvam scores better on unscripted speech, but it sends text only in finished parts of up to 25 s, so Gemini goes first where someone is watching the words appear.

If an engine fails after text has been sent, or every engine in the route fails, the server sends a user-safe `error` and closes with 1011. Text received before the failure is kept and saved.

### WebSocket protocol — `/ws/transcribe`

| Direction | Message | Meaning |
|---|---|---|
| server → client | `{"type":"ready"}` | The engine session is open; the client sends its queued audio, then streams live |
| client → server | *binary frame* | ~100 ms of PCM16 audio, 16 kHz mono |
| server → client | `{"type":"interim","text":"…","language":"hi-IN"}` | Partial text that may still change |
| server → client | `{"type":"final","text":"…","language":"hi-IN"}` | A finished speech segment |
| | `"engine":"sarvam"` on both | With `STT_PROVIDER=router`, the engine that produced the text; `null` otherwise |
| client → server | `{"type":"stop"}` | No more audio. The server forwards the remaining text and ends once the engine goes quiet: 1.5 s after the last final segment, 3 s if a segment is still open, 10 s at most |
| server → client | `{"type":"done"}` | Session finished; socket closes normally |
| server → client | `{"type":"error","message":"…"}` | Always a user-safe message. Closes with **1008** if a rate limit rejected the session, **1011** otherwise |

---

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| Backend | **Python 3.13, FastAPI, uvicorn** | Native async WebSockets for the audio proxy, Pydantic validation, and auto-generated OpenAPI docs at `/docs` |
| Database | **PostgreSQL 17, SQLAlchemy 2, Alembic, psycopg 3** | Relational storage with versioned migrations |
| Speech-to-text | **Gemini Live API**, `gemini-3.5-transcribe-live`, via `google-genai` | A transcription-only live model: streaming partial and final text, per-segment language detection and code-switching |
| Frontend | **React 19, Vite, TypeScript, React Router** | Builds to static files that FastAPI serves, so the whole app is one deployable unit |
| Text-to-speech | **Browser `speechSynthesis`** | Free, works offline, and uses whatever voices the device has installed |
| Packaging | **Docker** (multi-stage), **Docker Compose** for local Postgres | Reproducible builds; same image locally and in production |
| Hosting | **Render** (Blueprint: web service) + **Neon** (Postgres) | Free tiers; Render supports WebSockets, HTTPS and custom domains and deploys from GitHub; Neon's free Postgres does not expire, unlike Render's |

The frontend has **no runtime dependencies beyond React and React Router**. Mic capture, resampling, WebSockets, speech synthesis, dialogs (`<dialog>`), date formatting (`Intl`) and language names (`Intl.DisplayNames`) all use built-in browser APIs. Styling is plain CSS with design tokens.

---

## Project structure

```
.
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   ├── deps.py              # dependency wiring: owner id, services, STT provider, rate limiter
│   │   │   └── routes/
│   │   │       ├── transcriptions.py  # REST CRUD
│   │   │       └── live.py            # WebSocket audio proxy
│   │   ├── core/
│   │   │   ├── config.py            # settings from env / backend/.env (required values fail fast)
│   │   │   ├── owner.py             # anonymous owner cookie middleware
│   │   │   ├── rate_limit.py        # live-session limiter
│   │   │   └── exceptions.py        # domain errors → 404 / 422
│   │   ├── db/session.py            # engine, session, get_db
│   │   ├── models/                  # SQLAlchemy models
│   │   ├── schemas/                 # Pydantic request/response models
│   │   ├── repositories/            # all SQL: owner-scoped transcriptions, daily usage counter
│   │   ├── services/                # business rules, daily session quota
│   │   ├── postprocess/             # deterministic clean-up steps: mixed script (hinglish.tsv), number format
│   │   ├── stt/
│   │   │   ├── base.py              # provider interface (Strategy), TranscriptEvent, SpeechToTextError
│   │   │   ├── factory.py           # picks the provider from STT_PROVIDER, adds TRANSCRIPT_SCRIPT clean-up
│   │   │   ├── postprocessed.py     # decorator applying the clean-up to every event
│   │   │   ├── router.py            # STT_ROUTES: engine per language, fallback to the next engine on failure
│   │   │   ├── settle.py            # waiting for an engine's last text after the audio ends (live route, Pipecat)
│   │   │   ├── gemini_live.py       # Gemini Live adapter (streaming) + error mapping
│   │   │   ├── buffered.py          # base for whole-recording engines: buffers audio, cuts parts at quiet moments
│   │   │   ├── sarvam.py            # Sarvam REST adapter, one request per part of ≤25 s
│   │   │   └── whisper.py           # local faster-whisper adapter (optional, requirements-whisper.txt)
│   │   └── main.py                  # app setup, middleware, static frontend
│   ├── pipecat_arabella/            # Pipecat speech-to-text service and demo (optional, requirements-pipecat.txt)
│   ├── alembic/versions/            # 0001 transcriptions, 0002 owner_id, 0003 daily usage
│   ├── tests/                       # pytest suite
│   ├── requirements.txt             # pinned runtime dependencies
│   ├── requirements-dev.txt         # + pytest, httpx
│   └── .env.example
├── frontend/
│   ├── public/
│   │   ├── pcm-recorder.worklet.js  # audio-thread resampler
│   │   └── favicon.svg
│   └── src/
│       ├── api/                     # typed HTTP client
│       ├── audio/micCapture.ts      # mic + AudioContext + worklet lifecycle
│       ├── hooks/                   # all stateful logic (live session, history, speech, theme, toasts)
│       ├── components/              # Layout, Logo, Icon, dialogs, Highlight, session provider
│       ├── pages/                   # RecordPage, DashboardPage (render only)
│       ├── lib/                     # language and time helpers
│       └── styles.css               # design tokens, light + dark themes
├── Dockerfile                       # builds the frontend, then serves it from the Python image
├── docker-compose.yml               # local Postgres (and optionally the app)
└── render.yaml                      # Render Blueprint
```

---

## Getting started

### Prerequisites

- **Python 3.13**, **Node 22**, **Docker** (for PostgreSQL)
- A **Gemini API key**, free from [Google AI Studio](https://aistudio.google.com/apikey)

### 1. Database

```bash
cp .env.example .env                # set POSTGRES_PASSWORD to any local password
docker compose up -d db
```

Database credentials are read from the git-ignored root `.env`, so none are committed. Postgres 17 is exposed on host port **5433**, so it doesn't clash with a locally installed Postgres on 5432.

### 2. Backend

```bash
cd backend
cp .env.example .env                # set GEMINI_API_KEY, and the password in DATABASE_URL to match the root .env
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
alembic upgrade head
uvicorn app.main:app --reload       # http://localhost:8000, API docs at /docs
```

### 3. Frontend

```bash
cd frontend
npm install
npm run dev                         # http://localhost:5173
```

Vite proxies `/api` and `/ws` to `localhost:8000`, so the app uses the same relative URLs in development and production, and no CORS setup is needed. The microphone works on `localhost` without HTTPS.

### Everything in containers

```bash
docker compose up --build           # http://localhost:8000
```

The app container builds the frontend, runs migrations on start and serves everything on one port. It reads `backend/.env` for the Gemini key and builds its `DATABASE_URL` from the root `.env`.

---

## Configuration

All environment-specific settings come from environment variables, or from `backend/.env` locally. **There are no hardcoded fallbacks:** if a required variable is missing, the app refuses to start and names it.

| Variable | Required | Example | Description |
|---|---|---|---|
| `DATABASE_URL` | yes | `postgresql+psycopg://postgres:<password>@localhost:5433/speech_to_text` | `postgres://` and `postgresql://` URLs (Render, Neon) are converted automatically |
| `STT_PROVIDER` | yes | `gemini` | Speech-to-text engine (Strategy): `gemini` (Gemini Live, streaming), `sarvam` (Sarvam REST API), `whisper` (local, free; `pip install -r requirements-whisper.txt`) or `router` (see `STT_ROUTES`). Sarvam and Whisper send text in parts of up to 25/30 s, with no interim text |
| `STT_ROUTES` | for `router` | `*=sarvam>gemini` | Engine per language, in order of preference: `hi=sarvam>gemini,ml=sarvam,*=sarvam>gemini`. A single `STT_LANGUAGES` hint picks its route; otherwise `*`. If an engine fails before sending any text, the next one takes over and gets the audio so far (up to 60 s); once text has been sent, a failure ends the session. Each message names the engine that produced it |
| `GEMINI_API_KEY` | for `gemini` | — | Server-side only; never sent to the browser |
| `GEMINI_MODEL` | no | `gemini-3.5-transcribe-live` | Live transcription model |
| `STT_MODE` | no | `VERBATIM` | `VERBATIM` keeps every word; `SMART` removes fillers and formats |
| `SARVAM_API_KEY` | for `sarvam` | — | From [dashboard.sarvam.ai](https://dashboard.sarvam.ai); server-side only. Billed per second of audio sent |
| `SARVAM_MODEL` | no | `saaras:v4` | Sarvam speech-to-text model |
| `SARVAM_MODE` | no | `auto` | `auto` picks per language: `codemix` for Hindi and English (writes "कल meeting है" by itself; scored best in the evaluation) and `transcribe` for other languages, because in Malayalam `codemix` also writes English words and place names in Latin letters (`bus Ernakulam-ലേക്ക്`). With one language in `STT_LANGUAGES` the mode follows it; with automatic detection the first part (up to 25 s) is sent as `codemix` and later parts follow the detected language, so a short Malayalam session may keep English words in Latin letters. Fixed modes: `transcribe`, `verbatim`, `codemix`, `translit`, `translate` |
| `WHISPER_MODEL` | no | `large-v3-turbo` | faster-whisper model name or local folder; downloads on first use (large-v3-turbo ≈ 1.6 GB) |
| `WHISPER_DEVICE` / `WHISPER_COMPUTE_TYPE` | no | `auto` / `int8` | `int8` is fastest on CPU; use `cuda` / `float16` on an NVIDIA GPU |
| `STT_LANGUAGES` | no | *(empty)* | Comma-separated BCP-47 hints, e.g. `hi-IN,en-IN`. **Empty = automatic detection** (recommended; it handles code-switching). Sarvam and Whisper use a single code such as `ml-IN`; several codes mean automatic detection |
| `TRANSCRIPT_SCRIPT` | no | `as_is` | `mixed` writes Hindi words in Devanagari and English words in Latin letters ("कल meeting है"), whichever script the engine chose; words not in `app/postprocess/hinglish.tsv` are left as they are. `as_is` keeps the engine's text |
| `TRANSCRIPT_NUMBERS` | no | `as_is` | `normalized` gives numbers one format: `5:00 p.m.` / `5 पी एम` → `5 pm`, `7:30 A.M.` → `7:30 am`, `5:00 बजे` → `5 बजे`, `2,50,000` → `250000`, and English and Hindi number words become digits (`seven thirty` → `7:30`, `two thousand five hundred` → `2500`, `तीन हजार चार सौ बारह` → `3412`, `साढ़े तीन बजे` → `3:30 बजे`; a lone `one`…`nine` or `एक`…`नौ` only before a unit such as `pm`, `rupees` or `बजे`, so `एक लड़का` and `पानी दो` stay words) |
| `STT_DAILY_SESSION_LIMIT` | no | *(empty)* | App-wide live sessions per day, reset at midnight Pacific like the Gemini quota. Set to ~80% of the model's requests-per-day limit ([AI Studio rate limits](https://aistudio.google.com/rate-limit)). Empty = no app-level cap |
| `CORS_ORIGINS` | no | *(empty)* | Only needed if a different origin calls the API. Empty = same origin only |

`backend/.env` is git-ignored; `backend/.env.example` documents every variable. The local Postgres container's own credentials (`POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`) live in the git-ignored root `.env` (template: `.env.example`).

---

## API reference

Interactive OpenAPI docs: **`/docs`**. All `/api/transcriptions` endpoints are **scoped to the caller's anonymous owner cookie** (see [Privacy](#privacy-security-and-abuse-protection)).

| Method | Path | Description | Responses |
|---|---|---|---|
| `GET` | `/api/health` | Liveness check (used by Render) | `200 {"status":"ok"}` |
| `GET` | `/api/transcriptions?search=&page=&size=` | Your transcriptions, newest first. Case-insensitive search over title and text. `page` ≥ 1, `size` 1–100 (default 20) | `200` page object |
| `POST` | `/api/transcriptions` | Create. `title` is generated from the first 8 words if omitted | `201`, `422` blank text or bad input |
| `GET` | `/api/transcriptions/{id}` | Read one | `200`, `404` |
| `PUT` | `/api/transcriptions/{id}` | Partial update; only fields sent are changed | `200`, `404`, `422` |
| `DELETE` | `/api/transcriptions/{id}` | Delete | `204`, `404` |
| `WS` | `/ws/transcribe` | Live transcription | See [protocol](#websocket-protocol--wstranscribe) |

**Create / update body**

```json
{
  "title": "Standup notes",
  "text": "Aaj ka standup 10 baje hai",
  "languages": "hi,en",
  "duration_sec": 42
}
```

`languages` is a comma-separated list of ISO 639 primary language codes (`^[a-z]{2,3}(,[a-z]{2,3})*$`, up to 50 characters); malformed values return `422`.

**List response**

```json
{
  "items": [
    {
      "id": 7,
      "title": "Standup notes",
      "text": "Aaj ka standup 10 baje hai",
      "languages": "hi,en",
      "duration_sec": 42,
      "created_at": "2026-10-23T09:41:00Z",
      "updated_at": "2026-10-23T09:41:00Z"
    }
  ],
  "total": 1,
  "page": 1,
  "size": 20
}
```

---

## Data model

```sql
CREATE TABLE transcriptions (
  id            SERIAL PRIMARY KEY,
  owner_id      VARCHAR(64)  NOT NULL,          -- SHA-256 of the browser's owner cookie
  title         VARCHAR(200) NOT NULL,          -- generated from the text if not given
  text          TEXT         NOT NULL,
  languages     VARCHAR(50),                    -- e.g. "hi,en,ml"
  duration_sec  INTEGER,
  created_at    TIMESTAMPTZ  NOT NULL DEFAULT now(),
  updated_at    TIMESTAMPTZ  NOT NULL DEFAULT now()
);
CREATE INDEX ix_transcriptions_owner_created ON transcriptions (owner_id, created_at);

-- One row per quota day (Pacific time): live sessions started, for the daily cap
CREATE TABLE stt_daily_usage (
  day       DATE    PRIMARY KEY,
  sessions  INTEGER NOT NULL
);
```

Every query filters by `owner_id` and sorts by `created_at`, which is what the composite index serves. Schema changes are versioned with Alembic (`backend/alembic/versions`) and applied automatically when the container starts.

---

## Privacy, security and abuse protection

**Private history without accounts.**
- On the first visit, the server issues a random 256-bit token in a `arabella_owner` cookie: `HttpOnly` (not readable by scripts), `SameSite=Lax`, `Secure` over HTTPS, valid for one year.
- Records store only the token's **SHA-256 hash**, so a database leak doesn't expose usable cookies.
- Every repository query is filtered by owner. Another owner's record ID returns **404, not 403**, so IDs reveal nothing.

**API key protection.** The Gemini and Sarvam keys live only on the server. All audio is proxied, and the browser never talks to either provider directly.

**Rate limiting.** Live sessions use the speech-to-text quota, so they are limited:

| Scope | Concurrent sessions | Sessions per hour |
|---|---|---|
| Per browser (owner cookie) | 1 | 20 |
| Per IP (offices and NAT share an IP) | 3 | 60 |
| Whole app | 10 | — |

A rejected session gets a clear message ("A recording is already running in another tab…", "You've reached 20 recordings this hour…", "Arabella has reached today's transcription limit. It resets in about 5 hours.") and the UI shows **"Couldn't start"**. The global caps are the hard bound; per-client keys are best effort.

The **daily cap** keeps the app below the Gemini API's requests-per-day quota, so visitors get a clear message (with the time until reset) instead of provider errors, and some quota is left for the owner. The count lives in PostgreSQL, so it survives restarts and the free tier's sleep cycles. Each session is counted with a single atomic upsert (`INSERT … ON CONFLICT DO UPDATE … WHERE sessions < limit`), so concurrent sessions can't overshoot it. It is counted only after the per-browser checks pass, so rejected attempts don't use up the day.

**Safe error messages.** Provider failures are mapped to plain messages: quota or exhausted credits → "Arabella has reached its transcription limit for now…"; anything else → "Transcription is unavailable right now…". Raw exception text is never sent to the client; details go to the server log only.

**Other hardening**
- Pydantic validation on all inputs, including length limits and the language-code format.
- A path-traversal guard on static file serving.
- Required configuration is validated at startup.
- Direct Python dependencies are pinned; the frontend is locked by `package-lock.json`.

---

## Testing

```bash
cd backend
pytest
```

**40 tests** cover:

- **CRUD:** create, generated titles, blank-text rejection, read and 404, search (including Devanagari) and pagination, partial update, delete.
- **Privacy:** cookie issued once with `HttpOnly` and `SameSite`, invalid cookies replaced, another browser gets 404 on read, update and delete and sees an empty list.
- **Live WebSocket:** full `ready → interim/final → done` flow with a fake provider, and rejection after the hourly limit.
- **Rate limiter:** concurrent and hourly limits, window reset, shared IP, global cap, release on error (fake clock).
- **Daily quota:** counts up to the limit, resets at Pacific midnight, survives a new instance (restart), no cap when unset, WebSocket rejection over the limit.
- **Session timing:** fast finish when nothing is pending, waiting for an open segment's final, waking on a final that arrives during the wait, the hard timeout.
- **Error mapping:** Gemini quota, credit, auth and network errors → user-safe messages; internal details never reach the client.
- **Multilingual:** any valid language codes accepted, malformed ones rejected, `language` carried over the WebSocket.
- **Static serving:** hashed assets are cached immutably and gzipped; `index.html` and client routes are revalidated.

Tests use in-memory SQLite and a fake STT provider, injected through FastAPI dependency overrides, so they need **no database, network or API key**. Frontend type checking runs as part of `npm run build` (`tsc -b`).

### Evaluation harness

`backend/evaluation/` measures transcription accuracy on a reference set of your own recordings, as **word error rate (WER)** and **character error rate (CER)** per language tag. CER matters most for Indian scripts, where one wrong matra makes a whole word wrong.

```bash
cd backend && source .venv/bin/activate
python -m evaluation add ~/Desktop/clip.m4a --id hinglish-01 --lang hi-en --ref "kal meeting hai at 5 pm"
python -m evaluation run            # streams new clips to the configured provider; uses Gemini quota once per clip
python -m evaluation score          # WER/CER per language for every cached run; no quota
python -m evaluation score --clean mixed --clean mixed,numbers   # also score after clean-up steps; no quota
python -m evaluation score --breakdown                         # also show why words were counted wrong
python -m evaluation score --route 'hi=RUN_A>RUN_B,*=RUN_C'      # simulate the router from cached runs; no quota
python -m evaluation show hinglish-01 --clean mixed,numbers
```

- **Comparing engines:** set `STT_PROVIDER` (and its key) in `backend/.env`, then `run`; each engine's transcripts are cached under its own label (e.g. `sarvam-saaras-v4-transcribe`), and `score` puts every cached label side by side.
- **How sure, and the recommendation:** `score` resamples the clips 5,000 times and prints each run's likely range (the middle 95%). Runs are then compared on the clips they all have, overall and per language, separately for the engines' own text and for each `--clean`. It names a run only if that run has the lowest error rate in at least 99% of resamples against every other run; otherwise it says there aren't enough clips to be sure and lists the runs it can't separate. Why 99%: in a simulation with two equally good engines, a 95% rule still named a "winner" 12–18% of the time, 99% about 4–6%. Fewer than 10 clips give no range and no recommendation, and runs with under 80% of the clips are not compared. Clips count as independent, so use many speakers: many clips of one person make the result look surer than it is. The recommendation is about errors only; speed and price are in their own table.
- **Simulating the router:** `--route` builds a run from cached ones the way `STT_ROUTES` would: each clip takes the first run in its language's route that has a transcript of it (a run without one stands for an engine that failed on that clip, so the next takes over). Code-switched tags such as `hi-en` carry no single-language hint, so they take the `*` route, as in the live app. Each clip is priced by the run it came from. On the public clip sets no table beat Sarvam alone: sending Hindi or Malayalam to Gemini raised IndicVoices WER from 23.3% to 25.4% / 27.0%, so routing earns its keep as fallback (`*=sarvam>gemini`), not accuracy.
- **Your own audio:** `import` adds a folder of recordings to a separate workspace; pass the same `--data` to `run`, `score` and `show`. The folder holds either `transcripts.csv` / `transcripts.tsv` (header row: `file`, `reference`, optional `language` and `alternatives`; `transcript`/`text`, `audio`/`path` and `verbatim` also work) or a `.txt` transcript next to each recording (language from `--lang`). `alternatives` holds other correct transcripts separated by `|`, such as a verbatim transcript beside a normalized one. They are scored word by word: each transcript is aligned with the reference, and each stretch where they differ is scored against whichever version the engine's text is closer to, so an engine that follows the verbatim transcript in one sentence and the normalized one in the next is not penalized for either. A stretch where the word count differs (a split or joined word, an extra word, as in `കൊണ്ടുത്തരണം` / `കൊണ്ട് തരണം`) is kept whole, so halves of two versions never combine; `show` prints the mixed transcript a clip was scored against. On IndicVoices this lowered WER by 1–2 points (Sarvam Malayalam 28.7% → 26.7%). Clip ids come from file names. Problems are listed per file and the rest are imported; running the same import again skips clips already imported.

  ```bash
  python -m evaluation import ~/calls --data ~/calls-eval --lang hi-en
  python -m evaluation run --data ~/calls-eval
  python -m evaluation score --data ~/calls-eval --breakdown
  ```
- **Clips** are converted to 16 kHz mono PCM16 WAV (with `ffmpeg` if installed, otherwise macOS `afconvert`) and streamed in real-time 100 ms chunks, exactly like the browser.
- **Transcripts are cached** per run label (default `provider-model-mode`, or `--label`), clip and audio hash, so scoring and post-processing experiments cost no quota. `--force` re-runs. `run` always caches the engine's raw text; clean-up is applied at scoring time with `--clean`.
- **References** are written in the target convention: mixed script for Hindi (Hindi words in Devanagari, English words in Latin, e.g. "कल meeting है"), Malayalam script for Malayalam; numbers as digits (`5 pm`, `7:30`, `2500`). Text is compared after Unicode NFC, lowercasing, removing punctuation, and ignoring Devanagari nukta and chandrabindu (ज़्यादा = ज्यादा, माँ = मां).
- **Error breakdown** (`--breakdown`; `show` lists each error): every word edit is put in one bucket: *number* (another number format), *script* (the same word in the other script, per the clean-up word list `hinglish.tsv`, or an unlisted English word whose Devanagari spelling has the same consonant sounds: `click` / `क्लिक`, or a letter name: `x` / `एक्स`), *spelling* (spellings in the same Indian script that differ only in vowel length or nasal spelling: `करुंगी` / `करूंगी`, `हिन्दी` / `हिंदी`, `കുറേ` / `കുറെ`; words in the word list are exempt, so `की` / `कि` stays wrong), *spacing* (words joined or split differently, including Malayalam sandhi joins such as `കുട എടുക്കാൻ` / `കുടയെടുക്കാൻ`), *other script* (a wrong word in a script the reference never uses: Malayalam written in Cyrillic or Tamil letters, Hindi in Urdu script, romanized words missing from the word list; usually a wrong language guess) or *wrong* (a different, missing or extra word). The buckets add up to the WER numerator. Wrong words are also split into English and Indian-language words, judged by how the word is written.
- **Language tags** group the scores: `hi`, `ml`, `en`, and `hi-en` or `ml-en` for code-switched speech.
- Recordings (`data/clips/`) and cached transcripts (`results/`) are personal voice data and are git-ignored; `data/manifest.jsonl` holds the references.

---

## Deployment

### Render (Blueprint)

1. Push the repository to GitHub.
2. Create a free Postgres database on [Neon](https://neon.tech) in the region of your Render service (Render's default is Oregon, AWS US West 2) and copy its **pooled** connection string. Any Postgres works; Render's own free database expires after 30 days.
3. In Render: **New → Blueprint**, then select the repository. `render.yaml` creates **`arabella`**, a Docker web service (free plan) health-checked at `/api/health`.
4. Enter **`DATABASE_URL`** (the connection string), **`SARVAM_API_KEY`** and **`GEMINI_API_KEY`** when prompted (the Blueprint runs Gemini first, for live text, with Sarvam as fallback; both keys are needed), and **`STT_DAILY_SESSION_LIMIT`** (about 80% of the model's requests-per-day limit, or leave it empty for no cap). The other settings are defined in `render.yaml`.

Render redeploys on every push to the connected branch, except pushes that only touch the paths under `buildFilter` in `render.yaml` (README, tests, evaluation harness, Pipecat service).

On start, the container runs `alembic upgrade head` and then uvicorn on `$PORT` with `--proxy-headers`, so the app sees the real client IP and HTTPS scheme.

**No nginx needed.** Render's proxy handles TLS, the HTTP→HTTPS redirect, WebSocket upgrades and forwarding headers. The app itself compresses responses (gzip) and sets cache headers: Vite's content-hashed `assets/*` are cached for a year (`immutable`), while `index.html` and other files are revalidated, so new deploys appear immediately.

### Custom domain

1. Render → web service → **Settings → Custom Domains → Add** your subdomain, e.g. `app.example.com`.
2. At the DNS provider, add a `CNAME` record: name `app`, target the service's `*.onrender.com` host.
3. Click **Verify** in Render. The TLS certificate is issued automatically.

### Cost controls

- Use a Gemini API key whose usage you control. Lowering the API's **per-minute and per-day quotas** in Google Cloud is a hard cap; budgets only send alerts.
- Sarvam bills per second of audio, and is used only when Gemini fails with the route above. A small prepaid balance is a hard cap.
- The app caps concurrent and hourly sessions, and `STT_DAILY_SESSION_LIMIT` caps sessions per day below the provider's quota.

---

## Design decisions

| Decision | Reason |
|---|---|
| **Layered backend** (router → service → repository → model) | Each layer has one job. Routes only handle HTTP, services hold the rules, repositories are the only SQL |
| **Strategy + Adapter + Factory** for speech-to-text | The WebSocket route depends only on an interface, so swapping Gemini for e.g. self-hosted Whisper means adding one class and changing `STT_PROVIDER` |
| **Dependency injection** (`Depends`) | Tests replace the database, provider and limiter without touching application code |
| **Vite SPA served by FastAPI** (not Next.js) | One container, one URL, no CORS. Serverless platforms can't hold long-lived WebSockets, and SSR adds nothing for a mic app |
| **Backend audio proxy** | Keeps the API key off the client and allows rate limiting and error mapping |
| **Auto-detect languages** instead of fixed hints | Code-switching works out of the box with no language selection |
| **Session state above the routes** (React context) | Recording and auto-save survive page navigation |
| **Anonymous cookie ownership** instead of login | Private history with no sign-up friction for a demo; real accounts are the natural next step |
| **In-memory rate limiter** | Fits a single instance with zero extra infrastructure; Redis would be the multi-instance upgrade |

---

## Known limitations

- **Session length:** Gemini Live sessions are limited to about 10 minutes of continuous audio. Text captured up to that point is kept and saved; automatic reconnection is not implemented.
- **Script choice is the model's:** mixed Hindi and English usually comes out romanized (Hinglish), while Malayalam and most other languages stay in their native script even when mixed with English.
- **Language labels come from the script:** the current model doesn't report a language, so labels are inferred from the writing system. That can't separate languages sharing a script (Hindi vs Marathi), and romanized speech such as Hinglish is labelled English. If the model starts reporting `language_code`, it is used automatically.
- **Text-to-speech** depends on the voices installed on the device; without a matching voice the browser default is used.
- **History is per browser:** clearing cookies or switching device starts an empty history.
- **Per-browser and per-IP limits** are in memory: they reset on restart and aren't shared across instances. The daily cap is stored in the database.
- **The daily cap counts sessions**, which approximates the provider's request count; keep a margin below the real limit.
- **Free tiers:** Render's free service sleeps when idle (~30 s cold start). On the Gemini API free tier, Google may use submitted content to improve its products, so avoid recording anything sensitive.
- **Browser requirements:** microphone access needs HTTPS (or `localhost`) and a browser with `AudioWorklet` support (all current major browsers).

---

## License

[Apache License 2.0](LICENSE). The public datasets mentioned above are not part of this repository and keep their own licenses.
