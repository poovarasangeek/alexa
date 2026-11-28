# 🎙️ Local Voice Assistant (Alexa)

A fully offline, high-speed, and privacy-focused voice assistant for Linux. This project combines state-of-the-art Speech-to-Text (STT), Text-to-Speech (TTS), and local Large Language Models (LLMs) to create a responsive, conversational AI—without sending a single byte of data to the cloud.

## ✨ Features

- **100% Offline & Private:** All processing happens locally on your machine.
- **Lightning Fast STT:** Powered by NVIDIA Parakeet TDT 0.6B (via `onnx-asr`) for ultra-low latency transcription.
- **Natural TTS:** Uses Piper TTS loaded directly into memory for instant, human-like speech synthesis.
- **Smart Intent Routing:** A fast Regex-based intent engine handles common commands instantly, with a local LLM fallback for open-ended conversation.
- **Contextual Memory:** Remembers past conversations and facts using a local SQLite FTS5 database.
- **Follow-up Window:** Allows chained commands without needing to repeat the wake word.
- **Wake Word:** Triggered by "Alexa" using `openWakeWord`.

## 🏗️ Architecture

1. **Wake Word:** `openWakeWord` listens for "Alexa".
2. **VAD:** `Silero VAD` detects when you start and stop speaking.
3. **STT:** `NVIDIA Parakeet` transcribes your audio to text.
4. **Intent Engine:** Fast Regex matches system commands (e.g., "open terminal", "volume up"). If no match, it queries the LLM.
5. **LLM:** `llama.cpp` runs a small local model (e.g., Qwen 2.5 1.5B or LFM 2.5) for conversational responses.
6. **TTS:** `Piper` synthesizes the response and plays it through your speakers.

## 📋 Prerequisites

- **OS:** Linux (tested on Ubuntu 22.04+)
- **Audio Server:** PipeWire or PulseAudio
- **Python:** 3.10 or higher
- **Hardware:** A CPU with at least 8GB of RAM (No GPU required, though one will speed up the LLM).

## 🚀 Installation

**1. Clone the repository:**
```bash
git clone https://github.com/YOUR_USERNAME/alexa.git
cd alexa
2. Create and activate a virtual environment:

bash
python3 -m venv venv
source venv/bin/activate
3. Install dependencies:

bash
pip install -r requirements.txt
📦 Model Setup
This repository does not include the AI models. You must download them manually.

1. Create the necessary folders:

bash
mkdir -p voices wakeword
2. Piper TTS Model:

Download en_GB-jenny_dioco-medium.onnx (and its .json file) from the Piper Voices page.

Place both files in the voices/ folder.

3. OpenWakeWord Model:

Download alexa_v0.1.onnx from the openWakeWord GitHub releases.

Place it in the wakeword/ folder.

4. Parakeet STT Model:

The Parakeet model will automatically download via Hugging Face the first time you run the script.

🧠 Setup the LLM Server (llama.cpp)
This assistant relies on an OpenAI-compatible local server to handle conversational fallback. You will need to download a GGUF model (e.g., Qwen 2.5 1.5B Instruct or Liquid LFM 2.5 1.2B).

Start the server in a separate terminal:

bash
# Example using llama.cpp
llama-server -m /path/to/your/model.gguf -c 4096 -t 8 --host 127.0.0.1 --port 8080
🎧 Recommended Audio Setup (Echo Cancellation)
To prevent the assistant from hearing its own voice through your speakers, enable echo cancellation in PipeWire/PulseAudio:

bash
pactl load-module module-echo-cancel aec_method=webrtc
Then, open pavucontrol, go to Input Devices, and select "Noise Canceling source" as your default microphone.

🎮 Usage
Run the assistant:

bash
python3 alexa.py
Say "Alexa" followed by your command.

Supported Commands
Category	Examples
System	"Open terminal", "Take a screenshot", "Lock the screen"
Media	"Volume up", "Mute", "Play music"
Info	"What time is it?", "What's the weather?", "Battery level"
Network	"Turn on Wi-Fi", "Turn off Bluetooth", "What's my IP?"
Memory	"Remember that my favorite color is blue"
🛠️ Troubleshooting
Microphone issues: Run alsamixer (press F4 for capture) and ensure your mic volume is around 50%. Too high will cause clipping; too low will prevent the wake word from firing.

KMP_DUPLICATE_LIB_OK Error: If you encounter crashes related to OpenMP, the script sets os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE" by default. Ensure this line is not removed.

False Wakes: If the assistant triggers randomly, increase WAKEWORD_THRESHOLD in the script (e.g., from 0.20 to 0.50).

📜 Credits & Acknowledgments
openWakeWord

NVIDIA Parakeet

ONNX ASR

Piper TTS

llama.cpp

text

### 💡 Quick GitHub Checklist before you push:
1. Ensure your `requirements.txt` includes: `numpy`, `sounddevice`, `requests`, `onnx-asr`, `piper-tts`, `openwakeword`, `torch` (for Silero VAD).
2. Ensure your `.gitignore` includes `venv/`, `*.onnx`, `*.json` (for the models), and `__pycache__/`.
3. If you get a chance, take a screenshot of the terminal when Alexa is responding, and add it to the README! People love seeing a demo.
Give me the text to copy entirely once
markdown
# 🎙️ Local Voice Assistant (Alexa)

A fully offline, high-speed, and privacy-focused voice assistant for Linux. This project combines state-of-the-art Speech-to-Text (STT), Text-to-Speech (TTS), and local Large Language Models (LLMs) to create a responsive, conversational AI—without sending a single byte of data to the cloud.

## ✨ Features

- **100% Offline & Private:** All processing happens locally on your machine.
- **Lightning Fast STT:** Powered by NVIDIA Parakeet TDT 0.6B (via `onnx-asr`) for ultra-low latency transcription.
- **Natural TTS:** Uses Piper TTS loaded directly into memory for instant, human-like speech synthesis.
- **Smart Intent Routing:** A fast Regex-based intent engine handles common commands instantly, with a local LLM fallback for open-ended conversation.
- **Contextual Memory:** Remembers past conversations and facts using a local SQLite FTS5 database.
- **Follow-up Window:** Allows chained commands without needing to repeat the wake word.
- **Wake Word:** Triggered by "Alexa" using `openWakeWord`.

## 🏗️ Architecture

1. **Wake Word:** `openWakeWord` listens for "Alexa".
2. **VAD:** `Silero VAD` detects when you start and stop speaking.
3. **STT:** `NVIDIA Parakeet` transcribes your audio to text.
4. **Intent Engine:** Fast Regex matches system commands (e.g., "open terminal", "volume up"). If no match, it queries the LLM.
5. **LLM:** `llama.cpp` runs a small local model (e.g., Qwen 2.5 1.5B or LFM 2.5) for conversational responses.
6. **TTS:** `Piper` synthesizes the response and plays it through your speakers.

## 📋 Prerequisites

- **OS:** Linux (tested on Ubuntu 22.04+)
- **Audio Server:** PipeWire or PulseAudio
- **Python:** 3.10 or higher
- **Hardware:** A CPU with at least 8GB of RAM (No GPU required, though one will speed up the LLM).

## 🚀 Installation

**1. Clone the repository:**
```bash
git clone https://github.com/YOUR_USERNAME/alexa.git
cd alexa
2. Create and activate a virtual environment:

bash
python3 -m venv venv
source venv/bin/activate
3. Install dependencies:

bash
pip install -r requirements.txt
📦 Model Setup
This repository does not include the AI models. You must download them manually.

1. Create the necessary folders:

bash
mkdir -p voices wakeword
2. Piper TTS Model:

Download en_GB-jenny_dioco-medium.onnx (and its .json file) from the Piper Voices page.

Place both files in the voices/ folder.

3. OpenWakeWord Model:

Download alexa_v0.1.onnx from the openWakeWord GitHub releases.

Place it in the wakeword/ folder.

4. Parakeet STT Model:

The Parakeet model will automatically download via Hugging Face the first time you run the script.

🧠 Setup the LLM Server (llama.cpp)
This assistant relies on an OpenAI-compatible local server to handle conversational fallback. You will need to download a GGUF model (e.g., Qwen 2.5 1.5B Instruct or Liquid LFM 2.5 1.2B).

Start the server in a separate terminal:

bash
# Example using llama.cpp
llama-server -m /path/to/your/model.gguf -c 4096 -t 8 --host 127.0.0.1 --port 8080
🎧 Recommended Audio Setup (Echo Cancellation)
To prevent the assistant from hearing its own voice through your speakers, enable echo cancellation in PipeWire/PulseAudio:

bash
pactl load-module module-echo-cancel aec_method=webrtc
Then, open pavucontrol, go to Input Devices, and select "Noise Canceling source" as your default microphone.

🎮 Usage
Run the assistant:

bash
python3 alexa.py
Say "Alexa" followed by your command.

Supported Commands
Category	Examples
System	"Open terminal", "Take a screenshot", "Lock the screen"
Media	"Volume up", "Mute", "Play music"
Info	"What time is it?", "What's the weather?", "Battery level"
Network	"Turn on Wi-Fi", "Turn off Bluetooth", "What's my IP?"
Memory	"Remember that my favorite color is blue"
🛠️ Troubleshooting
Microphone issues: Run alsamixer (press F4 for capture) and ensure your mic volume is around 50%. Too high will cause clipping; too low will prevent the wake word from firing.

KMP_DUPLICATE_LIB_OK Error: If you encounter crashes related to OpenMP, the script sets os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE" by default. Ensure this line is not removed.

False Wakes: If the assistant triggers randomly, increase WAKEWORD_THRESHOLD in the script (e.g., from 0.20 to 0.50).

📜 Credits & Acknowledgments
openWakeWord

NVIDIA Parakeet

ONNX ASR

Piper TTS

llama.cpp
