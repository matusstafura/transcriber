# Transcriber

Transcribe video/audio to SRT subtitles using OpenAI API.

## Overview:

- Extracts audio → compresses to ~60MB mono mp3
- Splits into 20-min chunks (stays under 25MB API limit)
- Transcribes each chunk via OpenAI
- Merges with corrected timestamps
- Outputs clean .srt

## Usage:
```bash
python transcribe.py movie.mp4 -l de
python transcribe.py podcast.mp3 -l en --model whisper-1
```

## Requirements:
```bash
pip install openai pydub --break-system-packages
```

## Environment:
```bash
export OPENAI_API_KEY=sk-your-key-here
```
