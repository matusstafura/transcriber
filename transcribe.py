#!/usr/bin/env python3
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    from openai import OpenAI
except ImportError:
    print("Error: openai package not installed")
    print("Run: pip install openai --break-system-packages")
    sys.exit(1)

try:
    from pydub import AudioSegment
except ImportError:
    print("Error: pydub package not installed")
    print("Run: pip install pydub --break-system-packages")
    sys.exit(1)


# Config
MAX_CHUNK_SIZE_MB = 24  # Stay under 25MB limit
CHUNK_DURATION_MS = 20 * 60 * 1000  # 20 minutes in milliseconds
AUDIO_BITRATE = "64k"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Transcribe video/audio to SRT using OpenAI API"
    )
    parser.add_argument("input", help="Input video or audio file")
    parser.add_argument(
        "-l", "--language", required=True,
        help="Language code (e.g., de, en, sk, fr, es)"
    )
    parser.add_argument(
        "-m", "--model", default="gpt-4o-mini-transcribe",
        choices=["gpt-4o-mini-transcribe", "gpt-4o-transcribe", "whisper-1"],
        help="OpenAI model (default: gpt-4o-mini-transcribe)"
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="Show detailed progress"
    )
    return parser.parse_args()


def check_api_key():
    if not os.environ.get("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY environment variable not set")
        print("Run: export OPENAI_API_KEY=sk-your-key-here")
        sys.exit(1)


def extract_audio(input_file: str, output_file: str, verbose: bool = False):
    """Extract audio from video and compress to mono mp3."""
    if verbose:
        print(f"Extracting audio from {input_file}...")
    
    cmd = [
        "ffmpeg", "-y", "-i", input_file,
        "-vn",  # No video
        "-ac", "1",  # Mono
        "-ab", AUDIO_BITRATE,
        "-ar", "16000",  # 16kHz sample rate (good for speech)
        "-f", "mp3",
        output_file
    ]
    
    result = subprocess.run(
        cmd, 
        capture_output=True, 
        text=True
    )
    
    if result.returncode != 0:
        print(f"Error extracting audio: {result.stderr}")
        sys.exit(1)
    
    size_mb = os.path.getsize(output_file) / (1024 * 1024)
    if verbose:
        print(f"Audio extracted: {size_mb:.1f} MB")
    
    return size_mb


def split_audio(audio_path: str, temp_dir: str, verbose: bool = False):
    """Split audio into chunks under 25MB."""
    if verbose:
        print("Loading audio for splitting...")
    
    audio = AudioSegment.from_mp3(audio_path)
    duration_ms = len(audio)
    
    chunks = []
    start = 0
    chunk_num = 0
    
    while start < duration_ms:
        end = min(start + CHUNK_DURATION_MS, duration_ms)
        chunk = audio[start:end]
        
        chunk_path = os.path.join(temp_dir, f"chunk_{chunk_num:03d}.mp3")
        chunk.export(chunk_path, format="mp3", bitrate=AUDIO_BITRATE)
        
        chunk_size = os.path.getsize(chunk_path) / (1024 * 1024)
        
        chunks.append({
            "path": chunk_path,
            "start_ms": start,
            "end_ms": end,
            "size_mb": chunk_size
        })
        
        if verbose:
            print(f"  Chunk {chunk_num + 1}: {start // 1000}s - {end // 1000}s ({chunk_size:.1f} MB)")
        
        start = end
        chunk_num += 1
    
    if verbose:
        print(f"Split into {len(chunks)} chunks")
    
    return chunks


def transcribe_chunk(client: OpenAI, chunk_path: str, language: str, model: str):
    """Send chunk to OpenAI and get SRT."""
    with open(chunk_path, "rb") as f:
        response = client.audio.transcriptions.create(
            model=model,
            file=f,
            language=language,
            response_format="srt"
        )
    return response


def parse_srt_time(time_str: str) -> int:
    """Parse SRT timestamp to milliseconds."""
    time_str = time_str.strip()
    parts = time_str.replace(",", ":").split(":")
    hours, minutes, seconds, ms = map(int, parts)
    return (hours * 3600 + minutes * 60 + seconds) * 1000 + ms


def format_srt_time(ms: int) -> str:
    """Format milliseconds to SRT timestamp."""
    hours = ms // 3600000
    ms %= 3600000
    minutes = ms // 60000
    ms %= 60000
    seconds = ms // 1000
    ms %= 1000
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{ms:03d}"


def adjust_srt_timestamps(srt_content: str, offset_ms: int) -> list:
    """Adjust SRT timestamps by offset and return subtitle entries."""
    entries = []
    blocks = srt_content.strip().split("\n\n")
    
    for block in blocks:
        lines = block.strip().split("\n")
        if len(lines) < 3:
            continue
        
        # Parse timestamp line
        time_line = lines[1]
        if " --> " not in time_line:
            continue
        
        start_str, end_str = time_line.split(" --> ")
        start_ms = parse_srt_time(start_str) + offset_ms
        end_ms = parse_srt_time(end_str) + offset_ms
        
        # Get text (may be multiple lines)
        text = "\n".join(lines[2:])
        
        entries.append({
            "start_ms": start_ms,
            "end_ms": end_ms,
            "text": text
        })
    
    return entries


def merge_srt_entries(all_entries: list) -> str:
    """Merge all entries into final SRT content."""
    output = []
    for i, entry in enumerate(all_entries, 1):
        start = format_srt_time(entry["start_ms"])
        end = format_srt_time(entry["end_ms"])
        output.append(f"{i}\n{start} --> {end}\n{entry['text']}")
    
    return "\n\n".join(output) + "\n"


def main():
    args = parse_args()
    check_api_key()
    
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: File not found: {args.input}")
        sys.exit(1)
    
    output_path = input_path.with_suffix(".srt")
    
    print(f"Input: {input_path}")
    print(f"Output: {output_path}")
    print(f"Language: {args.language}")
    print(f"Model: {args.model}")
    print()
    
    client = OpenAI()
    
    with tempfile.TemporaryDirectory() as temp_dir:
        # Step 1: Extract audio
        audio_path = os.path.join(temp_dir, "audio.mp3")
        audio_size = extract_audio(str(input_path), audio_path, args.verbose)
        
        # Step 2: Split if needed
        if audio_size > MAX_CHUNK_SIZE_MB:
            chunks = split_audio(audio_path, temp_dir, args.verbose)
        else:
            chunks = [{
                "path": audio_path,
                "start_ms": 0,
                "end_ms": None,
                "size_mb": audio_size
            }]
        
        # Step 3: Transcribe each chunk
        all_entries = []
        total_chunks = len(chunks)
        
        for i, chunk in enumerate(chunks):
            print(f"Transcribing chunk {i + 1}/{total_chunks}...", end=" ", flush=True)
            
            srt_content = transcribe_chunk(
                client, 
                chunk["path"], 
                args.language, 
                args.model
            )
            
            entries = adjust_srt_timestamps(srt_content, chunk["start_ms"])
            all_entries.extend(entries)
            
            print("done")
        
        # Step 4: Merge and save
        final_srt = merge_srt_entries(all_entries)
        
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(final_srt)
    
    print()
    print(f"Saved: {output_path}")
    print(f"Subtitles: {len(all_entries)} entries")


if __name__ == "__main__":
    main()
