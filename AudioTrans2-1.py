import whisper
import torch
import math
from tqdm import tqdm
import numpy as np
import ffmpeg
import os

def load_audio_ffmpeg(audio_file, sample_rate=16000):
    try:
        out, err = (
            ffmpeg.input(audio_file, threads=0)
            .output("pipe:", format="wav", acodec="pcm_s16le", ac=1, ar=f"{sample_rate}")
            .run(capture_stdout=True, capture_stderr=True)
        )
        return np.frombuffer(out, np.int16).flatten().astype(np.float32) / 32768.0
    except ffmpeg.Error as e:
        print(f"FFmpeg error: {e.stderr.decode()}")
        raise e

def convert_mp3_to_wav(input_file, output_file):
    try:
        ffmpeg.input(input_file).output(output_file).run()
        if not os.path.exists(output_file):
            raise RuntimeError(f"FFmpeg conversion failed. Output file not created: {output_file}")
        print(f"Converted {input_file} to {output_file}")
    except ffmpeg.Error as e:
        print(f"FFmpeg error during conversion: {e.stderr.decode()}")
        raise e

def transcribe_audio_with_progress(audio_file, output_file):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    model = whisper.load_model("large").to(device)

    audio = load_audio_ffmpeg(audio_file)
    sample_rate = 16000
    chunk_size = 30  # 30-second chunks
    total_duration = len(audio) / sample_rate
    num_chunks = math.ceil(total_duration / chunk_size)
    
    print(f"Total audio duration: {total_duration:.2f} seconds")
    print(f"Transcribing {num_chunks} chunks...")

    full_transcription = []
    for i in tqdm(range(num_chunks), desc="Transcribing"):
        start = int(i * chunk_size * sample_rate)
        end = int(min((i + 1) * chunk_size * sample_rate, len(audio)))
        
        # Extract and pad/truncate audio chunk
        audio_chunk = audio[start:end]
        audio_chunk = whisper.pad_or_trim(audio_chunk, length=chunk_size * sample_rate)

        # Compute log-Mel spectrogram with proper shape
        mel = whisper.log_mel_spectrogram(audio_chunk, n_mels=128).to(device)

        # Decode the transcription
        options = whisper.DecodingOptions(fp16=torch.cuda.is_available())
        result = whisper.decode(model, mel, options)
        full_transcription.append(result.text)

    # Combine all chunks into the final transcription
    transcription_text = ' '.join(full_transcription)
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(transcription_text)

    print(f"Transcription saved to: {output_file}")

def main(audio_file, output_file):
    if not os.path.exists(audio_file):
        raise FileNotFoundError(f"Input file not found: {audio_file}")
    
    if audio_file.endswith(('.mp3', '.mp4')):
        wav_file = audio_file.rsplit(".", 1)[0] + ".wav"
        convert_mp3_to_wav(audio_file, wav_file)
        transcribe_audio_with_progress(wav_file, output_file)
    elif audio_file.endswith('.wav'):
        transcribe_audio_with_progress(audio_file, output_file)
    else:
        raise ValueError("Unsupported file format. Please provide an mp3, mp4, or wav file.")

main("2026-01-23 12-02-21.mp4", "transcription_output-2026-01-23 12-02-21.mp4.txt")
