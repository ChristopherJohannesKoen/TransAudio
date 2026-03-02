import whisper
import torch
import math
from tqdm import tqdm
import numpy as np
import ffmpeg

# Function to load audio using FFmpeg with error handling
def load_audio_ffmpeg(audio_file, sample_rate=16000):
    try:
        # Use ffmpeg to load the audio file
        out, err = (
            ffmpeg.input(audio_file, threads=0)
            .output("pipe:", format="wav", acodec="pcm_s16le", ac=1, ar=f"{sample_rate}")
            .run(capture_stdout=True, capture_stderr=True)
        )
        return np.frombuffer(out, np.int16).flatten().astype(np.float32) / 32768.0
    except ffmpeg.Error as e:
        print(f"FFmpeg error: {e.stderr.decode()}")  # Log the FFmpeg error output
        raise e  # Raise the exception to stop the program if there's an error

# Function to transcribe audio with progress bar
def transcribe_audio_with_progress(audio_file, output_file):
    # Load the Whisper model and move it to GPU if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = whisper.load_model("large").to(device)

    # Load the audio data using FFmpeg
    audio = load_audio_ffmpeg(audio_file)

    # Whisper processes at 16kHz sample rate
    sample_rate = 16000

    # Calculate the number of chunks (assuming Whisper processes in 30-second chunks)
    total_duration = len(audio) / sample_rate  # duration in seconds
    chunk_size = 30  # Whisper processes 30-second chunks
    num_chunks = math.ceil(total_duration / chunk_size)

    # Initialize a list to store the transcription results
    full_transcription = []

    # Process each chunk and update the progress bar
    print(f"Transcribing {num_chunks} chunks...")
    for i in tqdm(range(num_chunks), desc="Transcribing"):
        start = int(i * chunk_size * sample_rate)
        end = int(min((i + 1) * chunk_size * sample_rate, len(audio)))

        # Extract the chunk of audio data
        audio_chunk = audio[start:end]

        # Process the chunk with Whisper
        audio_chunk = whisper.pad_or_trim(np.array(audio_chunk))
        mel = whisper.log_mel_spectrogram(audio_chunk).to(device)

        # Decode the transcription
        options = whisper.DecodingOptions(fp16=False)
        result = whisper.decode(model, mel, options)

        # Append the text of this chunk to the full transcription
        full_transcription.append(result.text)

    # Combine all chunks into the final transcription
    transcription_text = ' '.join(full_transcription)

    # Save the transcription to a text file
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(transcription_text)

    print(f"Transcription saved to: {output_file}")

# Function to convert mp3 to wav using FFmpeg if needed
def convert_mp3_to_wav(input_file, output_file):
    try:
        ffmpeg.input(input_file).output(output_file).run()
        print(f"Converted {input_file} to {output_file}")
    except ffmpeg.Error as e:
        print(f"FFmpeg error during conversion: {e.stderr.decode()}")
        raise e

# Main logic to decide whether to use mp3 or wav
def main(audio_file, output_file):
    if audio_file.endswith('.mp3'):
        # If it's an mp3 file, convert it to wav first
        wav_file = audio_file.replace(".mp3", ".wav")
        convert_mp3_to_wav(audio_file, wav_file)
        transcribe_audio_with_progress(wav_file, output_file)
    else:
        # If it's already a wav file, just transcribe
        transcribe_audio_with_progress(audio_file, output_file)

# Replace 'your_audio_file.mp3' with the path to your audio file
# Specify the output text file where the transcription will be saved
main("GMT20241202-145920_Recording_1686x768.mp4", "transcription_output-GMT20241202-145920_Recording_1686x768.txt")
