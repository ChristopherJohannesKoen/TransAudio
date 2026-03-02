import whisper
import torch

def transcribe_audio_whisper(audio_file, output_file):
    # Load the Whisper model and move it to GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = whisper.load_model("small").to(device)

    # Transcribe the audio file
    result = model.transcribe(audio_file)

    # Save the transcription to a text file
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(result["text"])

    print("Transcription saved to:", output_file)

transcribe_audio_whisper("DnD - Uni Platoni - 2024-08-11 - 1 (2).wav", "transcription_output.txt")
