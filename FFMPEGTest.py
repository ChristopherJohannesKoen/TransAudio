import subprocess

try:
    # Check if FFmpeg can run and print its version
    subprocess.run(["ffmpeg", "-version"], check=True)
    print("FFmpeg is successfully running!")
except FileNotFoundError:
    print("FFmpeg not found! Check the installation and PATH.")
