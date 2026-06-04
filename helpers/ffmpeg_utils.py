from pathlib import Path
from pydub import AudioSegment
import imageio_ffmpeg as ffmpeg


def get_ffmpeg_exe() -> str:
    """Return the ffmpeg executable path provided by imageio_ffmpeg."""
    return str(ffmpeg.get_ffmpeg_exe())


def convert_to_wav(input_path, output_path, input_format=None):
    """Convert an audio/video file to WAV using pydub and imageio-ffmpeg.

    Args:
        input_path: Path to input file.
        output_path: Path where WAV will be written.
        input_format: Optional input format (e.g., 'mp4'). If None, pydub
            will attempt to autodetect.
    Returns:
        The output path as string.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    converter = get_ffmpeg_exe()
    AudioSegment.converter = converter
    audio = AudioSegment.from_file(str(input_path), format=input_format)
    audio.export(str(output_path), format="wav")
    return str(output_path)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Convert audio/video to WAV using ffmpeg+pydub")
    p.add_argument("input", help="Input file path")
    p.add_argument("output", help="Output WAV path")
    p.add_argument("--format", help="Optional input format", default=None)
    args = p.parse_args()
    convert_to_wav(args.input, args.output, args.format)
