"""
Audio Separation Module - Separates vocals from background music
Supports Demucs (recommended) and FFmpeg-based methods
"""
import os
import subprocess
from typing import Optional
from pathlib import Path


class AudioSeparator:
    """Audio separation manager"""

    def __init__(self, model: str = "htdemucs"):
        """
        Initialize audio separator

        Args:
            model: Demucs model name (default: htdemucs)
        """
        self.model = model
        self._check_demucs_available()

    def _check_demucs_available(self) -> bool:
        """Check if Demucs is available"""
        try:
            result = subprocess.run(
                ["python", "-m", "pip", "show", "demucs"],
                capture_output=True,
                text=True
            )
            self.demucs_available = result.returncode == 0
        except Exception:
            self.demucs_available = False
        return self.demucs_available

    def extract_audio_from_video(self, video_path: str, output_path: Optional[str] = None) -> str:
        """
        Extract audio track from video using FFmpeg

        Args:
            video_path: Path to video file
            output_path: Output audio file path (optional)

        Returns:
            Path to extracted audio file
        """
        if output_path is None:
            output_path = os.path.splitext(video_path)[0] + ".wav"

        cmd = [
            "ffmpeg",
            "-i", video_path,
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "44100",
            "-ac", "2",
            "-y",
            output_path
        ]

        try:
            subprocess.run(cmd, check=True, capture_output=True)
            return output_path
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"FFmpeg error: {e.stderr.decode() if e.stderr else str(e)}")

    def separate_with_demucs(self, audio_path: str, output_dir: str = "separated_audio") -> dict:
        """
        Separate audio using Demucs

        Args:
            audio_path: Input audio file path
            output_dir: Output directory

        Returns:
            Dictionary with paths to separated tracks
        """
        os.makedirs(output_dir, exist_ok=True)

        try:
            cmd = [
                "python", "-m", "demucs.separate",
                "-n", self.model,
                "--out", output_dir,
                audio_path
            ]

            subprocess.run(cmd, check=True, capture_output=True)

            audio_name = os.path.splitext(os.path.basename(audio_path))[0]
            base_output_dir = os.path.join(output_dir, self.model, audio_name)

            tracks = {
                "vocals": os.path.join(base_output_dir, "vocals.wav"),
                "drums": os.path.join(base_output_dir, "drums.wav"),
                "bass": os.path.join(base_output_dir, "bass.wav"),
                "other": os.path.join(base_output_dir, "other.wav")
            }

            return tracks

        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Demucs error: {e.stderr.decode() if e.stderr else str(e)}")

    def separate_with_ffmpeg(self, audio_path: str, output_dir: str = "separated_audio") -> dict:
        """
        Simple audio separation using FFmpeg (less effective than Demucs)
        Uses channel subtraction for basic stereo separation

        Args:
            audio_path: Input audio file path
            output_dir: Output directory

        Returns:
            Dictionary with paths to separated tracks
        """
        os.makedirs(output_dir, exist_ok=True)
        audio_name = os.path.splitext(os.path.basename(audio_path))[0]

        vocals_path = os.path.join(output_dir, f"{audio_name}_vocals.wav")
        bg_path = os.path.join(output_dir, f"{audio_name}_background.wav")

        try:
            vocals_cmd = [
                "ffmpeg",
                "-i", audio_path,
                "-af", "pan=stereo|c0=c0|c1=-c1",
                "-y",
                vocals_path
            ]

            bg_cmd = [
                "ffmpeg",
                "-i", audio_path,
                "-af", "pan=stereo|c0=c0-c1|c1=c0-c1",
                "-y",
                bg_path
            ]

            subprocess.run(vocals_cmd, check=True, capture_output=True)
            subprocess.run(bg_cmd, check=True, capture_output=True)

            return {
                "vocals": vocals_path,
                "background": bg_path
            }

        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"FFmpeg separation error: {e.stderr.decode() if e.stderr else str(e)}")

    def process_video(self, video_path: str, output_dir: str = "processed_audio", 
                     use_demucs: bool = True) -> dict:
        """
        Complete pipeline: extract audio from video and separate tracks

        Args:
            video_path: Input video file
            output_dir: Output directory
            use_demucs: Whether to use Demucs (if available)

        Returns:
            Dictionary with all processed file paths
        """
        os.makedirs(output_dir, exist_ok=True)

        print(f"Extracting audio from {video_path}...")
        audio_path = self.extract_audio_from_video(
            video_path, 
            os.path.join(output_dir, "original_audio.wav")
        )

        print(f"Separating audio tracks...")
        if use_demucs and self.demucs_available:
            print("Using Demucs for high-quality separation...")
            separated_tracks = self.separate_with_demucs(audio_path, output_dir)
        else:
            print("Using FFmpeg for basic separation...")
            separated_tracks = self.separate_with_ffmpeg(audio_path, output_dir)

        result = {
            "original_video": video_path,
            "extracted_audio": audio_path,
            "separated_tracks": separated_tracks
        }

        return result
