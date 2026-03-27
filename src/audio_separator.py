"""
Audio Separation Module - Separates vocals from background music
Supports Demucs (recommended) and FFmpeg-based methods
"""
import os
import subprocess
from typing import Optional, List, Dict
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
                ["python3", "-m", "pip", "show", "demucs"],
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

    def extract_audio_from_clips(self, clip_paths: List[str], output_dir: str) -> Dict[str, str]:
        """
        Extract audio from multiple video clips

        Args:
            clip_paths: List of video clip paths
            output_dir: Output directory for audio files

        Returns:
            Dictionary mapping clip paths to their audio paths
        """
        os.makedirs(output_dir, exist_ok=True)
        audio_mapping = {}

        for clip_path in clip_paths:
            clip_name = os.path.splitext(os.path.basename(clip_path))[0]
            audio_path = os.path.join(output_dir, f"{clip_name}.wav")
            
            try:
                extracted_path = self.extract_audio_from_video(clip_path, audio_path)
                audio_mapping[clip_path] = extracted_path
                print(f"  Extracted audio: {extracted_path}")
            except Exception as e:
                print(f"  Warning: Failed to extract audio from {clip_path}: {str(e)}")
                audio_mapping[clip_path] = None

        return audio_mapping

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
                "python3", "-m", "demucs.separate",
                "-n", self.model,
                "--out", output_dir,
                audio_path
            ]

            result = subprocess.run(cmd, check=True, capture_output=True, text=True)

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
            error_msg = e.stderr if e.stderr else str(e)
            print(f"  Demucs error: {error_msg}")
            # Fallback to simple extraction
            print(f"  Falling back to simple audio extraction...")
            return {
                "original": audio_path,
                "error": f"Demucs failed: {str(error_msg)}",
                "note": "Demucs failed due to CUDA dependencies. Using original audio."
            }
        except Exception as e:
            print(f"  Demucs error: {str(e)}")
            # Fallback to simple extraction
            print(f"  Falling back to simple audio extraction...")
            return {
                "original": audio_path,
                "error": f"Demucs failed: {str(e)}",
                "note": "Demucs failed due to unexpected error. Using original audio."
            }

    def separate_with_ffmpeg(self, audio_path: str, output_dir: str = "separated_audio") -> dict:
        """
        Simple audio separation using FFmpeg
        Uses high-pass filter for basic vocal separation

        Args:
            audio_path: Input audio file path
            output_dir: Output directory

        Returns:
            Dictionary with paths to separated tracks
        """
        os.makedirs(output_dir, exist_ok=True)
        audio_name = os.path.splitext(os.path.basename(audio_path))[0]
        vocals_path = os.path.join(output_dir, f"vocals.wav")
        bg_path = os.path.join(output_dir, f"background.wav")

        try:
            # Extract vocals (high-pass filter)
            vocals_cmd = [
                "ffmpeg",
                "-i", audio_path,
                "-af", "highpass=f=1000",
                "-y",
                vocals_path
            ]

            # Extract background (low-pass filter)
            bg_cmd = [
                "ffmpeg",
                "-i", audio_path,
                "-af", "lowpass=f=1000",
                "-y",
                bg_path
            ]

            subprocess.run(vocals_cmd, check=True, capture_output=True)
            subprocess.run(bg_cmd, check=True, capture_output=True)

            return {
                "vocals": vocals_path,
                "background": bg_path
            }

        except Exception as e:
            print(f"  FFmpeg separation error: {str(e)}")
            # Fallback to original audio
            return {
                "original": audio_path
            }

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

        print(f"Audio extraction completed.")
        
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

    def process_clips_audio(self, clip_paths: List[str], output_dir: str, 
                           use_demucs: bool = True) -> Dict[str, Dict]:
        """
        Process audio for multiple video clips: extract and separate

        Args:
            clip_paths: List of video clip paths
            output_dir: Output directory for audio files
            use_demucs: Whether to use Demucs for separation

        Returns:
            Dictionary mapping clip paths to their audio processing results
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Extract audio from all clips
        print(f"Extracting audio from {len(clip_paths)} clips...")
        audio_mapping = self.extract_audio_from_clips(clip_paths, output_dir)
        
        # Separate audio for each clip
        results = {}
        for clip_path, audio_path in audio_mapping.items():
            if audio_path is None:
                results[clip_path] = {
                    "error": "Failed to extract audio",
                    "separated_tracks": {}
                }
                continue
            
            clip_name = os.path.splitext(os.path.basename(clip_path))[0]
            clip_output_dir = os.path.join(output_dir, f"{clip_name}_separated")
            
            try:
                print(f"Processing audio for {clip_name}...")
                if use_demucs and self.demucs_available:
                    print(f"  Using Demucs for {clip_name}...")
                    separated_tracks = self.separate_with_demucs(audio_path, clip_output_dir)
                else:
                    print(f"  Using FFmpeg for {clip_name}...")
                    separated_tracks = self.separate_with_ffmpeg(audio_path, clip_output_dir)
                
                results[clip_path] = {
                    "extracted_audio": audio_path,
                    "separated_tracks": separated_tracks
                }
                print(f"  Completed: {clip_name}")
                
            except Exception as e:
                print(f"  Error processing {clip_name}: {str(e)}")
                results[clip_path] = {
                    "extracted_audio": audio_path,
                    "error": str(e),
                    "separated_tracks": {}
                }
        
        return results
