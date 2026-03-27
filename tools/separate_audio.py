#!/usr/bin/env python3
"""
Audio Separation Tool
Extracts and separates audio from video files
"""
import os
import sys
import argparse

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.audio_separator import AudioSeparator


def main():
    parser = argparse.ArgumentParser(description="Audio Separation Tool")
    parser.add_argument("--video", "-v", type=str, required=True, help="Path to input video file")
    parser.add_argument("--output", "-o", type=str, default="processed_audio", help="Output directory")
    parser.add_argument("--model", "-m", type=str, default="htdemucs", 
                       help="Demucs model name (default: htdemucs)")
    parser.add_argument("--use-ffmpeg", action="store_true", 
                       help="Force use FFmpeg instead of Demucs")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.video):
        print(f"Error: Video file not found: {args.video}")
        return
    
    separator = AudioSeparator(model=args.model)
    
    print(f"Processing video: {args.video}")
    
    use_demucs = not args.use_ffmpeg
    
    try:
        result = separator.process_video(
            args.video, 
            args.output, 
            use_demucs=use_demucs
        )
        
        print("\nProcessing complete!")
        print(f"Original video: {result['original_video']}")
        print(f"Extracted audio: {result['extracted_audio']}")
        print("\nSeparated tracks:")
        for track_name, track_path in result['separated_tracks'].items():
            if os.path.exists(track_path):
                print(f"  - {track_name}: {track_path}")
        
    except Exception as e:
        print(f"Error: {str(e)}")
        print("\nNote: If Demucs is not installed, you can:")
        print("  1. Install Demucs: pip install demucs")
        print("  2. Or use --use-ffmpeg flag for basic separation")


if __name__ == "__main__":
    main()
