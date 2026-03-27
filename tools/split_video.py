#!/usr/bin/env python3
"""
Video Splitting Tool
Supports scene detection (PySceneDetect) and time-based splitting
"""
import os
import sys
import argparse

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.video_splitter import VideoSceneSplitter


def main():
    parser = argparse.ArgumentParser(description="Video Scene Splitting Tool")
    parser.add_argument("--video", "-v", type=str, required=True, help="Path to input video file")
    parser.add_argument("--output", "-o", type=str, default="output_clips", help="Output directory")
    parser.add_argument("--mode", "-m", type=str, choices=["scene", "time"], default="scene",
                       help="Splitting mode: 'scene' for PySceneDetect, 'time' for fixed intervals")
    parser.add_argument("--threshold", "-t", type=float, default=27.0,
                       help="Scene detection threshold (default: 27.0)")
    parser.add_argument("--interval", "-i", type=float, default=4.0,
                       help="Time interval in seconds for 'time' mode (default: 4.0)")
    parser.add_argument("--min-dur", type=float, default=3.0,
                       help="Minimum clip duration in seconds (default: 3.0)")
    parser.add_argument("--max-dur", type=float, default=5.0,
                       help="Maximum clip duration in seconds (default: 5.0)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.video):
        print(f"Error: Video file not found: {args.video}")
        return
    
    splitter = VideoSceneSplitter()
    
    print(f"Processing video: {args.video}")
    print(f"Mode: {args.mode}")
    
    if args.mode == "scene":
        print(f"Detecting scenes with threshold {args.threshold}...")
        scenes = splitter.detect_scenes_pyscenedetect(args.video, args.threshold)
        print(f"Found {len(scenes)} scenes")
        
        print(f"Splitting into {args.min_dur}-{args.max_dur} second clips...")
        output_paths = splitter.split_by_scenes(
            args.video, args.output, scenes, args.min_dur, args.max_dur
        )
    else:
        print(f"Splitting into {args.interval} second clips...")
        output_paths = splitter.split_by_time_interval(
            args.video, args.output, args.interval
        )
    
    print(f"\nSuccessfully created {len(output_paths)} clips:")
    for path in output_paths:
        print(f"  - {path}")


if __name__ == "__main__":
    main()
