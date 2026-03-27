#!/usr/bin/env python3
"""
Complete Video Preprocessing Pipeline
Combines video splitting, audio separation, and frame extraction
"""
import os
import sys
import argparse
import json
from datetime import datetime

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.video_splitter import VideoSceneSplitter
from src.audio_separator import AudioSeparator
from src.video_processor import VideoProcessor


def main():
    parser = argparse.ArgumentParser(description="Complete Video Preprocessing Pipeline")
    parser.add_argument("--video", "-v", type=str, required=True, help="Path to input video file")
    parser.add_argument("--output", "-o", type=str, default="preprocessing_output", 
                       help="Base output directory")
    parser.add_argument("--split-mode", type=str, choices=["scene", "time", "none"], default="scene",
                       help="Video splitting mode (default: scene)")
    parser.add_argument("--split-interval", type=float, default=4.0,
                       help="Time interval for time-based splitting (seconds)")
    parser.add_argument("--scene-threshold", type=float, default=27.0,
                       help="Scene detection threshold")
    parser.add_argument("--min-clip-dur", type=float, default=3.0,
                       help="Minimum clip duration (seconds)")
    parser.add_argument("--max-clip-dur", type=float, default=5.0,
                       help="Maximum clip duration (seconds)")
    parser.add_argument("--separate-audio", action="store_true", default=True,
                       help="Enable audio separation")
    parser.add_argument("--audio-model", type=str, default="htdemucs",
                       help="Demucs model for audio separation")
    parser.add_argument("--use-ffmpeg-audio", action="store_true",
                       help="Use FFmpeg instead of Demucs for audio")
    parser.add_argument("--extract-frames", action="store_true", default=True,
                       help="Extract frames from video")
    parser.add_argument("--frame-interval", type=float, default=1.0,
                       help="Frame extraction interval (seconds)")
    parser.add_argument("--max-frames", type=int, default=30,
                       help="Maximum number of frames to extract")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.video):
        print(f"Error: Video file not found: {args.video}")
        return
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_name = os.path.splitext(os.path.basename(args.video))[0]
    base_output = os.path.join(args.output, f"{video_name}_{timestamp}")
    
    os.makedirs(base_output, exist_ok=True)
    
    manifest = {
        "input_video": args.video,
        "timestamp": timestamp,
        "steps": {},
        "outputs": {}
    }
    
    print("=" * 60)
    print("VIDEO PREPROCESSING PIPELINE")
    print("=" * 60)
    print(f"Input: {args.video}")
    print(f"Output: {base_output}")
    print()
    
    try:
        if args.split_mode != "none":
            print("[Step 1] Splitting video...")
            splitter = VideoSceneSplitter()
            clips_dir = os.path.join(base_output, "video_clips")
            
            if args.split_mode == "scene":
                scenes = splitter.detect_scenes_pyscenedetect(args.video, args.scene_threshold)
                clips = splitter.split_by_scenes(
                    args.video, clips_dir, scenes, 
                    args.min_clip_dur, args.max_clip_dur
                )
            else:
                clips = splitter.split_by_time_interval(
                    args.video, clips_dir, args.split_interval
                )
            
            manifest["steps"]["video_splitting"] = {
                "mode": args.split_mode,
                "num_clips": len(clips)
            }
            manifest["outputs"]["video_clips"] = clips
            print(f"  Created {len(clips)} clips")
        
        if args.separate_audio:
            print("\n[Step 2] Processing audio for clips...")
            separator = AudioSeparator(model=args.audio_model)
            audio_dir = os.path.join(base_output, "audio")
            
            # Process audio for each clip
            if args.split_mode != "none" and 'clips' in locals():
                print(f"  Extracting and separating audio for {len(clips)} clips...")
                audio_results = separator.process_clips_audio(
                    clips, audio_dir,
                    use_demucs=not args.use_ffmpeg_audio
                )
                
                manifest["steps"]["audio_separation"] = {
                    "model": args.audio_model if not args.use_ffmpeg_audio else "ffmpeg",
                    "num_clips_processed": len(audio_results)
                }
                manifest["outputs"]["audio"] = audio_results
                print(f"  Audio processing complete for {len(audio_results)} clips")
            else:
                # Fallback: process original video audio
                print("  Processing original video audio...")
                result = separator.process_video(
                    args.video, audio_dir,
                    use_demucs=not args.use_ffmpeg_audio
                )
                
                manifest["steps"]["audio_separation"] = {
                    "model": args.audio_model if not args.use_ffmpeg_audio else "ffmpeg"
                }
                manifest["outputs"]["audio"] = result
                print("  Audio separation complete")
        
        if args.extract_frames:
            print("\n[Step 3] Extracting frames...")
            processor = VideoProcessor(
                max_frames=args.max_frames,
                frame_interval=args.frame_interval
            )
            frames_dir = os.path.join(base_output, "frames")
            os.makedirs(frames_dir, exist_ok=True)
            
            frames_data = processor.process_video(args.video)
            
            frame_files = []
            for frame in frames_data:
                import base64
                from PIL import Image
                from io import BytesIO
                
                img_data = frame['image_data'].split(',')[1]
                img = Image.open(BytesIO(base64.b64decode(img_data)))
                frame_file = os.path.join(frames_dir, f"frame_{frame['frame_number']:03d}.jpg")
                img.save(frame_file)
                frame_files.append(frame_file)
            
            manifest["steps"]["frame_extraction"] = {
                "num_frames": len(frames_data),
                "interval": args.frame_interval
            }
            manifest["outputs"]["frames"] = frame_files
            print(f"  Extracted {len(frames_data)} frames")
        
        manifest_path = os.path.join(base_output, "manifest.json")
        with open(manifest_path, 'w', encoding='utf-8') as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        
        print("\n" + "=" * 60)
        print("PREPROCESSING COMPLETE!")
        print("=" * 60)
        print(f"Output directory: {base_output}")
        print(f"Manifest: {manifest_path}")
        
    except Exception as e:
        print(f"\nError: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
