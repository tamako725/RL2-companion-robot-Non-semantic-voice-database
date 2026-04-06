#!/usr/bin/env python3
"""
Minion Video Analysis Pipeline
Based on main.py architecture, using existing modules
"""
import os
import sys
import argparse
from typing import List, Optional, Dict
from tqdm import tqdm

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from config import ConfigManager
from video_processor import VideoProcessor
from vlm_inference import VLMInferenceManager
from minion_report_generator import MinionReportGenerator
from video_splitter import VideoSceneSplitter
from audio_separator import AudioSeparator


class MinionAnalysisPipeline:
    """Minion video analysis pipeline using main.py architecture"""

    def __init__(self, config_dir: str = "prompts", output_dir: str = "reports"):
        self.config_manager = ConfigManager(config_dir, config_type="minion")
        self.video_processor = VideoProcessor(
            max_frames=self.config_manager.inference_config.max_frames_per_video,
            frame_interval=self.config_manager.inference_config.frame_interval
        )
        self.vlm_manager = VLMInferenceManager(self.config_manager.inference_config)
        self.report_generator = MinionReportGenerator(output_dir)
        self.video_splitter = VideoSceneSplitter()
        self.audio_separator = AudioSeparator()

    def process_single_video(
        self,
        video_path: str,
        clip_id: str,
        context: str = "",
        save_reports: bool = True
    ) -> dict:
        """
        Process a single video file

        Args:
            video_path: Path to the video file
            clip_id: Clip identifier
            context: Context information for the video
            save_reports: Whether to save reports to file

        Returns:
            Result dictionary
        """
        print(f"\nProcessing video: {video_path}")
        print(f"Clip ID: {clip_id}")
        try:
            print("Extracting frames...")
            frames_data = self.video_processor.process_video(video_path)
            print(f"{len(frames_data)} frames extracted.")

            print("Preparing Minion analysis prompts...")
            system_prompt = self.config_manager.get_system_prompt()
            user_prompt_template = self.config_manager.get_user_prompt()
            user_prompt = user_prompt_template.format(context=context if context else "无前置剧情")
            images = [frame['image_data'] for frame in frames_data]

            print(f"Running inference with {self.config_manager.inference_config.mode}...")
            vlm_output = self.vlm_manager.infer(system_prompt, user_prompt, images)

            print("Generating analysis report...")
            if frames_data:
                duration_seconds = frames_data[-1]['timestamp_seconds']
                duration_str = f"{int(duration_seconds // 60):02d}:{int(duration_seconds % 60):02d}"
            else:
                duration_str = "unknown"

            report = self.report_generator.generate_report(
                video_path, vlm_output, duration_str, self.vlm_manager.inference_engine
            )

            result = {
                "clip_id": clip_id,
                "video_path": video_path,
                "success": True,
                "report": report,
                "saved_files": []
            }

            if save_reports:
                json_path = self.report_generator.save_report_json(
                    report, filename=f"{clip_id}_analysis.json"
                )
                result["saved_files"].append(json_path)
                print(f"JSON report saved: {json_path}")

                md_path = self.report_generator.save_report_markdown(
                    report, filename=f"{clip_id}_analysis.md"
                )
                result["saved_files"].append(md_path)
                print(f"Markdown report saved: {md_path}")

            self.report_generator.print_summary(report)

            return result

        except Exception as e:
            error_msg = f"Error processing video: {str(e)}"
            print(f"Error: {error_msg}")
            return {
                "clip_id": clip_id,
                "video_path": video_path,
                "success": False,
                "error": error_msg,
                "saved_files": []
            }

    def process_multiple_videos(
        self,
        video_paths: List[str],
        clip_ids: Optional[List[str]] = None,
        contexts: Optional[List[str]] = None,
        save_reports: bool = True
    ) -> List[dict]:
        """
        Batch process multiple video files

        Args:
            video_paths: List of video file paths
            clip_ids: List of clip identifiers (optional)
            contexts: List of context strings (optional)
            save_reports: Whether to save reports to files

        Returns:
            List of result dictionaries
        """
        results = []

        if clip_ids is None:
            clip_ids = [f"clip_{i:03d}" for i in range(len(video_paths))]
        if contexts is None:
            contexts = [""] * len(video_paths)

        print(f"Starting batch processing for {len(video_paths)} video files...")

        for video_path, clip_id, context in tqdm(
            zip(video_paths, clip_ids, contexts),
            total=len(video_paths),
            desc="Processing videos"
        ):
            result = self.process_single_video(video_path, clip_id, context, save_reports)
            results.append(result)

        successful = sum(1 for r in results if r["success"])
        failed = len(results) - successful

        print(f"\n{'='*60}")
        print("Batch processing completed!")
        print(f"Successful: {successful}/{len(results)}")
        if failed > 0:
            print(f"Failed: {failed} video(s)")
            print("Failed files:")
            for result in results:
                if not result["success"]:
                    print(f"  - {result['video_path']}: {result['error']}")
        print(f"{'='*60}")

        return results

    def process_full_video(
        self,
        video_path: str,
        output_base: str = "minion_processing",
        split_mode: str = "scene",
        scene_threshold: float = 27.0,
        time_interval: float = 4.0,
        min_duration: float = 3.0,
        max_duration: float = 5.0,
        save_reports: bool = True
    ) -> dict:
        """
        Full pipeline: split video, extract audio, analyze each clip

        Args:
            video_path: Path to input video file
            output_base: Base output directory
            split_mode: Splitting mode ('scene' or 'time')
            scene_threshold: Scene detection threshold
            time_interval: Time interval for 'time' mode
            min_duration: Minimum clip duration
            max_duration: Maximum clip duration
            save_reports: Whether to save reports

        Returns:
            Result dictionary with all processing details
        """
        print(f"\n{'='*70}")
        print(f"Processing full video: {video_path}")
        print(f"{'='*70}")

        try:
            # Step 1: Split video
            print("Step 1: Splitting video...")
            clips_dir = os.path.join(output_base, "video_clips")
            
            if split_mode == "scene":
                print(f"Detecting scenes with threshold {scene_threshold}...")
                scenes = self.video_splitter.detect_scenes_pyscenedetect(video_path, scene_threshold)
                print(f"Found {len(scenes)} scenes")
                
                print(f"Splitting into {min_duration}-{max_duration} second clips...")
                clip_paths = self.video_splitter.split_by_scenes(
                    video_path, clips_dir, scenes, min_duration, max_duration
                )
            else:
                print(f"Splitting into {time_interval} second clips...")
                clip_paths = self.video_splitter.split_by_time_interval(
                    video_path, clips_dir, time_interval
                )
            
            print(f"Created {len(clip_paths)} clips")

            if not clip_paths:
                return {
                    "video_path": video_path,
                    "success": False,
                    "error": "No clips created",
                    "clips": []
                }

            # Step 2: Extract and separate audio
            print("\nStep 2: Extracting and separating audio...")
            audio_dir = os.path.join(output_base, "audio")
            audio_results = self.audio_separator.process_clips_audio(clip_paths, audio_dir)

            # Step 3: Analyze each clip
            print("\nStep 3: Analyzing clips...")
            clip_results = []
            
            for i, clip_path in enumerate(tqdm(clip_paths, desc="Analyzing clips")):
                clip_id = f"minion_clip_{i:03d}"
                # Extract context from previous clip's analysis
                context = "" if i == 0 else self._extract_context(clip_results[-1])
                
                result = self.process_single_video(clip_path, clip_id, context, save_reports)
                result["audio_info"] = audio_results.get(clip_path, {})
                clip_results.append(result)

            # Step 4: Generate summary report
            print("\nStep 4: Generating summary report...")
            summary_report = self._generate_summary_report(video_path, clip_results)
            
            if save_reports:
                summary_path = os.path.join(self.report_generator.output_dir, "minion_summary.md")
                with open(summary_path, 'w', encoding='utf-8') as f:
                    f.write(summary_report)
                print(f"Summary report saved: {summary_path}")

            return {
                "video_path": video_path,
                "success": True,
                "total_clips": len(clip_paths),
                "successful_clips": sum(1 for r in clip_results if r["success"]),
                "clips": clip_results,
                "summary_report": summary_report
            }

        except Exception as e:
            error_msg = f"Error in full processing: {str(e)}"
            print(f"Error: {error_msg}")
            return {
                "video_path": video_path,
                "success": False,
                "error": error_msg
            }

    def _extract_context(self, previous_result: dict) -> str:
        """Extract context from previous clip's analysis"""
        if not previous_result or not previous_result.get("success"):
            return ""
        
        report = previous_result.get("report")
        if not report:
            return ""
        
        action = getattr(report, "action", "")
        emotions = getattr(report, "emotions", [])
        
        if emotions:
            emotion_labels = [e.get("label", "") for e in emotions if e.get("score", 0) > 0.5]
            emotion_str = ", ".join(emotion_labels)
            return f"Previous: {action}. Emotions: {emotion_str}"
        return action

    def _generate_summary_report(self, video_path: str, clip_results: List[dict]) -> str:
        """Generate summary report for all clips"""
        video_name = os.path.basename(video_path)
        total_clips = len(clip_results)
        successful_clips = sum(1 for r in clip_results if r["success"])
        
        report = f"# Minion Video Analysis Summary\n\n"
        report += f"**Video:** {video_name}\n"
        report += f"**Total Clips:** {total_clips}\n"
        report += f"**Successful Analyses:** {successful_clips}\n\n"
        
        report += "## Clip-by-Clip Analysis\n\n"
        
        for i, result in enumerate(clip_results, 1):
            report += f"### Clip {i}: {result.get('clip_id', f'clip_{i}')}\n"
            report += f"**Path:** {result.get('video_path', 'N/A')}\n"
            
            if result.get("success"):
                report_obj = result.get("report")
                if report_obj:
                    report += f"**Action:** {getattr(report_obj, 'action', 'N/A')}\n"
                    
                    emotions = getattr(report_obj, 'emotions', [])
                    if emotions:
                        emotion_str = ", ".join([f"{e.get('label')} ({e.get('score', 0):.2f})" for e in emotions])
                        report += f"**Emotions:** {emotion_str}\n"
                    
                    report += f"**Intent:** {getattr(report_obj, 'intent', 'N/A')}\n"
                    report += f"**Audio:** {getattr(report_obj, 'audio', 'N/A')}\n"
                else:
                    report += "**Error:** No report generated\n"
            else:
                report += f"**Error:** {result.get('error', 'Unknown error')}\n"
            
            report += "\n"
        
        return report


def find_video_files(directory: str) -> List[str]:
    """Find all video files in a directory"""
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']
    video_files = [
        os.path.join(directory, filename)
        for filename in os.listdir(directory)
        if any(filename.lower().endswith(ext) for ext in video_extensions)
    ]
    return sorted(video_files)


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Minion Video Analysis Tool")
    parser.add_argument("--video", "-v", type=str, help="Path to a single video file")
    parser.add_argument("--directory", "-d", type=str, help="Directory containing video files")
    parser.add_argument("--clip-id", "-i", type=str, help="Clip identifier for single video")
    parser.add_argument("--context", "-c", type=str, default="", help="Context for the video")
    parser.add_argument("--config-dir", type=str, default="prompts", help="Path to config directory")
    parser.add_argument("--output", "-o", type=str, default="reports", help="Output report directory")
    parser.add_argument("--no-save", action="store_true", help="Do not save reports, display only")
    
    # Full processing options
    parser.add_argument("--full", action="store_true", help="Run full pipeline: split, extract audio, analyze")
    parser.add_argument("--split-mode", type=str, choices=["scene", "time"], default="scene",
                       help="Splitting mode for full pipeline")
    parser.add_argument("--scene-threshold", type=float, default=27.0,
                       help="Scene detection threshold")
    parser.add_argument("--time-interval", type=float, default=4.0,
                       help="Time interval for time-based splitting")
    parser.add_argument("--min-duration", type=float, default=3.0,
                       help="Minimum clip duration in seconds")
    parser.add_argument("--max-duration", type=float, default=5.0,
                       help="Maximum clip duration in seconds")
    parser.add_argument("--output-base", type=str, default="minion_processing",
                       help="Base output directory for full pipeline")

    args = parser.parse_args()

    if not args.video and not args.directory:
        print("Error: Please specify a video file or directory to process.")
        parser.print_help()
        return

    try:
        pipeline = MinionAnalysisPipeline(args.config_dir, args.output)
    except Exception as e:
        print(f"Initialization failed: {e}")
        return

    save_reports = not args.no_save

    if args.video:
        if not os.path.exists(args.video):
            print(f"Error: Video file not found: {args.video}")
            return
        
        if args.full:
            # Run full pipeline
            result = pipeline.process_full_video(
                args.video,
                output_base=args.output_base,
                split_mode=args.split_mode,
                scene_threshold=args.scene_threshold,
                time_interval=args.time_interval,
                min_duration=args.min_duration,
                max_duration=args.max_duration,
                save_reports=save_reports
            )
            
            if result["success"]:
                print(f"\n{'='*70}")
                print("Full processing completed successfully!")
                print(f"Total clips: {result['total_clips']}")
                print(f"Successful analyses: {result['successful_clips']}")
                print(f"{'='*70}")
            else:
                print(f"\nError: {result['error']}")
        else:
            # Process single video
            clip_id = args.clip_id or os.path.splitext(os.path.basename(args.video))[0]
            pipeline.process_single_video(args.video, clip_id, args.context, save_reports)

    elif args.directory:
        if not os.path.exists(args.directory):
            print(f"Error: Directory not found: {args.directory}")
            return

        video_files = find_video_files(args.directory)

        if not video_files:
            print(f"Error: No video files found in directory {args.directory}")
            return

        print(f"Found {len(video_files)} video file(s).")
        pipeline.process_multiple_videos(video_files, save_reports=save_reports)


if __name__ == "__main__":
    main()
