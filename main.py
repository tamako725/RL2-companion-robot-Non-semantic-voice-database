"""
Video Event Annotation Main Program
"""
import os
import sys
import argparse
from typing import List
from tqdm import tqdm

# Add src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from config import ConfigManager
from video_processor import VideoProcessor
from vlm_inference import VLMInferenceManager
from report_generator import ReportGenerator

class VideoAnnotationPipeline:
    """Main pipeline for video event annotation"""

    def __init__(self, config_dir: str = "prompts", output_dir: str = "reports"):
        self.config_manager = ConfigManager(config_dir)
        self.video_processor = VideoProcessor(
            max_frames=self.config_manager.inference_config.max_frames_per_video,
            frame_interval=self.config_manager.inference_config.frame_interval
        )
        self.vlm_manager = VLMInferenceManager(self.config_manager.inference_config)
        self.report_generator = ReportGenerator(output_dir)

    def process_single_video(self, video_path: str, save_reports: bool = True) -> dict:
        """
        Process a single video file

        Args:
            video_path: Path to the video file
            save_reports: Whether to save reports to file

        Returns:
            Result dictionary
        """
        print(f"\nProcessing video: {video_path}")
        try:
            # Step 1: Extract frames
            print("Extracting frames...")
            frames_data = self.video_processor.process_video(video_path)
            print(f"{len(frames_data)} frames extracted.")

            # Step 2: Prepare prompts and images
            print("Preparing OHAIRE-V3 behavior coding prompts...")
            system_prompt = self.config_manager.get_system_prompt()
            user_prompt = self.config_manager.get_user_prompt()
            images = [frame['image_data'] for frame in frames_data]

            # Step 3: Run VLM inference
            print(f"Running inference with {self.config_manager.inference_config.mode}...")
            vlm_output = self.vlm_manager.infer(system_prompt, user_prompt, images)

            # Step 4: Generate report
            print("Generating behavior coding report...")
            if frames_data:
                duration_seconds = frames_data[-1]['timestamp_seconds']
                duration_str = f"{int(duration_seconds // 60):02d}:{int(duration_seconds % 60):02d}"
            else:
                duration_str = "unknown"

            report = self.report_generator.generate_report(
                video_path, vlm_output, duration_str, self.vlm_manager.inference_engine
            )

            result = {
                "video_path": video_path,
                "success": True,
                "report": report,
                "saved_files": []
            }

            # Step 5: Save reports
            if save_reports:
                json_path = self.report_generator.save_report_json(report)
                result["saved_files"].append(json_path)
                print(f"JSON report saved: {json_path}")

                md_path = self.report_generator.save_report_markdown(report)
                result["saved_files"].append(md_path)
                print(f"Markdown report saved: {md_path}")

            # Print report summary
            self.report_generator.print_summary(report)

            return result

        except Exception as e:
            error_msg = f"Error processing video: {str(e)}"
            print(f"Error: {error_msg}")
            return {
                "video_path": video_path,
                "success": False,
                "error": error_msg,
                "saved_files": []
            }

    def process_multiple_videos(self, video_paths: List[str], save_reports: bool = True) -> List[dict]:
        """
        Batch process multiple video files

        Args:
            video_paths: List of video file paths
            save_reports: Whether to save reports to files

        Returns:
            List of result dictionaries
        """
        results = []

        print(f"Starting batch processing for {len(video_paths)} video files...")

        for video_path in tqdm(video_paths, desc="Processing videos"):
            result = self.process_single_video(video_path, save_reports)
            results.append(result)

        # Print summary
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

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Video Event Annotation Tool")
    parser.add_argument("--video", "-v", type=str, help="Path to a single video file")
    parser.add_argument("--directory", "-d", type=str, help="Directory containing video files")
    parser.add_argument("--config", "-c", type=str, default="prompts", help="Path to config directory")
    parser.add_argument("--output", "-o", type=str, default="reports", help="Output report directory")
    parser.add_argument("--no-save", action="store_true", help="Do not save reports, display only")

    args = parser.parse_args()

    # Validate input arguments
    if not args.video and not args.directory:
        print("Error: Please specify a video file or directory to process.")
        parser.print_help()
        return

    try:
        pipeline = VideoAnnotationPipeline(args.config, args.output)
    except Exception as e:
        print(f"Initialization failed: {e}")
        return

    save_reports = not args.no_save

    if args.video:
        if not os.path.exists(args.video):
            print(f"Error: Video file not found: {args.video}")
            return
        pipeline.process_single_video(args.video, save_reports)

    elif args.directory:
        if not os.path.exists(args.directory):
            print(f"Error: Directory not found: {args.directory}")
            return

        video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']
        video_files = [
            os.path.join(args.directory, filename)
            for filename in os.listdir(args.directory)
            if any(filename.lower().endswith(ext) for ext in video_extensions)
        ]

        if not video_files:
            print(f"Error: No video files found in directory {args.directory}")
            return

        print(f"Found {len(video_files)} video file(s).")
        pipeline.process_multiple_videos(video_files, save_reports)

if __name__ == "__main__":
    main()
