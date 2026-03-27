"""
Video Scene Detection and Splitting Module
Supports PySceneDetect and manual time-based splitting
"""
import os
from typing import List, Tuple
import cv2
from scenedetect import SceneManager, open_video, ContentDetector
from moviepy import VideoFileClip


class VideoSceneSplitter:
    """Video scene detection and splitting"""

    def __init__(self):
        pass

    def detect_scenes_pyscenedetect(self, video_path: str, threshold: float = 27.0) -> List[Tuple[float, float]]:
        """
        Detect scenes using PySceneDetect

        Args:
            video_path: Path to video file
            threshold: Content detection threshold (default 27.0 works well for most content

        Returns:
            List of (start_time, end_time) tuples in seconds
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        video = open_video(video_path)
        scene_manager = SceneManager()
        scene_manager.add_detector(ContentDetector(threshold=threshold))
        scene_manager.detect_scenes(video)
        scene_list = scene_manager.get_scene_list()

        scenes = []
        for i, scene in enumerate(scene_list):
            start_time = scene[0].get_seconds()
            end_time = scene[1].get_seconds()
            scenes.append((start_time, end_time))

        return scenes

    def split_by_scenes(self, video_path: str, output_dir: str, scenes: List[Tuple[float, float]], 
                       min_duration: float = 3.0, max_duration: float = 5.0) -> List[str]:
        """
        Split video into scenes and merge/split to target duration

        Args:
            video_path: Input video path
            output_dir: Output directory for clips
            scenes: List of (start, end) scene tuples
            min_duration: Minimum clip duration in seconds
            max_duration: Maximum clip duration in seconds

        Returns:
            List of output clip paths
        """
        os.makedirs(output_dir, exist_ok=True)
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        output_paths = []

        try:
            clip = VideoFileClip(video_path)
            clip_index = 0

            for start_time, end_time in scenes:
                scene_duration = end_time - start_time

                if scene_duration < min_duration:
                    continue

                if scene_duration <= max_duration:
                    output_path = os.path.join(output_dir, f"{video_name}_scene_{clip_index:03d}.mp4")
                    subclip = clip.subclipped(start_time, end_time)
                    subclip.write_videofile(output_path, codec='libx264', audio_codec='aac')
                    output_paths.append(output_path)
                    clip_index += 1
                else:
                    num_splits = int(scene_duration / max_duration) + 1
                    split_duration = scene_duration / num_splits

                    for i in range(num_splits):
                        split_start = start_time + i * split_duration
                        split_end = min(start_time + (i + 1) * split_duration, end_time)
                        output_path = os.path.join(output_dir, f"{video_name}_scene_{clip_index:03d}_split_{i:02d}.mp4")
                        subclip = clip.subclipped(split_start, split_end)
                        subclip.write_videofile(output_path, codec='libx264', audio_codec='aac')
                        output_paths.append(output_path)
                    clip_index += 1

            clip.close()
            return output_paths

        except Exception as e:
            raise RuntimeError(f"Error splitting video: {str(e)}")

    def split_by_time_interval(self, video_path: str, output_dir: str, 
                                interval: float = 4.0) -> List[str]:
        """
        Split video into fixed time intervals

        Args:
            video_path: Input video path
            output_dir: Output directory for clips
            interval: Interval duration in seconds

        Returns:
            List of output clip paths
        """
        os.makedirs(output_dir, exist_ok=True)
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        output_paths = []

        try:
            clip = VideoFileClip(video_path)
            duration = clip.duration
            num_clips = int(duration / interval) + 1

            for i in range(num_clips):
                start_time = i * interval
                end_time = min((i + 1) * interval, duration)

                if end_time - start_time < 1.0:
                    continue

                output_path = os.path.join(output_dir, f"{video_name}_clip_{i:03d}.mp4")
                subclip = clip.subclipped(start_time, end_time)
                subclip.write_videofile(output_path, codec='libx264', audio_codec='aac')
                output_paths.append(output_path)

            clip.close()
            return output_paths

        except Exception as e:
            raise RuntimeError(f"Error splitting video by time: {str(e)}")

    def get_video_duration(self, video_path: str) -> float:
        """Get video duration in seconds"""
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps
        cap.release()
        return duration
