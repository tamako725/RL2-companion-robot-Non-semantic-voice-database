"""
Video Processing Module
"""
import cv2
import numpy as np
from PIL import Image
import base64
from io import BytesIO
from typing import List, Tuple
import os

class VideoProcessor:
    def __init__(self, max_frames: int = 30, frame_interval: float = 0.5):
        self.max_frames = max_frames
        self.frame_interval = frame_interval
    
    def extract_frames(self, video_path: str) -> List[Tuple[np.ndarray, float]]:
        """
        Extract key frames from a video

        Args:
            video_path: Path to the video file

        Returns:
            List of (frame, timestamp) tuples
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Unable to open video file: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps

        # Determine sampling interval
        if duration <= 15:
            frame_step = max(1, int(fps * self.frame_interval))
        else:
            frame_step = max(1, total_frames // self.max_frames)
        
        frames = []
        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % frame_step == 0:
                timestamp = frame_count / fps
                frames.append((frame, timestamp))
                if len(frames) >= self.max_frames:
                    break
            
            frame_count += 1
        
        cap.release()

        if not frames:
            raise ValueError("No frames could be extracted from the video")
        
        return frames
    
    def frame_to_base64(self, frame: np.ndarray, quality: int = 85) -> str:
        """
        Convert a frame to base64-encoded JPEG

        Args:
            frame: OpenCV image frame (BGR format)
            quality: JPEG compression quality

        Returns:
            Base64-encoded image string with data URI prefix
        """
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)

        buffer = BytesIO()
        pil_image.save(buffer, format='JPEG', quality=quality)
        img_str = base64.b64encode(buffer.getvalue()).decode()

        return f"data:image/jpeg;base64,{img_str}"
    
    def resize_frame(self, frame: np.ndarray, max_size: int = 1024) -> np.ndarray:
        """
        Resize frame to keep longest side under max_size

        Args:
            frame: Original frame
            max_size: Maximum length of the longest side

        Returns:
            Resized frame
        """
        height, width = frame.shape[:2]

        if max(height, width) <= max_size:
            return frame

        if height > width:
            new_height = max_size
            new_width = int(width * max_size / height)
        else:
            new_width = max_size
            new_height = int(height * max_size / width)
        
        return cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)
    
    def process_video(self, video_path: str) -> List[dict]:
        """
        Process video and return structured frame data

        Args:
            video_path: Path to video file

        Returns:
            List of dictionaries containing frame metadata and image
        """
        frames_data = self.extract_frames(video_path)

        processed_frames = []
        for i, (frame, timestamp) in enumerate(frames_data):
            resized_frame = self.resize_frame(frame)
            base64_image = self.frame_to_base64(resized_frame)

            processed_frames.append({
                'frame_number': i + 1,
                'timestamp': f"{int(timestamp // 60):02d}:{int(timestamp % 60):02d}",
                'timestamp_seconds': timestamp,
                'image_data': base64_image
            })

        return processed_frames
