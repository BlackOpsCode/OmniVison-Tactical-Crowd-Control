# stream_manager.py
import cv2

class VideoStreamManager:
    def __init__(self, video_path, frame_skip=1):
        """
        Initializes the video file reader and extracts video dimensions.
        """
        self.cap = cv2.VideoCapture(video_path)
        self.frame_skip = frame_skip
        self.frame_id = 0
        
        if not self.cap.isOpened():
            raise FileNotFoundError(f"[ERROR] Could not open video file stream at: {video_path}")
            
        # Extract native properties to dynamically scale matrices down the pipeline
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def read_next_frame(self):
        """
        Reads the next frame, increments the frame counter, evaluates frame-skipping,
        and seamlessly loops the video file back to the start if it reaches the end.
        
        Returns:
            frame (numpy.ndarray): The current video frame image matrix.
            is_inference_frame (bool): True if this frame hits the FRAME_SKIP interval.
        """
        while True:
            ret, frame = self.cap.read()
            if not ret:
                # Video ended -> Reset target playhead back to frame 0 seamlessly
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
                
            self.frame_id += 1
            
            # Determine if this specific frame index requires AI model processing
            is_inference_frame = (self.frame_id % self.frame_skip == 0)
            
            return frame, is_inference_frame

    def release(self):
        """
        Closes the video capture pointer and frees up hardware/OS memory.
        """
        self.cap.release()