# main.py
import cv2
from stream_manager import VideoStreamManager
from detector import Detector
from tracker import AdvancedCrowdTracker
from analytics_manager import CrowdAnalytics  
from ui_manager import UIManager
import config

def main():
    target_classes = ["person", "cell phone", "suitcase", "backpack", "knife", "gun"]

    # 1. Selectarea dinamică a sursei video (Cameră live sau fișier MP4)
    media_source = config.CAMERA_INDEX if getattr(config, "USE_CAMERA", False) else config.VIDEO_PATH

    # 2. Inițializarea modulelor cu setările din profilul activat
    stream = VideoStreamManager(video_path=media_source, frame_skip=config.FRAME_SKIP)
    
    detector = Detector(
        model_path=config.MODEL_PATH, 
        conf=config.CONF_THRESHOLD, 
        imgsz=config.IMG_SIZE, 
        target_classes=target_classes
    )
    
    tracker = AdvancedCrowdTracker(
        max_disappeared=15, 
        pixel_scale=0.012, 
        frame_shape=(stream.height, stream.width)
    )
    
    analytics = CrowdAnalytics(sprint_threshold=3.5, alignment_threshold=0.45, loitering_time=15.0)
    ui = UIManager("CrowdGuard AI - Strategic Telemetry Stream", config.WINDOW_WIDTH, config.WINDOW_HEIGHT)

    last_detections = []
    fps = 0
    
    # Structural state registers
    raw_metrics = {
        "raw_person_count": 0, "smoothed_person_count": 0, "smoothed_phone_count": 0,
        "weapons_detected": [], "raw_bag_boxes": [], "tracked_objects": {},
        "tracked_speeds": {}, "tracked_vectors": {}, "track_durations": {}
    }
    
    analyzed_metrics = {
        "person_count": 0, "phone_count": 0, "suspicious_loiterers": 0,
        "anomaly_detected": False, "anomaly_type": "", "crowdness_score": 0, "vector_data": {}
    }
    
    # Latching register for eye-strain reduction (0.5 second text update)
    displayed_metrics = analyzed_metrics.copy()
    frame_counter = 0

    # 3. Bucla Principală a Pipeline-ului Video
    while True:
        frame, is_inference_frame = stream.read_next_frame()

        if is_inference_frame:
            result, fps = detector.infer(frame)
            last_detections = detector.parse(result)
            
            # Pasul A: Trackerul extrage coordonatele brute
            raw_metrics = tracker.update(last_detections)
            
            # Pasul B: Filtrarea anomaliilor (rulează pe fiecare cadru)
            analyzed_metrics = analytics.process_heuristics(raw_metrics)
            
            # Pasul C: Throttling la 15 cadre pentru textul din HUD
            frame_counter += 1
            if frame_counter % config.FRAME_SKIP == 0:  # Ajustat dinamic după FRAME_SKIP-ul din profil
                displayed_metrics.update({
                    "person_count": analyzed_metrics["person_count"],
                    "phone_count": analyzed_metrics["phone_count"],
                    "suspicious_loiterers": analyzed_metrics["suspicious_loiterers"],
                    "anomaly_detected": analyzed_metrics["anomaly_detected"],
                    "anomaly_type": analyzed_metrics["anomaly_type"]
                })
                frame_counter = 0

        # 4. Randarea straturilor grafice (HUD lent + Metrică rapidă)
        frame = ui.draw_hud(frame, displayed_metrics)
        frame = ui.draw_detections(frame, last_detections, raw_metrics)
        frame = ui.draw_security_metrics(frame, analyzed_metrics, last_detections, raw_metrics)
        
        ui.show(frame, fps)

        if cv2.waitKey(1) & 0xFF == 27: # Ieșire curată pe tasta ESC
            break

    stream.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()