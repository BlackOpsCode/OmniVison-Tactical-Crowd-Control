# ui_manager.py
import cv2
import numpy as np

class UIManager:
    def __init__(self, window_name, width, height):
        self.window_name = window_name
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, width, height)

    def _draw_text_with_shadow(self, frame, text, position, font, scale, color, thickness=1):
        """Renders anti-aliased text overlay with drop shadow for clarity."""
        cv2.putText(frame, text, position, font, scale, (10, 10, 10), thickness + 1, cv2.LINE_AA)
        cv2.putText(frame, text, position, font, scale, color, thickness, cv2.LINE_AA)

    def draw_hud(self, frame, metrics):
        """Draws telemetry panel box on top-left."""
        h, w, _ = frame.shape
        
        cv2.rectangle(frame, (20, 20), (450, 200), (15, 15, 15), -1)
        cv2.rectangle(frame, (20, 20), (450, 200), (120, 120, 120), 2)
        
        if metrics["anomaly_detected"]:
            cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 255), 12) # Warning border flash

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale_title = 0.65
        scale_body = 0.55

        self._draw_text_with_shadow(frame, "=== CROWDGUARD TELEMETRY ===", (40, 55), font, scale_title, (255, 255, 255), 1)
        self._draw_text_with_shadow(frame, f"Active Pedestrians: {metrics['person_count']}", (40, 95), font, scale_body, (0, 255, 0), 1)
        self._draw_text_with_shadow(frame, f"Distracted (On Phone): {metrics['phone_count']}", (40, 130), font, scale_body, (0, 255, 255), 1)
        self._draw_text_with_shadow(frame, f"Suspicious Loiterers: {metrics['suspicious_loiterers']}", (40, 160), font, scale_body, (0, 165, 255), 1)
        
        if metrics["anomaly_detected"]:
            status_text = f"STATUS: {metrics['anomaly_type']}"
            status_color = (0, 0, 255)
        else:
            status_text = "STATUS: SYSTEM SECURED"
            status_color = (0, 255, 0)
            
        self._draw_text_with_shadow(frame, status_text, (40, 190), font, scale_body, status_color, 1)
        return frame

    def draw_detections(self, frame, detections, raw_metrics):
        """Renders targeted element tracking boxes and ID bounding locks."""
        tracked_objects = raw_metrics["tracked_objects"]
        tracked_speeds = raw_metrics["tracked_speeds"]

        for d in detections:
            x1, y1, x2, y2 = d["bbox"]
            label = d["label"]
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

            if label == "person":
                object_id = "N/A"
                speed = 0.0
                
                for obj_id, centroid in tracked_objects.items():
                    if abs(centroid[0] - cx) < 40 and abs(centroid[1] - cy) < 40:
                        object_id = obj_id
                        speed = tracked_speeds.get(obj_id, 0.0)
                        break
                
                box_color = (0, 255, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                
                label_text = f"ID: {object_id} | {speed:.1f} m/s"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.45
                
                (text_w, text_h), baseline = cv2.getTextSize(label_text, font, font_scale, 1)
                cv2.rectangle(frame, (x1, y1 - text_h - 12), (x1 + text_w + 10, y1), (15, 15, 15), -1)
                cv2.rectangle(frame, (x1, y1 - text_h - 12), (x1 + text_w + 10, y1), box_color, 1)
                
                self._draw_text_with_shadow(frame, label_text, (x1 + 5, y1 - 6), font, font_scale, (255, 255, 255), 1)

            elif label == "cell phone":
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.rectangle(frame, (x1, y1 - 20), (x1 + 65, y1), (15, 15, 15), -1)
                self._draw_text_with_shadow(frame, "PHONE", (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

            elif label in ["suitcase", "backpack"]:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 140, 255), 2)

            elif label in ["knife", "gun"]:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.rectangle(frame, (x1, y1 - 22), (x1 + 110, y1), (0, 0, 255), -1)
                self._draw_text_with_shadow(frame, "!!! WEAPON !!!", (x1 + 5, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                
        return frame

    def draw_security_metrics(self, frame, analytics_results, detections, raw_metrics):
        """Plots dynamic vector heading arrows and the fluid Risk Thermometer."""
        h, w, _ = frame.shape
        score = analytics_results["crowdness_score"]
        vector_data = analytics_results["vector_data"]
        tracked_objects = raw_metrics["tracked_objects"]

        # 1. Motion Vector Plotting
        for d in detections:
            if d["label"] == "person":
                x1, y1, x2, y2 = d["bbox"]
                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

                for obj_id, centroid in tracked_objects.items():
                    if abs(centroid[0] - cx) < 40 and abs(centroid[1] - cy) < 40:
                        if obj_id in vector_data:
                            vx = vector_data[obj_id]["vx"]
                            vy = vector_data[obj_id]["vy"]
                            v_quad = vector_data[obj_id]["v_quad"]

                            # Red tint indicates extreme momentum spikes
                            arrow_color = (0, 0, 255) if v_quad > 3.5 else (255, 255, 0)
                            
                            if abs(vx) > 0.1 or abs(vy) > 0.1:
                                # Scale directional vectors by 10 for view visibility
                                cv2.arrowedLine(frame, (cx, cy), (cx + int(vx * 10), cy + int(vy * 10)), arrow_color, 2, tipLength=0.25)
                        break

        # 2. Risk Gauge Thermometer Display (Right Edge Border)
        bar_x1, bar_y1 = w - 55, 60
        bar_x2, bar_y2 = w - 25, 260
        bar_height = bar_y2 - bar_y1

        cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (20, 20, 20), -1)
        fill_y = bar_y2 - int((score / 100.0) * bar_height)

        color_gauge = (0, 255, 0) if score < 35 else (0, 165, 255) if score < 70 else (0, 0, 255)
        if score > 0:
            cv2.rectangle(frame, (bar_x1, fill_y), (bar_x2, bar_y2), color_gauge, -1)
            
        cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (150, 150, 150), 2)
        self._draw_text_with_shadow(frame, f"{score}%", (bar_x1 - 12, bar_y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        self._draw_text_with_shadow(frame, "RISK", (bar_x1 - 6, bar_y1 - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        return frame

    def show(self, frame, fps):
        h, w, _ = frame.shape
        self._draw_text_with_shadow(frame, f"System Engine FPS: {fps:.1f}", (w - 240, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow(self.window_name, frame)