# analytics_manager.py
import math
import numpy as np

class CrowdAnalytics:
    def __init__(self, sprint_threshold=3.5, alignment_threshold=0.45, loitering_time=15.0):
        self.sprint_threshold = sprint_threshold      
        self.alignment_threshold = alignment_threshold  
        self.loitering_time = loitering_time
        
        # Exponential Moving Average (EMA) memory latch for fluid risk graphing
        self.smoothed_risk_score = 0.0
        self.ema_alpha = 0.15  # Controls dampening velocity of the Risk Thermometer

    def process_heuristics(self, tracker_metrics):
        """
        Processes raw kinematic matrices, runs quadrature vector calculations,
        and derives security alarm patterns.
        """
        tracked_objects = tracker_metrics["tracked_objects"]
        tracked_vectors = tracker_metrics["tracked_vectors"]
        tracked_speeds = tracker_metrics["tracked_speeds"]
        track_durations = tracker_metrics["track_durations"]
        raw_bag_boxes = tracker_metrics["raw_bag_boxes"]
        weapons = tracker_metrics["weapons_detected"]

        velocities_quad = []
        angles = []
        vector_data = {}

        # 1. Isolate dynamic targets moving above baseline noise
        for obj_id, (vx, vy) in tracked_vectors.items():
            v_quad = tracked_speeds.get(obj_id, 0.0)
            if v_quad > 0.1:
                velocities_quad.append(v_quad)
                angles.append(math.atan2(vy, vx)) # Compute heading direction in radians [-pi, pi]
                vector_data[obj_id] = {"v_quad": v_quad, "vx": vx, "vy": vy}

        # 2. System State Initializations
        anomaly_detected = len(weapons) > 0
        anomaly_type = f"THREAT: {weapons[0].upper()}" if anomaly_detected else ""
        raw_score = 0
        num_targets = len(velocities_quad)

        # 3. Macro Group Quadrature Math
        if num_targets >= 3:
            avg_speed = np.mean(velocities_quad)
            angle_std = np.std(angles) # Evaluates directional coherence (group dispersion)

            # Pattern A: MASS PANIC / RUNNING FLIGHT (High velocity + uniform vector direction)
            if avg_speed > self.sprint_threshold and angle_std < self.alignment_threshold:
                anomaly_detected = True
                anomaly_type = "🚨 ALERT: MASS PANIC / STAMPEDE DETECTED"
                raw_score = min(100, int(avg_speed * 15 + (1.0 - angle_std) * 30))
            
            # Pattern B: ANOMALOUS CROWD AGITATION (High velocity + chaotic overlapping vectors -> Fights)
            elif avg_speed > self.sprint_threshold and angle_std >= self.alignment_threshold:
                anomaly_detected = True
                anomaly_type = "⚠️ WARNING: CROWD AGITATION / INTERACTION"
                raw_score = min(90, int(avg_speed * 12))
            
            # Pattern C: CRITICAL DENSITY THRESHOLD (High count + stagnant velocity -> Crush hazard)
            elif tracker_metrics["smoothed_person_count"] > 10 and avg_speed < 0.4:
                anomaly_detected = True
                anomaly_type = "⚠️ RISK: CRITICAL CROWD DENSITY"
                raw_score = min(85, tracker_metrics["smoothed_person_count"] * 6)

        # Immediate override if YOLO detects active tactical weapon threats
        if len(weapons) > 0:
            raw_score = max(raw_score, 95)

        # ✨ Time-Series Filtering (EMA math to smoothen UI transitions)
        self.smoothed_risk_score = (self.ema_alpha * raw_score) + ((1.0 - self.ema_alpha) * self.smoothed_risk_score)

        # 4. Contextual Loitering Evaluation (Idle targets sans assets)
        suspicious_loiterers = 0
        for obj_id, duration in track_durations.items():
            if duration > self.loitering_time and tracked_speeds.get(obj_id, 0.0) < 0.3:
                p_centroid = tracked_objects[obj_id]
                has_bag = False
                for bx1, by1, bx2, by2 in raw_bag_boxes:
                    b_centroid = (int((bx1+bx2)/2), int((by1+by2)/2))
                    if math.sqrt((p_centroid[0]-b_centroid[0])**2 + (p_centroid[1]-b_centroid[1])**2) < 100:
                        has_bag = True
                        break
                if not has_bag:
                    suspicious_loiterers += 1

        return {
            "person_count": tracker_metrics["smoothed_person_count"],
            "phone_count": tracker_metrics["smoothed_phone_count"],
            "suspicious_loiterers": suspicious_loiterers,
            "anomaly_detected": anomaly_detected,
            "anomaly_type": anomaly_type,
            "crowdness_score": int(round(self.smoothed_risk_score)),
            "vector_data": vector_data
        }