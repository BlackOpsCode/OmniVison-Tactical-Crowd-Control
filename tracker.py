# tracker.py
import numpy as np
import time
import cv2

class AdvancedCrowdTracker:
    def __init__(self, max_disappeared=15, pixel_scale=0.012, smoothing_window=12, frame_shape=(720, 1280)):
        self.next_object_id = 0
        self.objects = {}         # {id: (cx, cy)}
        self.disappeared = {}     # {id: frames_missing}
        self.timestamps = {}      # {id: last_updated_time}
        self.velocities = {}      # {id: (vx, vy)} -> in m/s
        self.speeds = {}          # {id: total_magnitude} -> in m/s
        self.track_durations = {} # {id: total_time_in_frame}
        self.first_seen = {}      # {id: start_time}
        
        self.max_disappeared = max_disappeared
        self.pixel_scale = pixel_scale 
        self.smoothing_window = smoothing_window
        
        # History buffers for moving average trends
        self.history_people = []
        self.history_phones = []
        
        # Spatial accumulation matrix for the Traffic Heatmap
        self.heatmap = np.zeros((frame_shape[0], frame_shape[1]), dtype=np.float32)

    def update(self, detections):
        """
        Core Engine: Associates bounding boxes across frames, tracks coordinates,
        and computes raw kinematic vectors. No heuristics allowed here.
        """
        # 1. Filter raw classes out of incoming detections
        raw_people_boxes = [d["bbox"] for d in detections if d["label"] == "person"]
        raw_phone_count = sum(1 for d in detections if d["label"] == "cell phone")
        raw_bag_boxes = [d["bbox"] for d in detections if d["label"] in ["suitcase", "backpack"]]
        weapons = [d["label"] for d in detections if d["label"] in ["knife", "gun"]]

        # 2. Track management lifecycle
        if len(raw_people_boxes) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
        else:
            input_centroids = np.array([[int((x1+x2)/2), int((y1+y2)/2)] for (x1,y1,x2,y2) in raw_people_boxes])

            # Accumulate spatial points onto the heatmap matrix
            for (cx, cy) in input_centroids:
                if 0 <= cy < self.heatmap.shape[0] and 0 <= cx < self.heatmap.shape[1]:
                    self.heatmap[max(0, cy-15):min(self.heatmap.shape[0], cy+15), 
                                 max(0, cx-15):min(self.heatmap.shape[1], cx+15)] += 0.15

            # Initial registration if tracking database is empty
            if len(self.objects) == 0:
                for i in range(len(input_centroids)):
                    self.register(input_centroids[i])
            else:
                object_ids = list(self.objects.keys())
                object_centroids = list(self.objects.values())

                # Euclidean Distance Matrix calculation
                D = np.linalg.norm(np.array(object_centroids)[:, np.newaxis] - input_centroids, axis=2)
                rows = D.min(axis=1).argsort()
                cols = D.argmin(axis=1)[rows]

                used_rows, used_cols = set(), set()

                for (row, col) in zip(rows, cols):
                    if row in used_rows or col in used_cols:
                        continue

                    object_id = object_ids[row]
                    t_current = time.time()
                    dt = t_current - self.timestamps[object_id]
                    
                    self.track_durations[object_id] = t_current - self.first_seen[object_id]
                    
                    if dt > 0:
                        # Pixel displacement components
                        dx_px = input_centroids[col][0] - self.objects[object_id][0]
                        dy_px = input_centroids[col][1] - self.objects[object_id][1]
                        
                        # Kinematic conversion to physical meters per second (m/s)
                        vx = (dx_px * self.pixel_scale) / dt
                        vy = (dy_px * self.pixel_scale) / dt
                        
                        self.velocities[object_id] = (round(vx, 2), round(vy, 2))
                        self.speeds[object_id] = round(np.sqrt(vx**2 + vy**2), 2)
                    
                    self.objects[object_id] = input_centroids[col]
                    self.timestamps[object_id] = t_current
                    self.disappeared[object_id] = 0
                    used_rows.add(row)
                    used_cols.add(col)

                # Deregister vanished targets
                for row in set(range(D.shape[0])).difference(used_rows):
                    object_id = object_ids[row]
                    self.disappeared[object_id] += 1
                    if self.disappeared[object_id] > self.max_disappeared:
                        self.deregister(object_id)

                # Register brand new targets entering frame boundary
                for col in set(range(D.shape[1])).difference(used_cols):
                    self.register(input_centroids[col])

        # 3. Smooth raw volatile metrics using a moving average window
        self.history_people.append(len(raw_people_boxes))
        self.history_phones.append(raw_phone_count)
        if len(self.history_people) > self.smoothing_window:
            self.history_people.pop(0)
            self.history_phones.pop(0)

        # 4. Packaging structural telemetry payload
        metrics = {
            "raw_person_count": len(raw_people_boxes),
            "smoothed_person_count": int(round(np.mean(self.history_people))),
            "smoothed_phone_count": int(round(np.mean(self.history_phones))),
            "weapons_detected": weapons,
            "raw_bag_boxes": raw_bag_boxes,
            "tracked_objects": self.objects,
            "tracked_speeds": self.speeds,
            "tracked_vectors": self.velocities,
            "track_durations": self.track_durations
        }
        return metrics

    def register(self, centroid):
        self.objects[self.next_object_id] = centroid
        self.disappeared[self.next_object_id] = 0
        t_now = time.time()
        self.timestamps[self.next_object_id] = t_now
        self.first_seen[self.next_object_id] = t_now
        self.track_durations[self.next_object_id] = 0.0
        self.velocities[self.next_object_id] = (0.0, 0.0)
        self.speeds[self.next_object_id] = 0.0
        self.next_object_id += 1

    def deregister(self, object_id):
        del self.objects[object_id]
        del self.disappeared[object_id]
        del self.timestamps[object_id]
        del self.first_seen[object_id]
        del self.track_durations[object_id]
        del self.velocities[object_id]
        del self.speeds[object_id]

    def get_rendered_heatmap(self, frame):
        """Alpha blends accumulated traffic density tracking onto the frame."""
        heatmap_norm = cv2.normalize(self.heatmap, None, 0, 255, cv2.NORM_MINMAX)
        heatmap_norm = np.uint8(heatmap_norm)
        heatmap_blur = cv2.GaussianBlur(heatmap_norm, (31, 31), 0)
        heatmap_color = cv2.applyColorMap(heatmap_blur, cv2.COLORMAP_JET)
        return cv2.addWeighted(frame, 0.6, heatmap_color, 0.4, 0)