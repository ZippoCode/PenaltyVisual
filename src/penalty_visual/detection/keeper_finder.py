"""Find the goal and the goalkeeper in a frame."""
import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
from ultralytics import YOLO


class KeeperFinder:
    """Goal with an open-vocabulary detector, goalkeeper as the person between the posts (config section ``keeper``)."""

    def __init__(self, settings: dict, person_weights: str, device: str = 'cpu'):
        self.settings = settings
        self.device = device
        self.processor = AutoProcessor.from_pretrained(settings['goal_model'])
        self.goal_model = AutoModelForZeroShotObjectDetection.from_pretrained(settings['goal_model']).to(device).eval()
        self.people = YOLO(person_weights)

    def goal(self, frame: np.ndarray) -> np.ndarray:
        """The most likely goal box, or NaN."""
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        inputs = self.processor(images=image, text=[[self.settings['goal_prompt']]], return_tensors='pt').to(self.device)
        with torch.no_grad():
            outputs = self.goal_model(**inputs)
        threshold = self.settings['goal_threshold']
        found = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=threshold, text_threshold=threshold, target_sizes=[image.size[::-1]])[0]
        if not len(found['scores']):
            return np.full(4, np.nan)
        return found['boxes'].cpu().numpy()[int(found['scores'].argmax())]

    def keeper(self, frame: np.ndarray, goal: np.ndarray, kicker: np.ndarray) -> np.ndarray:
        """The person between the posts closest to the middle of the goal line, or NaN."""
        if not np.isfinite(goal).all():
            return np.full(4, np.nan)
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = goal
        goal_w, goal_h = x2 - x1, y2 - y1
        left, top = int(max(0, x1 - 0.3 * goal_w)), int(max(0, y1 - 0.3 * goal_h))
        right, bottom = int(min(width, x2 + 0.3 * goal_w)), int(min(height, y2 + 0.6 * goal_h))
        if right <= left or bottom <= top:
            return np.full(4, np.nan)
        scale = max(1.0, self.settings['region_width'] / (right - left))
        region = cv2.resize(frame[top:bottom, left:right], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        result = self.people.predict(region, conf=self.settings['person_confidence'], imgsz=self.settings['region_width'],
                                     classes=[0], verbose=False)[0]
        boxes = result.boxes.xyxy.cpu().numpy() / scale + np.array([left, top, left, top])
        best, best_distance = np.full(4, np.nan), np.inf
        for box in boxes:
            area = (box[2] - box[0]) * (box[3] - box[1])
            if np.isfinite(kicker).all():
                overlap = max(0, min(box[2], kicker[2]) - max(box[0], kicker[0])) * \
                          max(0, min(box[3], kicker[3]) - max(box[1], kicker[1]))
                if overlap / area > 0.3:
                    continue
            feet_x, feet_y = (box[0] + box[2]) / 2, box[3]
            if not x1 <= feet_x <= x2 or not y1 + 0.3 * goal_h <= feet_y <= y2 + 0.35 * goal_h:
                continue
            distance = abs(feet_x - (x1 + x2) / 2) / goal_w + abs(feet_y - y2) / goal_h
            if distance < best_distance:
                best, best_distance = box, distance
        return best
