"""Track recorded detections by overlap with the previous checked frame."""

from scripts.replay_tools import iou


class IoUTracker:
    def __init__(self):
        self.previous = {}
        self.next_id = 1

    def update(self, boxes, *, reset=False):
        if reset:
            self.previous.clear()
        candidates = sorted(
            (-iou(previous, box["xyxy"]), track_id, index)
            for track_id, previous in self.previous.items()
            for index, box in enumerate(boxes)
        )
        assigned = {}
        used = set()
        for overlap, track_id, index in candidates:
            if overlap > -0.5:
                break
            if track_id not in used and index not in assigned:
                assigned[index] = track_id
                used.add(track_id)
        current = {}
        for index, box in enumerate(boxes):
            track_id = assigned.get(index)
            if track_id is None:
                track_id = self.next_id
                self.next_id += 1
            current[track_id] = box["xyxy"]
            box["track_id"] = str(track_id)
        self.previous = current
        return boxes
