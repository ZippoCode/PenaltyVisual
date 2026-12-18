import cv2
import numpy as np

ANALYSIS_WIDTH = 640


def estimate_camera_motion(frames: np.ndarray, kicker_boxes: np.ndarray) -> np.ndarray:
    """2x3 transforms (T - 1, 2, 3) that map a background point of frame t to frame t + 1.

    Sparse optical flow on the background; the kicker box (NaN where unknown) is
    masked out. Frames without enough texture get the identity.
    """
    height, width = frames.shape[1:3]
    scale = min(1.0, ANALYSIS_WIDTH / width)
    size = (int(round(width * scale)), int(round(height * scale)))
    motion = np.tile(np.float64([[1, 0, 0], [0, 1, 0]]), (max(0, len(frames) - 1), 1, 1))
    previous = None
    for t, frame in enumerate(frames):
        gray = cv2.cvtColor(cv2.resize(frame, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if previous is not None:
            mask = np.full(gray.shape, 255, np.uint8)
            if np.isfinite(kicker_boxes[t - 1]).all():
                x1, y1, x2, y2 = (kicker_boxes[t - 1] * scale).astype(int)
                mask[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = 0
            points = cv2.goodFeaturesToTrack(previous, 300, 0.01, 8, mask=mask)
            if points is not None and len(points) >= 8:
                moved, status, _ = cv2.calcOpticalFlowPyrLK(previous, gray, points, None, winSize=(21, 21), maxLevel=3)
                good = status.ravel() == 1
                if good.sum() >= 8:
                    matrix, _ = cv2.estimateAffinePartial2D(points[good], moved[good], method=cv2.RANSAC,
                                                            ransacReprojThreshold=1.5)
                    if matrix is not None:
                        matrix[:, 2] /= scale
                        motion[t - 1] = matrix
        previous = gray
    return motion
