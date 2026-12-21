"""Make videos that show a prediction before the ball moves, and then what really happened.

The predictions are the ones of ``run_train_kfold.py``: every clip was scored by a model that never saw it.
Each video plays the run-up, stops at the foot-ball contact with the predicted side, then shows the shot
in slow motion and the verdict. Left and right are from the kicker's point of view.

By default it takes the most confident predictions, as many correct as wrong ones: showing only the correct
ones would make the model look better than it is.

    python scripts/diagnostics/render_predictions.py --run my_run --count 3

The clips are TV footage: the videos are for private use.
"""
import argparse
from pathlib import Path
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from penalty_visual.config.config import Config, add_config_option
from penalty_visual.utils import logger

SIDES = ('left', 'center', 'right')
HEIGHT = 720  # of the output videos
WHITE, GREY, DARK = (255, 255, 255), (150, 150, 150), (30, 30, 30)
YELLOW, GREEN, RED = (60, 200, 255), (90, 200, 80), (70, 70, 230)  # BGR
FONT = cv2.FONT_HERSHEY_DUPLEX


def draw_panel(frame: np.ndarray, predicted: str, probability: float, status: str, actual: Optional[str],
               note: str) -> np.ndarray:
    """The small goal with the predicted side and, when ``actual`` is given, where the ball went."""
    frame = frame.copy()
    width, height, margin = 400, 240, 24
    left, top = margin, frame.shape[0] - height - margin
    area = frame[top:top + height, left:left + width]
    area[:] = cv2.addWeighted(area, 0.08, np.full_like(area, DARK), 0.92, 0)

    cv2.putText(frame, f"Prediction: {predicted.upper()} {probability:.0%}", (left + 16, top + 38), FONT, 0.8, YELLOW, 1,
                cv2.LINE_AA)
    x0, x1, y0, y1 = left + 50, left + width - 50, top + 62, top + 172
    cv2.polylines(frame, [np.array([[x0, y1], [x0, y0], [x1, y0], [x1, y1]])], False, WHITE, 4, cv2.LINE_AA)
    centers = {side: (int(x0 + (x1 - x0) * (2 * i + 1) / 6), (y0 + y1) // 2 + 6) for i, side in enumerate(SIDES)}
    cv2.circle(frame, centers[predicted], 22, YELLOW, 3, cv2.LINE_AA)
    if actual:
        correct = actual == predicted
        cv2.circle(frame, centers[actual], 12, WHITE, -1, cv2.LINE_AA)
        cv2.putText(frame, f"Shot: {actual.upper()} - {'CORRECT' if correct else 'WRONG'}", (left + 16, top + 215), FONT,
                    0.75, GREEN if correct else RED, 1, cv2.LINE_AA)
    else:
        cv2.putText(frame, status, (left + 16, top + 215), FONT, 0.75, GREY, 1, cv2.LINE_AA)
    if note:
        (text_width, _), _ = cv2.getTextSize(note, FONT, 0.8, 2)
        cv2.rectangle(frame, (0, 0), (text_width + 2 * margin, 48), RED, -1)
        cv2.putText(frame, note, (margin, 33), FONT, 0.8, WHITE, 2, cv2.LINE_AA)
    return frame


def read_frames(video: Path, start: int, stop: int) -> Tuple[list, float]:
    """Frames from ``start`` to ``stop`` (excluded), read in order because seeking is not exact in every file."""
    capture = cv2.VideoCapture(str(video))
    fps, frames = capture.get(cv2.CAP_PROP_FPS), []
    for index in range(stop):
        ok, frame = capture.read()
        if not ok:
            break
        if index >= start:
            width = round(frame.shape[1] * HEIGHT / frame.shape[0] / 2) * 2
            frames.append(cv2.resize(frame, (width, HEIGHT), interpolation=cv2.INTER_AREA))
    capture.release()
    return frames, fps


def between(first: np.ndarray, second: np.ndarray, count: int) -> Iterator[np.ndarray]:
    """``first`` and the ``count - 1`` images that lead to ``second``, estimated from the optical flow."""
    yield first
    if count < 2:
        return
    grey = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in (first, second)]
    flow_method = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    forward, backward = flow_method.calc(*grey, None), flow_method.calc(*grey[::-1], None)
    grid = np.stack(np.meshgrid(np.arange(first.shape[1]), np.arange(first.shape[0])), axis=-1).astype(np.float32)
    for step in range(1, count):
        position = step / count
        moved = [cv2.remap(image, grid - flow * amount, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                 for image, flow, amount in ((first, forward, position), (second, backward, 1 - position))]
        yield cv2.addWeighted(moved[0], 1 - position, moved[1], position, 0)


def video_frames(frames: list, contact: int, fps: float, prediction: dict, args: argparse.Namespace) -> Iterator[np.ndarray]:
    """Frames at twice the original rate. ``contact`` is the last position with the ball still on the spot."""
    def panel(frame: np.ndarray, status: str, actual: Optional[str] = None) -> np.ndarray:
        return draw_panel(frame, prediction['predicted'], prediction['probability'], status, actual, args.note)

    arrival = contact + round(args.flight * fps)
    for index, (frame, following) in enumerate(zip(frames, frames[1:])):
        if index < contact:
            # The run-up slows down little by little, so that the stop does not come out of nowhere.
            closeness = max(0.0, 1 - (contact - index) / (args.slowdown * fps))
            count = round(2 * (1 + (args.slow - 1) * closeness))
            yield from between(frame, following, count) if count > 2 else [frame] * 2
            continue
        if index == contact:
            yield from [panel(frame, 'Ball not kicked yet')] * round(args.pause * 2 * fps)
        if index < arrival:
            yield from (panel(image, f'Shot, {args.slow}x slower') for image in between(frame, following, 2 * args.slow))
        else:
            yield from [panel(frame, '', prediction['label'])] * 2
    yield from [panel(frames[-1], '', prediction['label'])] * round(args.pause * 2 * fps)


def load_predictions(file: Path) -> pd.DataFrame:
    table = pd.read_csv(file)
    columns = [column for column in table.columns if column.startswith('p_')]
    table['predicted'] = table[columns].idxmax(axis=1).str[2:]
    table['probability'] = table[columns].max(axis=1)
    return table.sort_values('probability', ascending=False)


def choose(table: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    if args.clips:
        missing = set(args.clips) - set(table['clip'])
        if missing:
            raise SystemExit(f"Clips without a prediction: {', '.join(sorted(missing))}")
        return table[table['clip'].isin(args.clips)]
    correct = table['predicted'] == table['label']
    return pd.concat([table[correct].head(args.count), table[~correct].head(args.count)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_option(parser)
    parser.add_argument('--run', required=True, help='Name of the training run inside paths.finetune_dir')
    parser.add_argument('--count', type=int, default=3, help='Correct predictions to show, and as many wrong ones')
    parser.add_argument('--clips', nargs='+', help='Only these clips, e.g. penalty_012')
    parser.add_argument('--before', type=float, default=2.0, help='Seconds before the contact')
    parser.add_argument('--after', type=float, default=1.6, help='Seconds after the contact')
    parser.add_argument('--flight', type=float, default=0.7,
                        help='Seconds from the contact to the verdict, about the flight of the ball')
    parser.add_argument('--slowdown', type=float, default=0.5, help='Seconds before the contact in which the video slows down')
    parser.add_argument('--pause', type=float, default=2.0, help='Seconds of the stop at the contact and at the end')
    parser.add_argument('--slow', type=int, default=3, help='How many times slower the shot is')
    parser.add_argument('--note', default='', help='Text written at the top of the video')
    args = parser.parse_args()
    paths = Config.from_yaml(args.config).paths

    kicks = pd.read_csv(paths.kick_frames_file).set_index('video_file')['kick_frame']
    output_dir = paths.prediction_videos_dir / args.run
    output_dir.mkdir(parents=True, exist_ok=True)
    for prediction in choose(load_predictions(paths.finetune_dir / args.run / 'predictions.csv'), args).to_dict('records'):
        name = f"{prediction['clip']}.mp4"
        contact = int(kicks[name]) - 1
        start = max(0, contact - round(args.before * 25))
        frames, fps = read_frames(paths.videos_dir / name, start, contact + 1 + round(args.after * 25))
        verdict = 'correct' if prediction['predicted'] == prediction['label'] else 'wrong'
        target = output_dir / f"{verdict}_{prediction['probability'] * 100:.0f}_{name}"
        writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*'avc1'), 2 * fps, frames[0].shape[1::-1])
        if not writer.isOpened():
            raise RuntimeError(f"Cannot write {target}")
        for frame in video_frames(frames, contact - start, fps, prediction, args):
            writer.write(frame)
        writer.release()
        logger.info(f"{target.name}: predicted {prediction['predicted']}, shot {prediction['label']}")
    logger.info(f"Videos in {output_dir}")


if __name__ == '__main__':
    main()
