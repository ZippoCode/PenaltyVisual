"""Check the clips of the dataset and the new ones. Nothing is changed or deleted.

Run it after adding clips, before annotating them:

    python scripts/data/check_clips.py

It writes in ``paths.clip_check_dir`` of the config ``report.csv`` (one row per problem) and
``duplicates/`` (one image per pair of duplicates, aligned in time). Checks:

- ``duplicate``: the same footage appears in two clips. Different cameras are not compared.
- ``format``: the clip cannot be read or, only for the new clips, is not in the format of the others.
- ``cut``: the camera changes inside the part used by the model, or anywhere if the kick is not known.
- ``annotation``, ``kick``: a dataset clip has no row in the tables, or a row has no clip.
- ``short_run_up``: the clip starts less than ``embedding.runup_frames`` frames before the kick.
  It is only a note: the clip can be used, the first frame is repeated.
"""
import argparse
from pathlib import Path
from typing import Dict, List

import cv2
import pandas as pd

from penalty_visual.analysis.duplicate_clips import draw_pair, find_duplicates
from penalty_visual.config.config import Config, add_config_option
from penalty_visual.processing.shots import CLIP_FPS, format_problem, split_into_shots
from penalty_visual.utils import logger

EDGE = 3  # frames: a cut this close to the start or the end does not matter when the kick is not known
COLUMNS = ['clip', 'group', 'check', 'detail']


def new_clip_kicks(table: Path, candidates: Path) -> Dict[str, int]:
    """Estimated kick frame of the new clips, from the tables of extract_penalties.py."""
    if not table.exists() or not candidates.exists():
        return {}
    rows = pd.read_csv(table).merge(pd.read_csv(candidates)[['candidate', 'kick']], on='candidate')
    return {row.video_file: round((row.kick - row.start) * CLIP_FPS) for row in rows.itertuples()}


def find_cuts(clip: Path, kick: int, run_up: int) -> List[int]:
    """Frames where the camera changes, in the frames used by the model (or in all of them without a kick)."""
    shots = split_into_shots(clip)
    first, last = (max(0, kick - run_up), kick) if kick else (EDGE, shots[-1].end - EDGE)
    return [shot.start for shot in shots[1:] if first < shot.start < last]


def check_tables(clips: List[str], table: Path, check: str) -> List[list]:
    names = pd.read_csv(table)['video_file'].tolist() if table.exists() else []
    problems = [[name, 'dataset', check, f'no row in {table.name}'] for name in sorted(set(clips) - set(names))]
    problems += [[name, 'dataset', check, f'row in {table.name} without clip'] for name in sorted(set(names) - set(clips))]
    repeated = sorted({name for name in names if names.count(name) > 1})
    return problems + [[name, 'dataset', check, f'more than one row in {table.name}'] for name in repeated]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_option(parser)
    parser.add_argument('--new_only', action='store_true',
                        help='Check only the new clips (duplicates are still searched in the whole dataset)')
    args = parser.parse_args()
    config = Config.from_yaml(args.config)
    paths, run_up = config.paths, config.embedding.runup_frames

    dataset = sorted(paths.videos_dir.glob('*.mp4'))
    new = sorted((paths.new_clips_dir / 'clips').glob('*.mp4'))
    problems = []
    kicks = {}
    if paths.kick_frames_file.exists():
        table = pd.read_csv(paths.kick_frames_file)
        kicks = {row.video_file: int(row.kick_frame) for row in table[table['status'] != 'no_kicker'].itertuples()}
    new_kicks = new_clip_kicks(paths.new_clips_dir / 'clips.csv', paths.new_clips_dir / 'candidates.csv')
    if not args.new_only:
        names = [clip.name for clip in dataset]
        problems += check_tables(names, paths.annotations_file, 'annotation') + check_tables(names, paths.kick_frames_file, 'kick')
    same_number = {clip.name for clip in dataset} & {clip.name for clip in new}
    problems += [[name, 'new', 'duplicate', 'the same file name is in the dataset'] for name in sorted(same_number)]

    groups = [(clip, 'new', new_kicks.get(clip.name, 0)) for clip in new]
    if not args.new_only:
        groups += [(clip, 'dataset', kicks.get(clip.name, 0)) for clip in dataset]
    logger.info(f'{len(groups)} clips to check')
    for clip, group, kick in groups:
        problem = format_problem(clip)
        if problem == 'unreadable':
            problems.append([clip.name, group, 'format', problem])
            continue
        if problem and group == 'new':
            problems.append([clip.name, group, 'format', problem])
        for cut in find_cuts(clip, kick, run_up):
            problems.append([clip.name, group, 'cut', f'frame {cut}' + (f', kick at {kick}' if kick else ', kick not known')])
        if 0 < kick < run_up:
            problems.append([clip.name, group, 'short_run_up', f'{kick} frames before the kick'])

    logger.info(f'Searching duplicates in {len(dataset) + len(new)} clips')
    output_dir = paths.clip_check_dir
    sheets = output_dir / 'duplicates'
    sheets.mkdir(parents=True, exist_ok=True)
    for old in sheets.glob('*.jpg'):  # images of a previous report
        old.unlink()
    every = dataset + new
    for pair in find_duplicates(every):
        first, second = every[pair.first], every[pair.second]
        if args.new_only and second not in new:
            continue
        group = 'new' if second in new else 'dataset'
        problems.append([second.name, group, 'duplicate', f'same footage as {first.name} (score {pair.score:.2f})'])
        cv2.imwrite(str(sheets / f'{first.stem}_{second.stem}.jpg'), draw_pair(first, second, pair.shift))

    report = pd.DataFrame(problems, columns=COLUMNS)
    report.to_csv(output_dir / 'report.csv', index=False)
    for check, rows in report.groupby('check'):
        logger.info(f'{check}: {len(rows)} ({", ".join(Path(name).stem[-3:] for name in rows["clip"][:15])}'
                    f'{", ..." if len(rows) > 15 else ""})')
    logger.info(f'{len(report)} notes in {output_dir / "report.csv"}')


if __name__ == '__main__':
    main()
