import argparse
import json
import math
import os
import sys
from pathlib import Path
from .world import COURSES, TITLES, Passage
from .controller import CONTROLLERS


def main():
    p = argparse.ArgumentParser(
        description="Дистанционное управление гексаподом в MuJoCo."
    )
    p.add_argument("--track", choices=COURSES)
    p.add_argument("--width-cm", type=float, help="Расстояние между стенами в см")
    p.add_argument("--height-cm", type=float, help="Высота от пола до потолка в см")
    p.add_argument("--list-tracks", action="store_true")
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--input", choices=("keyboard", "gamepad"), default="keyboard")
    p.add_argument("--replay", type=Path)
    p.add_argument("--controller", choices=CONTROLLERS, default="neural")
    p.add_argument(
        "--camera",
        choices=("depth", "rgb"),
        default="depth",
        help="Metric depth or learned monocular perception. Both operator views show RGB.",
    )
    p.add_argument("--headless", action="store_true")
    p.add_argument("--seconds", type=float)
    args = p.parse_args()
    if args.list_tracks:
        for i, (name, title) in enumerate(zip(COURSES, TITLES), 1):
            print(f"{i}  {name:10s} {title}")
        return
    custom = args.width_cm is not None or args.height_cm is not None
    args.track = args.track or ("passage" if custom else "mixed")
    if custom and args.track != "passage":
        p.error("Для задания размеров используйте --track passage")
    if args.track == "passage" and args.camera != "depth":
        p.error("Для одновременного измерения ширины и высоты требуется --camera depth")
    try:
        dimensions = Passage(
            args.width_cm if args.width_cm is not None else Passage.width_cm,
            args.height_cm if args.height_cm is not None else Passage.height_cm,
        )
    except ValueError as exc:
        p.error(str(exc))
    if args.input == "gamepad" and (args.headless or args.replay):
        p.error(
            "Headless and replay modes use recorded commands; choose --input keyboard or omit --input"
        )
    if args.seconds is not None and (
        not args.headless or not math.isfinite(args.seconds) or args.seconds <= 0
    ):
        p.error("--seconds requires headless mode and a positive duration")
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    from .inputs import Replay

    replay = Replay.load(args.replay) if args.replay else None
    if args.headless:
        from .benchmark import run

        result = run(
            args.track,
            args.seed,
            seconds=args.seconds,
            controller=args.controller,
            passage=dimensions if args.track == "passage" else None,
            source=replay,
            camera=args.camera,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    from .viewer import Console

    try:
        app = Console(
            args.track,
            args.seed,
            args.input,
            args.camera,
            controller=args.controller,
            passage=dimensions,
            replay=replay,
        )
        app.loop()
    except ValueError as exc:
        p.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
