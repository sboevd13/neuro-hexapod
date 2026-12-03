"""Ground-truth scoring stays outside the control loop. Run both systems with identical seeds."""

import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from .controller import CONTROLLERS, make_controller
from .gait import rpy
from .inputs import Replay
from .ports import DT, tick
from .simulation import Simulation
from .world import COURSES, Passage


def run(
    name,
    seed,
    adaptive=True,
    seconds=None,
    source=None,
    sim=None,
    camera="depth",
    trace=None,
    *,
    controller=None,
    passage=None,
):
    owned = sim is None
    default = "neural" if name == "passage" else "adaptive"
    controller = controller or (default if adaptive else "baseline")
    ctrl = make_controller(controller)
    sim = sim or Simulation(name, seed, camera, passage=passage)
    inside = []
    source = source or Replay([{"at": 0, "forward": 1.0}])
    kinds = Counter()
    touched = set()
    max_tilt = drift = 0.0
    min_z, max_z = 10.0, 0.0
    obstacle_ids = {sim.model.geom(n).id: n for n in sim.course.obstacles}
    new_contacts = []

    def capture_contacts(data):
        for contact in data.contact:
            a, b = contact.geom1, contact.geom2
            if a in obstacle_ids and sim.model.geom_group[b] == 1:
                obstacle, link = obstacle_ids[a], b
            elif b in obstacle_ids and sim.model.geom_group[a] == 1:
                obstacle, link = obstacle_ids[b], a
            else:
                continue
            if trace is not None and obstacle not in touched:
                new_contacts.append([obstacle, sim.model.geom(link).name])
            touched.add(obstacle)

    sim.after_substep = capture_contacts
    status = "timeout"
    halted = 0
    try:
        for _ in range(
            max(1, round((seconds or (65 if name == "mixed" else 30)) / DT))
        ):
            target = tick(source, sim, ctrl, sim)
            kinds[target.mode] += 1
            xy = sim.data.qpos[:2]
            z = float(sim.data.qpos[2])
            if (
                sim.course.passage
                and sim.course.entrance <= xy[0] <= sim.course.entrance + 0.4
            ):
                inside.append((z, sim.foot_span))
            min_z, max_z = min(min_z, z), max(max_z, z)
            drift = max(drift, abs(float(xy[1])))
            tilt = float(np.rad2deg(np.max(np.abs(rpy(sim.data.qpos[3:7])[:2]))))
            max_tilt = max(max_tilt, tilt)
            if trace is not None and (sim.steps % 5 == 0 or new_contacts):
                scan = sim.scan
                trace.append(
                    dict(
                        t=round(sim.time, 3),
                        xy=xy.round(4).tolist(),
                        yaw_deg=round(float(np.rad2deg(rpy(sim.data.qpos[3:7])[2])), 2),
                        mode=target.mode,
                        compact=round(ctrl.compact, 3),
                        left=scan.left_m,
                        right=scan.right_m,
                        roof=scan.roof_m,
                        lateral_command=round(float(ctrl.command[1]), 3),
                        contacts=new_contacts.copy(),
                    )
                )
                new_contacts.clear()
            if not np.isfinite(sim.data.qpos).all() or tilt > 45.0 or z < 0.028:
                status = "fall"
                break
            halted = halted + 1 if target.mode in ("blocked", "sensor_stop") else 0
            if halted >= 50:
                status = target.mode
                break
            if xy[0] >= sim.course.finish:
                status = "finish"
                break
        contacts = sorted(n for n in touched if not n.startswith("tile_"))
        required = {
            "low": ("low",),
            "narrow": ("narrow",),
            "rough": ("rough",),
            "mixed": ("low", "narrow", "rough"),
        }.get(name, ())
        if name == "blocked":
            passed = (
                status == "blocked" and not contacts and xy[0] < sim.course.entrance
            )
        else:
            passed = (
                status == "finish"
                and not contacts
                and drift < 0.26
                and (
                    controller == "baseline"
                    or all(
                        kinds[k] + (kinds["combined"] if k in ("low", "narrow") else 0)
                        >= 5
                        for k in required
                    )
                )
            )
        extra = {}
        if sim.course.passage:
            extra.update(vars(sim.course.passage))
            if inside:
                body, span = np.median(inside, axis=0) * 100
                extra.update(
                    body_height_cm=round(float(body), 2),
                    foot_span_cm=round(float(span), 2),
                )
        return dict(
            **extra,
            course=name,
            seed=seed,
            camera=sim.camera_mode,
            controller=controller,
            accepted=bool(passed),
            outcome=status,
            seconds=round(sim.time, 2),
            x_m=round(float(xy[0]), 4),
            max_lateral_m=round(drift, 4),
            max_tilt_deg=round(max_tilt, 2),
            min_body_m=round(min_z, 4),
            max_body_m=round(max_z, 4),
            obstacle_contacts=contacts,
            modes=dict(kinds),
        )
    finally:
        sim.after_substep = None
        if owned:
            sim.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[41, 97, 203])
    parser.add_argument("--courses", nargs="+", choices=COURSES, default=COURSES[:-1])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--both", action="store_true")
    group.add_argument("--controllers", choices=CONTROLLERS, nargs="+")
    parser.add_argument("--width-cm", type=float)
    parser.add_argument("--height-cm", type=float)
    parser.add_argument("--camera", choices=("depth", "rgb"), default="depth")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--trace-dir",
        type=Path,
        help="Save observed clearances, actual pose and first contacts for replay analysis.",
    )
    args = parser.parse_args()
    if args.width_cm is not None or args.height_cm is not None:
        if "passage" not in args.courses:
            parser.error("Use --courses passage to set dimensions")
    if "passage" in args.courses and args.camera == "rgb":
        parser.error("The combined passage requires depth perception")
    try:
        passage = Passage(
            args.width_cm if args.width_cm is not None else Passage.width_cm,
            args.height_cm if args.height_cm is not None else Passage.height_cm,
        )
    except ValueError as exc:
        parser.error(str(exc))
    rows = []
    for seed in args.seeds:
        for name in args.courses:
            default = "neural" if name == "passage" else "adaptive"
            for controller in args.controllers or (
                [default, "baseline"] if args.both else [default]
            ):
                trace = [] if args.trace_dir is not None else None
                row = run(
                    name,
                    seed,
                    camera=args.camera,
                    trace=trace,
                    controller=controller,
                    passage=passage if name == "passage" else None,
                )
                if trace is not None:
                    args.trace_dir.mkdir(parents=True, exist_ok=True)
                    path = (
                        args.trace_dir
                        / f"{name}-{seed}-{args.camera}-{row['controller']}.json"
                    )
                    path.write_text(json.dumps(trace, indent=2, allow_nan=False) + "\n")
                print(json.dumps(row), flush=True)
                rows.append(row)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    if not all(
        row["accepted"] for row in rows if row["controller"] in ("neural", "adaptive")
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
