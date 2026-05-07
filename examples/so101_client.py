"""SO101 websocket client for an OpenPI policy server.

Use this first as a smoke test with the SSH tunnel:

    python examples/so101_client.py --host 127.0.0.1 --port 8000 --steps 3

Then connect the real SO101 through LeRobot:

    python examples/so101_client.py --mode lerobot \
        --robot-port /dev/so101_follower \
        --front-camera 2 \
        --wrist-camera 0 \
        --prompt "Pick up the object and place it into the box"

By default, real-robot mode only prints model actions. Add `--execute` only after
you have verified the action range and units.
"""

from __future__ import annotations

import argparse
import itertools
import logging
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from openpi_client import image_tools
from openpi_client import websocket_client_policy


MOTOR_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

DATASET_ACTION_MIN = np.asarray([-97.03594, -99.74726, -99.17958, 30.284729, -97.6781, 0.0], dtype=np.float32)
DATASET_ACTION_MAX = np.asarray([-12.486106, 75.73715, 100.0, 99.91372, 8.6015835, 47.160492], dtype=np.float32)


def make_dummy_observation(prompt: str, resize: int | None) -> dict:
    """Creates one SO101-shaped observation for testing server connectivity."""
    front_img = np.random.randint(0, 256, size=(480, 640, 3), dtype=np.uint8)
    wrist_img = np.random.randint(0, 256, size=(480, 640, 3), dtype=np.uint8)
    state = np.zeros((6,), dtype=np.float32)

    if resize is not None:
        front_img = image_tools.resize_with_pad(front_img, resize, resize)
        wrist_img = image_tools.resize_with_pad(wrist_img, resize, resize)

    return {
        "observation/image": image_tools.convert_to_uint8(front_img),
        "observation/wrist_image": image_tools.convert_to_uint8(wrist_img),
        "observation/state": state,
        "prompt": prompt,
    }


def _parse_camera_id(value: str) -> int | Path:
    try:
        return int(value)
    except ValueError:
        return Path(value)


def _ensure_hwc_uint8(image: Any) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim != 3:
        raise ValueError(f"Expected image with 3 dimensions, got shape {image.shape}")
    if image.shape[0] == 3 and image.shape[-1] != 3:
        image = np.moveaxis(image, 0, -1)
    if image.shape[-1] != 3:
        raise ValueError(f"Expected image with 3 channels, got shape {image.shape}")
    return image_tools.convert_to_uint8(image)


def _resize_if_needed(image: np.ndarray, resize: int | None) -> np.ndarray:
    if resize is None:
        return image
    return image_tools.resize_with_pad(image, resize, resize)


def _state_from_lerobot_obs(obs: dict) -> np.ndarray:
    keys = [f"{name}.pos" for name in MOTOR_NAMES]
    missing = [key for key in keys if key not in obs]
    if missing:
        raise KeyError(f"Missing SO101 state keys from robot observation: {missing}. Available keys: {sorted(obs)}")
    return np.asarray([obs[key] for key in keys], dtype=np.float32)


def make_lerobot_observation(robot: Any, args: argparse.Namespace, resize: int | None) -> dict:
    """Reads one SO101 observation through LeRobot and maps it to OpenPI keys."""
    raw_obs = robot.get_observation()
    if args.front_key not in raw_obs or args.wrist_key not in raw_obs:
        raise KeyError(
            f"Camera keys not found. Need front_key={args.front_key!r}, wrist_key={args.wrist_key!r}; "
            f"available keys: {sorted(raw_obs)}"
        )

    front_img = _resize_if_needed(_ensure_hwc_uint8(raw_obs[args.front_key]), resize)
    wrist_img = _resize_if_needed(_ensure_hwc_uint8(raw_obs[args.wrist_key]), resize)

    return {
        "observation/image": front_img,
        "observation/wrist_image": wrist_img,
        "observation/state": _state_from_lerobot_obs(raw_obs),
        "prompt": args.prompt,
    }


def _action_to_lerobot_dict(action: np.ndarray) -> dict[str, float]:
    action = np.asarray(action, dtype=np.float32)
    if action.shape != (len(MOTOR_NAMES),):
        raise ValueError(f"Expected one action with shape ({len(MOTOR_NAMES)},), got {action.shape}")
    return {f"{name}.pos": float(value) for name, value in zip(MOTOR_NAMES, action, strict=True)}


def _clip_actions_to_dataset_range(actions: np.ndarray) -> tuple[np.ndarray, bool]:
    clipped = np.clip(actions, DATASET_ACTION_MIN, DATASET_ACTION_MAX)
    return clipped, bool(np.any(np.abs(clipped - actions) > 1e-5))


def _is_clipped(original: np.ndarray, clipped: np.ndarray) -> bool:
    return bool(np.any(np.abs(clipped - original) > 1e-5))


def create_lerobot_so101(args: argparse.Namespace) -> Any:
    if args.lerobot_src:
        sys.path.insert(0, str(Path(args.lerobot_src).expanduser()))

    try:
        from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
        from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
        from lerobot.robots.so_follower.so_follower import SO101Follower
    except ImportError as exc:
        raise ImportError(
            "Could not import LeRobot. Run this script from your LeRobot/OpenPI environment, or pass "
            "`--lerobot-src /path/to/lerobot/src`."
        ) from exc

    cameras = {
        args.front_key: OpenCVCameraConfig(
            index_or_path=_parse_camera_id(args.front_camera),
            width=args.camera_width,
            height=args.camera_height,
            fps=args.camera_fps,
            fourcc=args.camera_fourcc,
        ),
        args.wrist_key: OpenCVCameraConfig(
            index_or_path=_parse_camera_id(args.wrist_camera),
            width=args.camera_width,
            height=args.camera_height,
            fps=args.camera_fps,
            fourcc=args.camera_fourcc,
        ),
    }

    config = SOFollowerRobotConfig(
        port=args.robot_port,
        id=args.robot_id,
        calibration_dir=Path(args.calibration_dir).expanduser() if args.calibration_dir else None,
        max_relative_target=None if args.max_relative_target <= 0 else args.max_relative_target,
        cameras=cameras,
        use_degrees=args.use_degrees,
    )
    robot = SO101Follower(config)
    robot.connect(calibrate=args.calibrate)
    return robot


def infer_once(policy: websocket_client_policy.WebsocketClientPolicy, obs: dict) -> tuple[np.ndarray, float]:
    start = time.perf_counter()
    result = policy.infer(obs)
    elapsed_ms = 1000 * (time.perf_counter() - start)
    return np.asarray(result["actions"]), elapsed_ms


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("dummy", "lerobot"), default="dummy")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--prompt", default="pick up the object")
    parser.add_argument("--steps", type=int, default=5, help="Number of policy queries. Use 0 for continuous mode.")
    parser.add_argument("--max-runtime-s", type=float, default=0.0, help="Optional wall-clock limit. Use 0 for no limit.")
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument(
        "--resize",
        type=int,
        default=224,
        help="Resize images on the client before sending. Use 0 to send raw camera size.",
    )
    parser.add_argument("--lerobot-src", default=None, help="Optional path to a LeRobot src directory.")
    parser.add_argument("--robot-port", default="/dev/so101_follower")
    parser.add_argument("--robot-id", default="R12260420")
    parser.add_argument("--calibration-dir", default=None)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--use-degrees", action="store_true")
    parser.add_argument("--front-camera", default="2")
    parser.add_argument("--wrist-camera", default="0")
    parser.add_argument("--front-key", default="front")
    parser.add_argument("--wrist-key", default="wrist")
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=360)
    parser.add_argument("--camera-fps", type=int, default=30)
    parser.add_argument("--camera-fourcc", default=None)
    parser.add_argument("--execute", action="store_true", help="Send returned actions to the robot.")
    parser.add_argument("--execute-horizon", type=int, default=1, help="How many actions to execute from each chunk.")
    parser.add_argument(
        "--no-clip-actions",
        action="store_true",
        help="Disable clipping actions to the observed training dataset action min/max before execution.",
    )
    parser.add_argument(
        "--max-relative-target",
        type=float,
        default=5.0,
        help="LeRobot safety clamp for each sent target. Use 0 to disable.",
    )
    parser.add_argument("--print-observation", action="store_true")
    parser.add_argument("--stop-on-first-clip", action="store_true")
    parser.add_argument("--stop-on-chunk-clip", action="store_true")
    args = parser.parse_args()

    resize = None if args.resize == 0 else args.resize

    policy = websocket_client_policy.WebsocketClientPolicy(host=args.host, port=args.port)
    logging.info("Server metadata: %s", policy.get_server_metadata())

    robot = None
    if args.mode == "lerobot":
        robot = create_lerobot_so101(args)
        logging.info("Connected to SO101. Observation keys: %s", sorted(robot.get_observation()))
        if args.execute:
            logging.warning("EXECUTE is enabled. The robot will move in 3 seconds.")
            time.sleep(3)

    try:
        start_run = time.perf_counter()
        steps = itertools.count() if args.steps <= 0 else range(args.steps)
        for step in steps:
            if args.max_runtime_s > 0 and time.perf_counter() - start_run >= args.max_runtime_s:
                logging.info("Reached max runtime %.1fs, stopping.", args.max_runtime_s)
                break

            if args.mode == "dummy":
                obs = make_dummy_observation(args.prompt, resize)
            else:
                obs = make_lerobot_observation(robot, args, resize)
                if args.print_observation:
                    logging.info(
                        "state=%s front=%s wrist=%s",
                        np.array2string(obs["observation/state"], precision=3),
                        obs["observation/image"].shape,
                        obs["observation/wrist_image"].shape,
                    )

            actions, elapsed_ms = infer_once(policy, obs)
            actions_to_send = actions
            clipped = False
            if not args.no_clip_actions:
                actions_to_send, clipped = _clip_actions_to_dataset_range(actions)
            first_clipped = _is_clipped(actions[0], actions_to_send[0])
            print(
                f"step={step} actions_shape={actions.shape} "
                f"first_action={np.array2string(actions[0], precision=4)} "
                f"send_first={np.array2string(actions_to_send[0], precision=4)} "
                f"first_delta={np.array2string(actions_to_send[0] - obs['observation/state'], precision=4)} "
                f"first_clipped={first_clipped} "
                f"chunk_clipped={clipped} "
                f"client_ms={elapsed_ms:.1f}"
            )

            if args.stop_on_first_clip and first_clipped:
                logging.warning("Stopping because first action was clipped.")
                break
            if args.stop_on_chunk_clip and clipped:
                logging.warning("Stopping because action chunk was clipped.")
                break

            if args.execute:
                horizon = min(args.execute_horizon, len(actions_to_send))
                for action in actions_to_send[:horizon]:
                    robot.send_action(_action_to_lerobot_dict(action))
                    if args.fps > 0:
                        time.sleep(1.0 / args.fps)
            elif args.mode == "lerobot" and args.fps > 0:
                time.sleep(1.0 / args.fps)
    finally:
        if robot is not None:
            robot.disconnect()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
