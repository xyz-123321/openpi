"""LeRobot-style RTC client for an OpenPI SO101 policy server.

This script mirrors the structure of LeRobot's RTC real-robot demo:

- ActionQueue stores both raw model-space chunks and executable robot-space chunks.
- get_actions thread requests new chunks when the queue is low.
- actor thread executes actions at a fixed FPS.
- The policy server receives raw previous-chunk leftovers for model-side RTC guidance.

Run the policy server from this same checkout first, so it includes the RTC changes
in ``src/openpi/models/pi0.py`` and ``src/openpi/policies/policy.py``.

--host 127.0.0.1:连接本机 OpenPI policy server。
--port 8001:server websocket 端口。
--prompt ...：语言任务指令。
--max-runtime-s 15:最多执行 15 秒。
--fps 30:每秒发 30 个动作。
--action-queue-size-to-get-new-actions 20:队列剩 20 步或更少时，开始请求新 chunk。
--rtc-execution-horizon 10:只有启用 --model-rtc 时才有意义，表示模型侧 RTC 约束旧 chunk 前 10 步。
--rtc_prefix_weights旧 chunk 的哪些时间步要被对齐
--rtc-max-guidance-weight 1:只有启用 --model-rtc 时才有意义,拉的多猛。
--rtc-drop-delay-steps -1:自动按推理耗时计算要丢掉多少过时动作。
--initial-inference-latency-s 0.25:初始估计推理耗时 0.25 秒。
--max-inference-delay-steps 20:最多认为推理延迟 20 步，防止异常值把队列全丢掉。
--queue-blend-steps 4:模型侧 RTC 关闭时，新旧队列替换处前 4 步做平滑。
--max-relative-target 0:关闭 LeRobot 的每步相对目标安全限幅。

client_rtc 主要流程说明：

1. 连接 OpenPI policy server
   通过 websocket 连接本地或远程的 OpenPI 推理服务，例如 127.0.0.1:8001。
2. 初始化 SO101 机械臂和相机
   使用 LeRobot 创建 SO101 follower,并连接 front / wrist 两个相机。
3. 读取当前机器人观测
   从真实机器人读取：
   - 当前关节 state
   - front 图像
   - wrist 图像
   - prompt 任务文本
4. 向 OpenPI server 请求动作 chunk
   server 根据当前 observation 推理，返回一个动作序列，例如 shape=(30, 6)。
5. warmup 首个 chunk
   在机器人真正开始运动前，先请求一次动作，让 JAX / 模型完成编译，避免第一次执行时卡顿。
6. 创建 action queue
   把模型返回的动作 chunk 放进队列,actor 线程会从队列里逐个取动作执行。
7. 启动推理线程
   当 action queue 里的动作快用完时，后台线程会提前请求下一个动作 chunk。
8. 启动执行线程
   actor 线程按照指定 fps,例如 30Hz,连续把动作发送给 SO101。
9. 根据推理延迟丢掉过时动作
   如果一次推理花了 240ms,fps=30,则大约已经过去 8 个动作步。
   所以下一个 chunk 返回后，会丢掉前 8 个动作，从还没过时的位置开始执行。
11. 可选队列平滑
    如果没有开启模型侧 RTC,可以用 queue_blend_steps 在新旧队列切换处做简单线性平滑。
12. steps 60就是向服务器请求60次

python examples/so101_client.py \
  --mode lerobot \
  --lerobot-src /home/xyz/yesen-chen/lerobot/src \
  --host 127.0.0.1 \
  --port 8001 \
  --prompt "Pick up the object and place it into the box" \
  --steps 60 \
  --execute \
  --execute-horizon 30 \
  --fps 30 \
  --max-relative-target 0

  python examples/so101_client_RTC.py \
  --host 127.0.0.1 \
  --port 8001 \
  --prompt "Pick up the object and place it into the box" \
  --max-runtime-s 60 \
  --fps 30 \
  --action-queue-size-to-get-new-actions 22 \
  --rtc-execution-horizon 13 \
  --rtc-max-guidance-weight 20 \
  --rtc-drop-delay-steps -1 \
  --initial-inference-latency-s 0.25 \
  --max-inference-delay-steps 20 \
  --max-relative-target 0 \
  --model-rtc
"""

from __future__ import annotations

import argparse
from collections import deque
import logging
import math
import threading
import time
from typing import Any

import numpy as np
from openpi_client import websocket_client_policy

from so101_client import (
    _action_to_lerobot_dict,
    _clip_actions_to_dataset_range,
    _is_clipped,
    create_lerobot_so101,
    make_lerobot_observation,
)


class LatencyTracker:
    def __init__(self, maxlen: int = 20):
        self._values: deque[float] = deque(maxlen=maxlen)

    def add(self, latency_s: float) -> None:
        self._values.append(float(latency_s))

    def clear(self) -> None:
        self._values.clear()

    def max(self) -> float:
        return max(self._values) if self._values else 0.0


class RobotWrapper:
    def __init__(self, robot: Any, args: argparse.Namespace, resize: int | None):
        self.robot = robot
        self.args = args
        self.resize = resize
        self.lock = threading.Lock()

    def get_openpi_observation(self) -> dict:
        last_error: BaseException | None = None
        for attempt in range(self.args.observation_retries + 1):
            try:
                with self.lock:
                    return make_lerobot_observation(self.robot, self.args, self.resize)
            except (ConnectionError, TimeoutError, OSError) as exc:
                last_error = exc
                if attempt >= self.args.observation_retries:
                    break
                logging.warning(
                    "[ROBOT] observation read failed (%s/%s): %s",
                    attempt + 1,
                    self.args.observation_retries + 1,
                    exc,
                )
                time.sleep(self.args.observation_retry_s)
        raise RuntimeError("Failed to read SO101 observation after retries.") from last_error

    def send_action(self, action: np.ndarray) -> None:
        with self.lock:
            self.robot.send_action(_action_to_lerobot_dict(action))

    def disconnect(self) -> None:
        with self.lock:
            self.robot.disconnect()


class ActionQueue:
    """Queue matching LeRobot RTC semantics.

    ``original_queue`` contains raw model-space actions used as
    debug/reference actions. ``queue`` contains postprocessed robot-space
    actions that can be sent to the robot and are also converted by the server
    into the current model coordinate frame for RTC guidance.
    """

    def __init__(self):
        self.queue: np.ndarray | None = None
        self.original_queue: np.ndarray | None = None
        self.last_index = 0
        self.lock = threading.Lock()

    def get(self) -> np.ndarray | None:
        with self.lock:
            if self.queue is None or self.last_index >= len(self.queue):
                return None
            action = self.queue[self.last_index].copy()
            self.last_index += 1
            return action

    def qsize(self) -> int:
        with self.lock:
            if self.queue is None:
                return 0
            return max(len(self.queue) - self.last_index, 0)

    def get_action_index(self) -> int:
        with self.lock:
            return self.last_index

    def get_left_over(self) -> np.ndarray | None:
        with self.lock:
            if self.queue is None:
                return None
            return self.queue[self.last_index :].copy()

    def snapshot(self) -> tuple[np.ndarray | None, int]:
        with self.lock:
            return None if self.queue is None else self.queue.copy(), self.last_index

    def merge(
        self,
        original_actions: np.ndarray,
        processed_actions: np.ndarray,
        real_delay: int,
        action_index_before_inference: int | None,
    ) -> None:
        original_actions = np.asarray(original_actions, dtype=np.float32)
        processed_actions = np.asarray(processed_actions, dtype=np.float32)
        delay = min(max(int(real_delay), 0), len(processed_actions))
        if delay >= len(processed_actions) and len(processed_actions) > 0:
            logging.warning(
                "[ACTION_QUEUE] delay=%s >= chunk length=%s; keeping the last action to avoid an empty queue.",
                delay,
                len(processed_actions),
            )
            delay = len(processed_actions) - 1

        with self.lock:
            if action_index_before_inference is not None:
                consumed_during_inference = self.last_index - action_index_before_inference
                if consumed_during_inference != delay:
                    logging.info(
                        "[ACTION_QUEUE] consumed=%s latency_delay=%s",
                        consumed_during_inference,
                        delay,
                    )

            self.original_queue = original_actions[delay:].copy()
            self.queue = processed_actions[delay:].copy()
            self.last_index = 0


def _prepare_actions(actions: np.ndarray, no_clip_actions: bool) -> tuple[np.ndarray, bool]:
    if no_clip_actions:
        return actions, False
    return _clip_actions_to_dataset_range(actions)


def _add_rtc_fields(
    obs: dict,
    prev_actions: np.ndarray | None,
    inference_delay: int,
    args: argparse.Namespace,
) -> bool:
    if not args.model_rtc:
        return False
    if prev_actions is None or len(prev_actions) == 0:
        return False

    # Send absolute robot-space targets. The OpenPI policy server converts these
    # through its normal input transform, which is important for SO101 because
    # the model was trained on delta actions relative to the current state.
    obs["rtc/prev_chunk_left_over_actions"] = prev_actions
    obs["rtc/prev_chunk_left_over_length"] = len(prev_actions)
    obs["rtc/inference_delay"] = int(inference_delay)
    obs["rtc/execution_horizon"] = int(args.rtc_execution_horizon)
    obs["rtc/max_guidance_weight"] = float(args.rtc_max_guidance_weight)
    return True


def _blend_replacement_prefix(
    old_actions: np.ndarray | None,
    old_index: int,
    new_actions: np.ndarray,
    blend_steps: int,
) -> np.ndarray:
    if blend_steps <= 0 or old_actions is None:
        return new_actions

    old_leftover = old_actions[old_index:]
    steps = min(blend_steps, len(old_leftover), len(new_actions))
    if steps <= 0:
        return new_actions

    blended = new_actions.copy()
    # Keep the first replacement action close to the old queue, then fade into
    # the new policy chunk. This is a client-side fallback when model-side RTC
    # guidance is disabled.
    weights = np.linspace(1.0, 0.0, steps + 2, dtype=np.float32)[1:-1][:, None]
    blended[:steps] = weights * old_leftover[:steps] + (1.0 - weights) * blended[:steps]
    return blended


def infer_chunk(
    policy: websocket_client_policy.WebsocketClientPolicy,
    robot: RobotWrapper,
    args: argparse.Namespace,
    *,
    prev_actions: np.ndarray | None,
    inference_delay: int,
) -> tuple[np.ndarray, np.ndarray, bool, float, bool]:
    start = time.perf_counter()
    obs = robot.get_openpi_observation()
    model_rtc = _add_rtc_fields(obs, prev_actions, inference_delay, args)

    result = policy.infer(obs)
    elapsed_s = time.perf_counter() - start

    if "raw_actions" not in result:
        raise RuntimeError(
            "Policy server did not return raw_actions. Restart scripts/serve_policy.py from the modified checkout."
        )

    actions = np.asarray(result["actions"], dtype=np.float32)
    raw_actions = np.asarray(result["raw_actions"], dtype=np.float32)
    actions_to_send, clipped = _prepare_actions(actions, args.no_clip_actions)

    first_clipped = _is_clipped(actions[0], actions_to_send[0])
    logging.info(
        "[GET_ACTIONS] model_rtc=%s total_latency=%.0fms raw=%s action=%s first_clipped=%s chunk_clipped=%s",
        model_rtc,
        elapsed_s * 1000,
        raw_actions.shape,
        actions_to_send.shape,
        first_clipped,
        clipped,
    )
    return raw_actions, actions_to_send, clipped, elapsed_s, model_rtc


def warmup_queue(
    policy: websocket_client_policy.WebsocketClientPolicy,
    robot: RobotWrapper,
    action_queue: ActionQueue,
    latency_tracker: LatencyTracker,
    args: argparse.Namespace,
) -> None:
    logging.info("[WARMUP] Requesting first chunk without RTC guidance...")
    initial_raw_actions, initial_processed_actions, _, latency_s, _ = infer_chunk(
        policy,
        robot,
        args,
        prev_actions=None,
        inference_delay=0,
    )
    logging.info("[WARMUP] Non-RTC warmup latency %.0fms ignored for runtime delay tracking.", latency_s * 1000)

    if args.model_rtc and not args.skip_rtc_warmup:
        logging.info("[WARMUP] Compiling/warming model-side RTC before the robot moves...")
        _, _, _, latency_s, _ = infer_chunk(
            policy,
            robot,
            args,
            prev_actions=initial_processed_actions,
            inference_delay=0,
        )
        logging.info("[WARMUP] RTC warmup latency %.0fms ignored for runtime delay tracking.", latency_s * 1000)

    latency_tracker.clear()
    latency_tracker.add(args.initial_inference_latency_s)

    action_queue.merge(
        original_actions=initial_raw_actions,
        processed_actions=initial_processed_actions,
        real_delay=0,
        action_index_before_inference=0,
    )
    logging.info("[WARMUP] Initial queue populated with %s actions.", action_queue.qsize())


def get_actions_loop(
    policy: websocket_client_policy.WebsocketClientPolicy,
    robot: RobotWrapper,
    action_queue: ActionQueue,
    latency_tracker: LatencyTracker,
    shutdown_event: threading.Event,
    args: argparse.Namespace,
) -> None:
    try:
        time_per_step = 1.0 / args.fps
        request_count = 0
        while not shutdown_event.is_set():
            if args.steps > 0 and request_count >= args.steps:
                time.sleep(0.05)
                continue

            if action_queue.qsize() <= args.action_queue_size_to_get_new_actions:
                action_index_before_inference = action_queue.get_action_index()
                prev_actions = action_queue.get_left_over()
                old_queue, old_index = action_queue.snapshot()
                inference_delay = math.ceil(latency_tracker.max() / time_per_step)
                if args.max_inference_delay_steps > 0:
                    inference_delay = min(inference_delay, args.max_inference_delay_steps)

                logging.info(
                    "[GET_ACTIONS] request=%s queue=%s prev_leftover=%s delay_est=%s",
                    request_count,
                    action_queue.qsize(),
                    0 if prev_actions is None else len(prev_actions),
                    inference_delay,
                )

                raw_actions, processed_actions, _, latency_s, _ = infer_chunk(
                    policy,
                    robot,
                    args,
                    prev_actions=prev_actions,
                    inference_delay=inference_delay,
                )
                new_delay = (
                    math.ceil(latency_s / time_per_step)
                    if args.rtc_drop_delay_steps < 0
                    else args.rtc_drop_delay_steps
                )
                if args.max_inference_delay_steps > 0:
                    new_delay = min(new_delay, args.max_inference_delay_steps)
                latency_tracker.add(latency_s)
                if not args.model_rtc:
                    processed_actions = _blend_replacement_prefix(
                        old_queue,
                        old_index,
                        processed_actions,
                        args.queue_blend_steps,
                    )

                if args.rtc_execution_horizon <= new_delay:
                    logging.warning(
                        "[GET_ACTIONS] RTC may be misconfigured: execution_horizon=%s <= delay=%s",
                        args.rtc_execution_horizon,
                        new_delay,
                    )
                if args.action_queue_size_to_get_new_actions < args.rtc_execution_horizon + new_delay:
                    logging.warning(
                        "[GET_ACTIONS] queue threshold may be too low: threshold=%s < execution_horizon + delay=%s",
                        args.action_queue_size_to_get_new_actions,
                        args.rtc_execution_horizon + new_delay,
                    )
                if args.action_queue_size_to_get_new_actions >= len(processed_actions) - new_delay:
                    logging.warning(
                        "[GET_ACTIONS] queue threshold may be too high for this chunk: "
                        "threshold=%s >= chunk_len - delay=%s. This can trigger back-to-back replans.",
                        args.action_queue_size_to_get_new_actions,
                        len(processed_actions) - new_delay,
                    )

                action_queue.merge(
                    raw_actions,
                    processed_actions,
                    new_delay,
                    action_index_before_inference,
                )
                request_count += 1
                logging.info(
                    "[GET_ACTIONS] merged delay=%s queue=%s",
                    new_delay,
                    action_queue.qsize(),
                )
            else:
                time.sleep(args.rtc_poll_s)
    except BaseException:
        logging.exception("[GET_ACTIONS] Fatal error")
        shutdown_event.set()


def actor_loop(
    robot: RobotWrapper,
    action_queue: ActionQueue,
    shutdown_event: threading.Event,
    args: argparse.Namespace,
) -> None:
    action_interval = 1.0 / args.fps
    next_tick = time.perf_counter()
    last_empty_log = 0.0
    executed = 0

    try:
        while not shutdown_event.is_set():
            action = action_queue.get()
            if action is None:
                now = time.perf_counter()
                if now - last_empty_log > 1.0:
                    logging.warning("[ACTOR] action queue empty; waiting for new actions.")
                    last_empty_log = now
                time.sleep(min(args.rtc_poll_s, 0.02))
                next_tick = time.perf_counter()
                continue

            robot.send_action(action)
            executed += 1

            next_tick += action_interval
            sleep_s = next_tick - time.perf_counter()
            if sleep_s > 0:
                time.sleep(sleep_s)
            else:
                next_tick = time.perf_counter()
    except BaseException:
        logging.exception("[ACTOR] Fatal error")
        shutdown_event.set()
    finally:
        logging.info("[ACTOR] stopped after executing %s actions.", executed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--prompt", default="Pick up the object and place it into the box")
    parser.add_argument("--steps", type=int, default=0, help="Max policy chunk requests after warmup. 0 means unlimited.")
    parser.add_argument("--max-runtime-s", type=float, default=30.0)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--resize", type=int, default=224)
    parser.add_argument("--lerobot-src", default="/home/xyz/yesen-chen/lerobot/src")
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
    parser.add_argument("--action-queue-size-to-get-new-actions", type=int, default=20)
    parser.add_argument("--rtc-execution-horizon", type=int, default=10)
    parser.add_argument("--rtc-max-guidance-weight", type=float, default=1.0)
    parser.add_argument("--rtc-drop-delay-steps", type=int, default=-1)
    parser.add_argument("--initial-inference-latency-s", type=float, default=0.25)
    parser.add_argument("--max-inference-delay-steps", type=int, default=20)
    parser.add_argument("--rtc-poll-s", type=float, default=0.005)
    parser.add_argument("--model-rtc", action="store_true")
    parser.add_argument("--queue-blend-steps", type=int, default=4)
    parser.add_argument("--observation-retries", type=int, default=5)
    parser.add_argument("--observation-retry-s", type=float, default=0.2)
    parser.add_argument("--connect-settle-s", type=float, default=1.0)
    parser.add_argument("--skip-rtc-warmup", action="store_true")
    parser.add_argument("--no-clip-actions", action="store_true")
    parser.add_argument("--max-relative-target", type=float, default=0.0)
    args = parser.parse_args()

    resize = None if args.resize == 0 else args.resize

    policy = websocket_client_policy.WebsocketClientPolicy(host=args.host, port=args.port)
    logging.info("Server metadata: %s", policy.get_server_metadata())

    robot = create_lerobot_so101(args)
    wrapped_robot = RobotWrapper(robot, args, resize)
    action_queue = ActionQueue()
    latency_tracker = LatencyTracker()
    shutdown_event = threading.Event()

    try:
        if args.connect_settle_s > 0:
            time.sleep(args.connect_settle_s)
        warmup_queue(policy, wrapped_robot, action_queue, latency_tracker, args)
        logging.warning("EXECUTE is enabled. The robot will move in 3 seconds.")
        time.sleep(3)

        get_actions_thread = threading.Thread(
            target=get_actions_loop,
            args=(policy, wrapped_robot, action_queue, latency_tracker, shutdown_event, args),
            daemon=True,
            name="GetActions",
        )
        actor_thread = threading.Thread(
            target=actor_loop,
            args=(wrapped_robot, action_queue, shutdown_event, args),
            daemon=True,
            name="Actor",
        )

        get_actions_thread.start()
        actor_thread.start()

        start = time.perf_counter()
        while not shutdown_event.is_set():
            if args.max_runtime_s > 0 and time.perf_counter() - start >= args.max_runtime_s:
                logging.info("Reached max runtime %.1fs.", args.max_runtime_s)
                break
            time.sleep(0.25)
    finally:
        shutdown_event.set()
        time.sleep(0.2)
        wrapped_robot.disconnect()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
