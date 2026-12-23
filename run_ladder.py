"""GenNet-4M official Generals.io ladder & private-room bot client.

Zero-node pure Python client speaking Engine.IO v4 / Socket.IO v4 directly to
bot.generals.io (default) or generals.io (public server with user_id + bot_key).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import signal
import ssl
import sys
import threading
import time
from pathlib import Path
from typing import Any

from gennet import Agent

ROOT = Path(__file__).resolve().parent

ENDPOINTS = {
    "bot": {
        "ws": "wss://botws.generals.io/socket.io/?EIO=4&transport=websocket",
        "http": "https://botws.generals.io/socket.io/?EIO=4&transport=polling",
        "web": "https://bot.generals.io",
    },
    "na": {
        "ws": "wss://ws.generals.io/socket.io/?EIO=4&transport=websocket",
        "http": "https://ws.generals.io/socket.io/?EIO=4&transport=polling",
        "web": "https://generals.io",
    },
}


def apply_patch(old: list[int], diff: list[int]) -> list[int]:
    """Decode Generals.io incremental array diff."""
    out: list[int] = []
    i = 0
    n = len(diff)
    while i < n:
        matching = diff[i]
        if matching > 0:
            start = len(out)
            out.extend(old[start : start + matching])
        i += 1
        if i < n:
            mismatching = diff[i]
            if mismatching > 0:
                out.extend(diff[i + 1 : i + 1 + mismatching])
                i += mismatching
        i += 1
    return out


class OnlineGameDecoder:
    """Convert raw Generals.io server updates into GenNet standard view dicts."""

    def __init__(self, start_data: dict[str, Any]):
        self.start_data = start_data
        self.my_real_idx: int = int(start_data["playerIndex"])
        self.usernames: list[str] = list(start_data.get("usernames") or [])
        self.replay_id: str = str(start_data.get("replay_id") or "")
        self.num_players: int = max(2, len(self.usernames))
        # Preserve exact 0/1 seat parity in 1v1 so (t + seat) % 2 matches training.
        self.is_duel: bool = self.num_players == 2 and self.my_real_idx in (0, 1)
        self.my_seat: int = self.my_real_idx if self.is_duel else 0
        self.map_arr: list[int] = []
        self.cities: list[int] = []
        self.frame_count: int = 0
        self.last_server_turn: int | None = None

    def update(self, data: dict[str, Any]) -> tuple[dict[str, Any], int, int]:
        self.map_arr = apply_patch(self.map_arr, data.get("map_diff") or [])
        self.cities = apply_patch(self.cities, data.get("cities_diff") or [])
        width = int(self.map_arr[0])
        height = int(self.map_arr[1])
        size = width * height

        city_set = set(self.cities)
        general_owner: dict[int, int] = {}
        for p_idx, pos in enumerate(data.get("generals") or []):
            if pos is not None and pos >= 0:
                general_owner[int(pos)] = p_idx

        tiles: list[dict[str, Any]] = [None] * size  # type: ignore[list-item]
        for idx in range(size):
            army = int(self.map_arr[2 + idx])
            ter = int(self.map_arr[2 + size + idx])
            if ter == -3:
                tiles[idx] = {"visible": False, "type": "fog"}
            elif ter == -4:
                tiles[idx] = {"visible": False, "type": "obstacle"}
            elif ter == -2:
                tiles[idx] = {"visible": True, "type": "mountain", "owner": -1, "army": 0}
            else:
                if ter < 0:
                    owner = -1
                elif self.is_duel:
                    owner = ter
                else:
                    owner = 0 if ter == self.my_real_idx else 1

                if idx in general_owner:
                    t_kind = "general"
                elif idx in city_set:
                    t_kind = "city"
                else:
                    t_kind = "land"
                tiles[idx] = {"visible": True, "type": t_kind, "owner": owner, "army": army}

        my_army = my_land = opp_army = opp_land = 0
        for s in data.get("scores") or []:
            if s.get("i") == self.my_real_idx:
                my_army = int(s.get("total", 0))
                my_land = int(s.get("tiles", 0))
            elif not s.get("dead", False):
                t_army = int(s.get("total", 0))
                t_land = int(s.get("tiles", 0))
                if t_army > opp_army or (t_army == opp_army and t_land > opp_land):
                    opp_army = t_army
                    opp_land = t_land

        server_turn = int(data.get("turn", self.frame_count))
        dropped = 0
        if self.last_server_turn is not None and server_turn > self.last_server_turn + 1:
            dropped = server_turn - self.last_server_turn - 1
        self.last_server_turn = server_turn

        tick = self.frame_count
        self.frame_count += 1
        view = {
            "width": width,
            "height": height,
            "player": self.my_seat,
            "tick": tick,
            "tiles": tiles,
            "scores": [
                {"player": self.my_seat, "army": my_army, "land": my_land},
                {"player": 1 - self.my_seat, "army": opp_army, "land": opp_land},
            ],
        }
        return view, server_turn, dropped


def fmt_action(action: dict[str, Any], width: int) -> str:
    if action.get("kind") != "move":
        return str(action.get("kind", "wait"))
    r1, c1 = divmod(int(action["from"]), width)
    r2, c2 = divmod(int(action["to"]), width)
    tag = "[H]" if action.get("half") else ""
    return f"({r1},{c1})->({r2},{c2}){tag}"


class GeneralsLadderClient:
    def __init__(self, cfg: dict[str, Any], agent: Agent):
        self.cfg = cfg
        self.agent = agent
        self.server = cfg["server"]
        self.ep = ENDPOINTS[self.server]
        self.user_id: str = cfg["user_id"]
        self.bot_key: str | None = cfg["bot_key"] or None
        self.username: str = cfg["username"]
        if self.server == "bot" and not self.username.startswith("[Bot]"):
            self.username = f"[Bot] {self.username}"

        self.mode: str = cfg["mode"]
        self.room: str = cfg.get("room") or ""
        self.force_start: bool = not cfg.get("no_force_start", False)
        self.once: bool = bool(cfg.get("once", False))
        self.quiet: bool = bool(cfg.get("quiet", False))
        self.requeue_delay: float = float(cfg.get("requeue_delay", 3.0))
        self.base_seed: int = int(cfg.get("seed", 42))

        self.ws = None
        self.ws_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.connected_ns = False
        self.username_ready = False
        self.in_game = False
        self.move_id = 1
        self.decoder: OnlineGameDecoder | None = None
        self.games_played = 0
        self.wins = 0
        self.losses = 0
        self._last_register_retry = 0.0
        self._force_thread: threading.Thread | None = None
        self._force_stop = threading.Event()
        self._hb_stop = threading.Event()

    def _raw_send(self, text: str) -> None:
        with self.ws_lock:
            if self.ws is not None:
                self.ws.send(text)

    def emit(self, event: str, *args: Any) -> None:
        payload = "42" + json.dumps([event, *args], separators=(",", ":"))
        self._raw_send(payload)

    def _start_heartbeat(self) -> None:
        self._hb_stop.clear()

        def loop() -> None:
            while not self._hb_stop.wait(20.0):
                if self.stop_event.is_set():
                    break
                try:
                    self._raw_send("2")
                except Exception:
                    break

        threading.Thread(target=loop, daemon=True).start()

    def _start_force_start_loop(self) -> None:
        if not self.force_start or self.mode != "private":
            return
        self._force_stop.clear()

        def loop() -> None:
            if self._force_stop.wait(1.0):
                return
            while not self._force_stop.is_set() and not self.stop_event.is_set():
                if not self.in_game:
                    try:
                        self.emit("set_force_start", self.room, True)
                    except Exception:
                        break
                if self._force_stop.wait(3.0):
                    break

        self._force_thread = threading.Thread(target=loop, daemon=True)
        self._force_thread.start()

    def _stop_force_start_loop(self) -> None:
        self._force_stop.set()

    def _connect_once(self) -> bool:
        """Open one Socket.IO session. Returns True if exited cleanly (--once or stop)."""
        import requests
        import websocket

        self.connected_ns = False
        self.username_ready = False
        self.in_game = False
        self.decoder = None

        ws_url = self.ep["ws"]
        upgrading = False
        try:
            t0 = time.perf_counter()
            r = requests.get(f"{self.ep['http']}&t={int(time.time() * 1000)}", timeout=10)
            r.raise_for_status()
            rtt_ms = (time.perf_counter() - t0) * 1000
            raw_text = r.text.lstrip("0123456789")
            open_info = json.loads(raw_text)
            sid = open_info.get("sid")
            if sid:
                requests.post(
                    f"{self.ep['http']}&t={int(time.time() * 1000)}&sid={sid}",
                    data="40",
                    timeout=10,
                )
                ws_url = f"{self.ep['ws']}&sid={sid}"
                upgrading = True
                print(f"[连接] 握手成功 ({self.server}) RTT={rtt_ms:.0f}ms", flush=True)
        except Exception as exc:
            print(f"[连接] Polling 预握手跳过 ({exc})，尝试直连 WebSocket...", flush=True)

        ws = websocket.create_connection(
            ws_url,
            timeout=35,
            sslopt={"cert_reqs": ssl.CERT_REQUIRED},
        )
        self.ws = ws
        self._start_heartbeat()

        if upgrading:
            self._raw_send("2probe")

        try:
            while not self.stop_event.is_set():
                try:
                    raw = ws.recv()
                except websocket.WebSocketTimeoutException:
                    self._raw_send("2")
                    continue
                if not raw:
                    break
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="ignore")
                should_exit = self._handle_message(raw)
                if should_exit:
                    return True
        finally:
            self._hb_stop.set()
            self._stop_force_start_loop()
            with self.ws_lock:
                try:
                    ws.close()
                except Exception:
                    pass
                self.ws = None
        return self.stop_event.is_set()

    def _on_namespace_ready(self) -> None:
        if self.connected_ns:
            return
        self.connected_ns = True
        print(f"[身份] 命名空间已就绪，注册昵称: {self.username} (server={self.server})", flush=True)
        self.emit("set_username", self.user_id, self.username, self.bot_key)
        self.emit("stars_and_rank", self.user_id, self.bot_key)

        def fallback_join() -> None:
            time.sleep(2.0)
            if not self.username_ready and not self.stop_event.is_set():
                self.username_ready = True
                self._join_lobby()

        threading.Thread(target=fallback_join, daemon=True).start()

    def _join_lobby(self) -> None:
        if self.stop_event.is_set() or self.ws is None:
            return
        if self.mode == "1v1":
            print("[匹配] 正在加入 1v1 天梯队列...", flush=True)
            self.emit("join_1v1", self.user_id, self.bot_key)
        else:
            print(f"[房间] 正在加入私人房: {self.ep['web']}/games/{self.room}", flush=True)
            self.emit("join_private", self.room, self.user_id, self.bot_key)
            self._start_force_start_loop()

    def _handle_message(self, raw: str) -> bool:
        if raw == "3probe":
            self._raw_send("5")
            self._on_namespace_ready()
            return False
        if raw == "2":
            self._raw_send("3")
            return False
        if raw == "3":
            return False
        if raw.startswith("0"):
            self._raw_send("40")
            return False
        if raw.startswith("40"):
            self._on_namespace_ready()
            return False
        if raw == "41":
            print("[连接] 服务端关闭了命名空间 (41)", flush=True)
            return False
        if not raw.startswith("42"):
            return False

        try:
            payload = json.loads(raw[2:])
        except json.JSONDecodeError:
            return False
        if not isinstance(payload, list) or not payload:
            return False

        event = payload[0]
        args = payload[1:]

        if event == "gio_error":
            msg = str(args[0] if args else "")
            print(f"[Server gio_error] {msg}", flush=True)
            if "username" in msg.lower() and (time.time() - self._last_register_retry > 1.5):
                self._last_register_retry = time.time()
                self.username_ready = False
                self._stop_force_start_loop()
                self.emit("set_username", self.user_id, self.username, self.bot_key)
            return False

        if event == "error_set_username":
            err_msg = str(args[0] if args else "")
            if err_msg:
                print(f"[昵称提示] {err_msg}", flush=True)
            else:
                print(f"[昵称就绪] {self.username}", flush=True)
            if not self.username_ready:
                self.username_ready = True
                self._join_lobby()
            return False

        if event == "stars":
            stars = args[0] if args else None
            if isinstance(stars, dict):
                print(f"[天梯星级] 1v1={stars.get('duel', '?')} | FFA={stars.get('ffa', '?')}", flush=True)
            return False

        if event == "queue_update":
            if self.mode == "1v1":
                if not self.quiet:
                    print("[匹配] 等待对手加入 1v1...", flush=True)
            else:
                q = args[0] if args and isinstance(args[0], dict) else {}
                names = [n for n in (q.get("usernames") or []) if n]
                num_p = q.get("numPlayers", q.get("num_players", len(names)))
                force = q.get("numForce", q.get("num_force", 0))
                print(f"[房间 {self.room}] 玩家({num_p}): {names} | ForceStart: {force}/{num_p}", flush=True)
            return False

        if event == "game_start":
            self._stop_force_start_loop()
            data = args[0] if args and isinstance(args[0], dict) else {}
            self.in_game = True
            self.move_id = 1
            self.decoder = OnlineGameDecoder(data)
            match_seed = self.base_seed + self.games_played * 9973 + random.randint(0, 999)
            self.agent.reset(seed=match_seed)
            seat_name = "绿方(0)" if self.decoder.my_seat == 0 else "红方(1)"
            opps = [u for i, u in enumerate(self.decoder.usernames) if i != self.decoder.my_real_idx]
            print(
                f"\n[开局 #{self.games_played + 1}] 对手={opps} | 我方={seat_name} | "
                f"回放={self.ep['web']}/replays/{self.decoder.replay_id}",
                flush=True,
            )
            return False

        if event == "game_update":
            if not self.in_game or self.decoder is None or not args:
                return False
            view, srv_turn, dropped = self.decoder.update(args[0])
            if dropped > 0:
                print(f"[警告] 网络抖动跳过 {dropped} 拍 (srv_turn={srv_turn})，已保持连续帧防崩", flush=True)
            if view["width"] > 24 or view["height"] > 24:
                if view["tick"] == 0:
                    print(
                        f"[警告] 本局地图 {view['width']}x{view['height']} 超出 GenNet 24x24 上限，本局将保持等待",
                        flush=True,
                    )
                return False

            t0 = time.perf_counter()
            action = self.agent.decide(view)
            dt_ms = (time.perf_counter() - t0) * 1000

            if action.get("kind") == "move":
                self.emit("attack", int(action["from"]), int(action["to"]), bool(action["half"]), self.move_id)
                self.move_id += 1

            if not self.quiet and (view["tick"] <= 5 or view["tick"] % 20 == 0):
                s_me, s_opp = view["scores"][0], view["scores"][1]
                print(
                    f"  t={view['tick']:4d} (srv {srv_turn:4d}) | {fmt_action(action, view['width']):<18} | "
                    f"地 {s_me['land']:3d}:{s_opp['land']:3d} 兵 {s_me['army']:4d}:{s_opp['army']:4d} | {dt_ms:4.1f}ms",
                    flush=True,
                )
            return False

        if event in ("game_won", "game_lost"):
            won = event == "game_won"
            self.in_game = False
            self.games_played += 1
            if won:
                self.wins += 1
            else:
                self.losses += 1
            replay_url = f"{self.ep['web']}/replays/{self.decoder.replay_id}" if self.decoder else ""
            ticks = self.decoder.frame_count if self.decoder else 0
            print(
                f"[终局 #{self.games_played}] {'胜利 WIN' if won else '失败 LOSS'} | "
                f"总帧={ticks} | 累计战绩 {self.wins}W-{self.losses}L | {replay_url}\n",
                flush=True,
            )
            self.emit("leave_game")
            if self.once:
                return True
            print(f"[排队] {self.requeue_delay:.1f}s 后自动进入下一局...", flush=True)
            time.sleep(self.requeue_delay)
            self._join_lobby()
            return False

        return False

    def run(self) -> None:
        backoff = 3.0
        while not self.stop_event.is_set():
            try:
                done = self._connect_once()
                if done or self.once or self.stop_event.is_set():
                    break
                backoff = 3.0
            except KeyboardInterrupt:
                self.stop_event.set()
                break
            except Exception as exc:
                print(f"[断线] 连接异常: {exc}", flush=True)
                if self.once:
                    raise
            if not self.stop_event.is_set():
                print(f"[重连] {backoff:.0f}s 后尝试重新连接...", flush=True)
                if self.stop_event.wait(backoff):
                    break
                backoff = min(backoff * 1.5, 15.0)


def load_config(args: argparse.Namespace) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "user_id": "",
        "bot_key": "",
        "username": "[Bot] GenNet",
        "server": "bot",
        "mode": "1v1",
        "room": "",
        "weights": "",
        "greedy": False,
        "once": False,
        "no_force_start": False,
        "quiet": False,
        "requeue_delay": 3.0,
        "seed": 42,
    }
    config_path = Path(args.config) if args.config else ROOT / "config.json"
    if config_path.is_file():
        file_cfg = json.loads(config_path.read_text(encoding="utf-8"))
        cfg.update({k: v for k, v in file_cfg.items() if v is not None})

    # Environment overrides config.json
    if os.environ.get("GENERALS_USER_ID"):
        cfg["user_id"] = os.environ["GENERALS_USER_ID"].strip()
    if os.environ.get("GENERALS_BOT_KEY"):
        cfg["bot_key"] = os.environ["GENERALS_BOT_KEY"].strip()
    if os.environ.get("GENERALS_USERNAME"):
        cfg["username"] = os.environ["GENERALS_USERNAME"].strip()

    # CLI flags override everything
    for field in ("user_id", "bot_key", "username", "server", "mode", "room", "weights"):
        val = getattr(args, field, None)
        if val is not None:
            cfg[field] = val
    if args.greedy:
        cfg["greedy"] = True
    if args.once:
        cfg["once"] = True
    if args.no_force_start:
        cfg["no_force_start"] = True
    if args.quiet:
        cfg["quiet"] = True
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.requeue_delay is not None:
        cfg["requeue_delay"] = args.requeue_delay

    # Strip placeholder values
    if cfg["user_id"] in ("", "YOUR_USER_ID_HERE"):
        cfg["user_id"] = ""
    if cfg["bot_key"] in ("", "YOUR_BOT_KEY_HERE"):
        cfg["bot_key"] = ""

    return cfg


def run_self_test(weights_path: str | None) -> None:
    print("[自检] 1/3 加载 GenNet-4M 权重并执行 JAX JIT 预热...", flush=True)
    t0 = time.perf_counter()
    agent = Agent(seed=42, greedy=False, weights_path=weights_path or None)
    r0 = agent.warmup()
    assert r0 == {"kind": "wait"}, f"Unexpected warmup action: {r0}"
    print(f"[自检] 预热成功，耗时 {(time.perf_counter() - t0):.2f}s", flush=True)

    print("[自检] 2/3 验证 apply_patch 与 OnlineGameDecoder 1v1 解码...", flush=True)
    w, h = 19, 19
    size = w * h
    armies = [0] * size
    terrain = [-3] * size
    for idx in (160, 161, 162, 179, 181, 198, 199, 200):
        terrain[idx] = -1
    terrain[180] = 1
    armies[180] = 5
    full_map = [w, h] + armies + terrain

    decoder = OnlineGameDecoder({"playerIndex": 1, "usernames": ["Opp", "[Bot] GenNet"], "replay_id": "selftest"})
    view0, turn0, drop0 = decoder.update(
        {
            "turn": 1,
            "map_diff": [0, len(full_map), *full_map],
            "cities_diff": [],
            "generals": [-1, 180],
            "scores": [{"i": 0, "total": 5, "tiles": 1, "dead": False}, {"i": 1, "total": 5, "tiles": 1, "dead": False}],
        }
    )
    assert view0["player"] == 1 and view0["tick"] == 0 and turn0 == 1 and drop0 == 0

    print("[自检] 3/3 验证多帧推理延迟与合法动作输出...", flush=True)
    t1 = time.perf_counter()
    act0 = agent.decide(view0)
    ms0 = (time.perf_counter() - t1) * 1000
    assert act0["kind"] in ("wait", "move"), f"Invalid action: {act0}"

    # Simulate a 1-turn network drop (turn 1 -> turn 3) and ensure tick remains contiguous
    view1, turn1, drop1 = decoder.update(
        {
            "turn": 3,
            "map_diff": [len(full_map)],
            "cities_diff": [],
            "generals": [-1, 180],
            "scores": [{"i": 0, "total": 6, "tiles": 1, "dead": False}, {"i": 1, "total": 6, "tiles": 1, "dead": False}],
        }
    )
    assert view1["tick"] == 1 and turn1 == 3 and drop1 == 1
    act1 = agent.decide(view1)
    assert act1["kind"] in ("wait", "move")
    print(f"[自检] 全部通过！单帧稳态耗时={ms0:.1f}ms | 示例动作={fmt_action(act0, w)}", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="GenNet-4M Generals.io 官方天梯 / 私人房对战客户端")
    ap.add_argument("--config", default=None, help="配置文件路径（默认读取同目录 config.json）")
    ap.add_argument("--user-id", dest="user_id", default=None, help="Generals.io user_id")
    ap.add_argument("--bot-key", dest="bot_key", default=None, help="Generals.io bot_key（正式服天梯必填，bot服可留空）")
    ap.add_argument("--username", default=None, help="显示名称（bot服自动加 [Bot] 前缀）")
    ap.add_argument("--server", choices=["bot", "na"], default=None, help="服务器：bot (bot.generals.io) 或 na (generals.io 正式服)")
    ap.add_argument("--mode", choices=["1v1", "private"], default=None, help="对战模式：1v1 天梯（默认）或 private 私人房")
    ap.add_argument("--room", default=None, help="私人房房间号（仅 --mode private 时需要）")
    ap.add_argument("--weights", default=None, help="可选：自定义 GenNet-4M .npz 权重路径（默认三师兄 98%% 权重）")
    ap.add_argument("--greedy", action="store_true", help="使用贪心解码（默认按策略概率采样，推荐不加此项）")
    ap.add_argument("--once", action="store_true", help="只打一局后自动退出（默认循环连打）")
    ap.add_argument("--no-force-start", action="store_true", help="私人房不自动点 Force Start")
    ap.add_argument("--quiet", action="store_true", help="减少逐帧日志输出")
    ap.add_argument("--seed", type=int, default=None, help="基础随机种子（默认 42）")
    ap.add_argument("--requeue-delay", type=float, default=None, help="每局结束后重新排队等待秒数（默认 3.0）")
    ap.add_argument("--self-test", action="store_true", help="离线自检权重、协议解码与推理（不联网）")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args)

    if args.self_test:
        run_self_test(cfg.get("weights"))
        return

    if not cfg["user_id"]:
        if sys.stdin.isatty():
            cfg["user_id"] = input("请输入 user_id: ").strip()
            if not cfg["bot_key"]:
                cfg["bot_key"] = input("请输入 bot_key (bot服测试可直接回车跳过): ").strip()
        if not cfg["user_id"]:
            sys.exit("错误：必须提供 user_id（通过 --user-id、config.json 或环境变量 GENERALS_USER_ID）。")

    if cfg["server"] == "na" and not cfg["bot_key"]:
        print("[提示] 当前选择了正式服 (na) 但未填 bot_key；若正式服拒绝连接，请补充 --bot-key。", flush=True)
    if cfg["mode"] == "private" and not cfg["room"]:
        sys.exit("错误：--mode private 必须指定 --room <房间号>。")

    print("[启动] 正在加载 GenNet-4M 并预热 JAX（约 3~5 秒）...", flush=True)
    t0 = time.perf_counter()
    agent = Agent(seed=cfg["seed"], greedy=cfg["greedy"], weights_path=cfg["weights"] or None)
    agent.warmup()
    print(f"[就绪] 模型预热完成 ({time.perf_counter() - t0:.2f}s)，准备连接服务器...", flush=True)

    client = GeneralsLadderClient(cfg, agent)

    def _on_sig(signum, frame):
        print("\n[退出] 收到中断信号，正在安全断开...", flush=True)
        client.stop_event.set()

    signal.signal(signal.SIGINT, _on_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_sig)

    client.run()


if __name__ == "__main__":
    main()
