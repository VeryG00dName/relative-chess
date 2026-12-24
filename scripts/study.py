#!/usr/bin/env python3
"""Reproducible CPU benchmarks, fresh-weight training, and model comparisons.

Uses only the Python standard library. Raw runs and machine-readable summaries
are saved together; a successful training run is not called a strength gain.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parents[1]


# One place for build/binary locations; every active script resolves through here.
DEFAULT_TARGET_DIR = "/tmp/relative-chess-rust-eval-target"
DEFAULT_APEIRON_TARGET_DIR = "/tmp/relative-chess-apeiron-target"


def binary_path() -> str:
    target = Path(os.environ.get("CARGO_TARGET_DIR", DEFAULT_TARGET_DIR))
    return (target / "release" / "relative-chess").as_posix()


def apeiron_binary() -> str:
    """Pinned external evaluation opponent (built by scripts/setup_apeiron.sh)."""
    target = Path(os.environ.get("APEIRON_TARGET_DIR", DEFAULT_APEIRON_TARGET_DIR))
    return (target / "release" / "sprt").as_posix()


def rules_probe_binary() -> str:
    target = Path(os.environ.get("APEIRON_TARGET_DIR", DEFAULT_APEIRON_TARGET_DIR))
    return (target / "release" / "relative-chess-rules-probe").as_posix()


class Engine:
    def __init__(self, binary: str, model: str | None = None):
        command = (["wsl.exe", "-d", "Ubuntu", "--exec", binary, "protocol"]
                   if os.name == "nt" and binary.startswith("/") else [binary, "protocol"])
        if model and model != "baseline":
            command += ["--model", model]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, text=True, encoding="utf-8", cwd=ROOT)
        # Self-play lanes share one referee process; a request/response pair
        # must not interleave with another thread's.
        self.lock = threading.Lock()

    def request(self, path: str, **kwargs):
        message = json.dumps({"path": "/api/" + path, **kwargs}) + "\n"
        with self.lock:
            self.process.stdin.write(message)
            self.process.stdin.flush()
            line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"Engine exited: {self.process.poll()}")
        result = json.loads(line)
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait(timeout=5)


def require(condition, message: str):
    """Runtime check that, unlike `assert`, survives `python -O`.

    Controllers and the watchdog use these as safety gates, so they must not
    be optimisable away."""
    if not condition:
        raise RuntimeError(message)


def write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8", newline="\n")


def benchmark(args):
    engine = Engine(args.binary, args.model)
    try:
        presets = engine.request("presets")["presets"]
        variants = {
            "progressive": {"widening_base": 4, "widening_scale": 1.5},
            "legacy_progressive": {"tactical_refinement": False},
            "local_reply_progressive": {"sliding_refinement": False},
            "full_slider_progressive": {"fast_slider_legality": False},
            "full_mate_progressive": {"fast_mate_verification": False},
            "forcing_progressive": {"forcing_first": True},
            "eager_progressive": {"widening_base": 4, "widening_scale": 1.5, "lazy_expansion": False},
            "broad": {"widening_base": 256, "widening_scale": 16.0},
            "ungrouped_progressive": {"widening_base": 4, "widening_scale": 1.5, "group": False},
            "alpha_beta_24": {"mode": "alpha_beta", "alpha_width": 24, "alpha_depth": 6},
        }
        rows = []
        for preset in presets:
            for name, variant in variants.items():
                for repeat in range(args.repeats):
                    config = {"simulations": args.nodes, "milliseconds": args.ms,
                              "seed": 42 + repeat, "tactical_refinement": True, "fast_slider_legality": True,
                              "fast_mate_verification": True, "forcing_first": False, **variant}
                    result = engine.request("analyze", position=preset["position"], config=config)
                    success = None
                    if preset["id"] in ("million", "trillion"):
                        success = result["best_move"]["to"] == preset["position"]["pieces"][3]["at"]
                    elif preset["id"] == "mate":
                        next_position = engine.request("play", position=preset["position"], mv=result["best_move"])
                        success = next_position["status"]["state"] == "checkmate"
                    rows.append({"preset": preset["id"], "variant": name, "seed": 42 + repeat,
                                 "tactical_success": success, "result": result})
                    print(f'{preset["id"]:10} {name:24} '
                          f'{result["stats"]["elapsed_ms"]:8.2f} ms '
                          f'{result["stats"]["root_actions"]:4} relative / '
                          f'{result["stats"]["root_expanded"]:3} explored', flush=True)
        # Hold every feature except geometric separation constant.
        base = next(p for p in presets if p["id"] == "million")["position"]
        scaling = []
        for distance in [1000, 1_000_000, 1_000_000_000_000, 1_000_000_000_000_000_000]:
            pos = json.loads(json.dumps(base))
            pos["pieces"][3]["at"]["y"] = str(distance)
            result = engine.request("analyze", position=pos,
                                    config={"simulations": args.nodes, "milliseconds": args.ms, "tactical_refinement": True,
                                            "fast_slider_legality": True})
            scaling.append({"distance": str(distance), "result": result})
        report = {"configuration": vars(args), "runs": rows, "distance_scaling": scaling,
                  "interpretation": "Small correctness/performance study; no Elo or superhuman-strength claim."}
        write(Path(args.output), report)
        summary = []
        for row in rows:
            stats = row["result"]["stats"]
            summary.append({"position": row["preset"], "variant": row["variant"],
                            "actions": stats["root_actions"], "expanded": stats["root_expanded"],
                            "nodes": stats["nodes"], "ms": round(stats["elapsed_ms"], 2),
                            "generation_ms": round(stats["candidate_ms"], 2),
                            "ranking_ms": round(stats["ranking_ms"], 2),
                            "tactical_success": row["tactical_success"]})
        write(Path(args.output).with_name("benchmark-summary.json"), summary)
    finally:
        engine.close()


def learn(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    model = out / "initial.json"
    subprocess.run([args.binary, "init-model", "--seed", str(args.seed), "--output", str(model)], check=True, cwd=ROOT)
    reports = []
    datasets = []
    for iteration in range(args.iterations):
        dataset = out / f"selfplay-{iteration:02}.jsonl"
        command = [args.binary, "selfplay", "--model", str(model), "--games", str(args.games),
                   "--nodes", str(args.nodes), "--ms", str(args.ms), "--plies", str(args.plies),
                   "--seed", str(args.seed + iteration), "--output", str(dataset)]
        selfplay = json.loads(subprocess.check_output(command, cwd=ROOT, text=True))
        datasets.append(dataset)
        replay = out / "replay.jsonl"
        with replay.open("w", encoding="utf-8") as file:
            for data in datasets[-4:]:
                file.write(data.read_text(encoding="utf-8"))
        next_model = out / f"model-{iteration:02}.json"
        command = [args.binary, "train", "--model", str(model), "--data", str(replay),
                   "--epochs", str(args.epochs), "--rate", str(args.rate),
                   "--seed", str(args.seed + iteration), "--output", str(next_model)]
        training = json.loads(subprocess.check_output(command, cwd=ROOT, text=True))
        reports.append({"iteration": iteration, "selfplay": selfplay, "training": training})
        write(out / "learning-report.json", reports)
        model = next_model
    print(json.dumps({"model": str(model), "report": str(out / "learning-report.json")}, indent=2))


def arena(args):
    engines = {"a": Engine(args.binary, args.a_model), "b": Engine(args.binary, args.b_model)}
    rng = random.Random(args.seed)
    try:
        presets = engines["a"].request("presets")["presets"]
        # Non-tactical starts are perturbed by shared random legal opening moves.
        bases = [p for p in presets if p["id"] in ("classical", "open", "check")]
        results = []
        paired_position = None
        for game in range(args.games):
            if game % 2 == 0:
                base = bases[(game // 2) % len(bases)]
                paired_position = json.loads(json.dumps(base["position"]))
                for _ in range(2 + game // 2 % 3):
                    moves = engines["a"].request("moves", position=paired_position)["set"]["actions"]
                    if not moves:
                        break
                    moved = engines["a"].request("play", position=paired_position, mv=rng.choice(moves)["mv"])
                    paired_position = moved["position"]
                    if moved["status"]["state"] != "playing":
                        break
            position = json.loads(json.dumps(paired_position))
            white = "a" if game % 2 == 0 else "b"
            names = {"white": white, "black": "b" if white == "a" else "a"}
            moves_played = []
            result = {"game": game, "white": names["white"], "black": names["black"],
                      "winner": None, "termination": "ply_limit", "plies": 0}
            for ply in range(args.plies):
                name = names[position["turn"]]
                analysis = engines[name].request("analyze", position=position,
                                                config={"simulations": args.nodes, "milliseconds": args.ms,
                                                        "seed": args.seed + ply,
                                                        "forcing_first": args.a_forcing_first if name == 'a' else args.b_forcing_first})
                if analysis["status"]["state"] != "playing":
                    status = analysis["status"]
                    result.update(winner=names.get(status["winner"]), termination=status["reason"], plies=ply)
                    break
                mv = analysis["best_move"]
                moved = engines[name].request("play", position=position, mv=mv)
                position = moved["position"]
                moves_played.append(mv)
                result["plies"] = ply + 1
                if moved["status"]["state"] != "playing":
                    status = moved["status"]
                    result.update(winner=names.get(status["winner"]), termination=status["reason"])
                    break
            result["moves"] = moves_played
            result["final_position"] = position
            results.append(result)
            summary = {"a_wins": sum(r["winner"] == "a" for r in results),
                       "b_wins": sum(r["winner"] == "b" for r in results),
                       "draws": sum(r["winner"] is None and r["termination"] != "ply_limit" for r in results),
                       "truncated": sum(r["termination"] == "ply_limit" for r in results)}
            write(Path(args.output), {"configuration": vars(args), "summary": summary, "games": results,
                                      "interpretation": "Paired exploratory matches. Ply-limit truncations are not counted as draws; sample is too small for Elo."})
            print(f"game {game + 1}: {result['termination']}, winner={result['winner']}", flush=True)
    finally:
        for engine in engines.values():
            engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["benchmark", "learn", "arena"])
    parser.add_argument("--binary", default=binary_path())
    parser.add_argument("--output", default=str(ROOT / "runs" / "benchmark.json"))
    parser.add_argument("--nodes", type=int, default=256)
    parser.add_argument("--ms", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--model")
    parser.add_argument("--a-model", default="baseline")
    parser.add_argument("--b-model", default="baseline")
    parser.add_argument("--a-forcing-first", action="store_true")
    parser.add_argument("--b-forcing-first", action="store_true")
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--games", type=int, default=6)
    parser.add_argument("--plies", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--rate", type=float, default=0.003)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    {"benchmark": benchmark, "learn": learn, "arena": arena}[args.command](args)


if __name__ == "__main__":
    main()
