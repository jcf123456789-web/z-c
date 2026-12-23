"""One JSON line per view, one JSON line per action."""
import argparse
import json
import sys
from . import Agent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--weights", default=None, help="Optional path to a GenNet-4M .npz checkpoint")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    agent = Agent(args.seed, args.greedy, weights_path=args.weights)
    if args.smoke:
        result = agent.warmup()
        if result != {"kind": "wait"}:
            raise RuntimeError(result)
        print("GenNet-4M OK")
        return
    for line in sys.stdin:
        try:
            view = json.loads(line)
            if view.get("reset"):
                agent.reset()
                result = {"ready": True}
            else:
                result = agent.decide(view)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            result = {"error": str(exc)}
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
