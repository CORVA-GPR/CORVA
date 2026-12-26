"""Fixed host evaluator process; never executes workspace programs."""
import argparse
import json
from pathlib import Path

from .resources import atomic_json
from .runtime import VisualObserver


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--evaluate-only",action="store_true")
    args=parser.parse_args()
    config=json.loads(Path(args.config).read_text())
    observer=VisualObserver(config,config["workspace"])
    result=observer.evaluate() if args.evaluate_only else observer.observe()
    atomic_json(args.output,result)


if __name__=="__main__": main()
