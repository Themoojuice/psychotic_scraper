"""python -m corpus <command> [--config config.yaml]"""
from __future__ import annotations

import argparse
import sys

from .config import Config
from .store import Store


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m corpus", description="First-person psychosis/bipolar Reddit corpus")
    ap.add_argument("--config", default="config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check-subs", help="confirm seed subreddits exist (Arctic Shift API)")
    s = sub.add_parser("seed", help="collect posts/comments from the seed subreddits")
    s.add_argument("--backend", choices=["local", "api", "hf"])
    sub.add_parser("label", help="detect first-person diagnosis disclosures")
    h = sub.add_parser("histories", help="pull full Reddit histories of labelled users")
    h.add_argument("--backend", choices=["api", "hf", "local"])
    h.add_argument("--max-authors", type=int, help="override histories.max_authors (0 = everyone)")
    sub.add_parser("export", help="write pseudonymised exports")
    sub.add_parser("status", help="show what's collected so far")
    args = ap.parse_args(argv)

    cfg = Config.load(args.config)
    if args.cmd == "check-subs":
        from .pipeline import check_subs
        check_subs(cfg); return

    store = Store(cfg.db_path)
    try:
        from . import pipeline
        if args.cmd == "seed":
            pipeline.seed(cfg, store, args.backend or cfg.get("seed.backend", "local"))
            pipeline.status(cfg, store)
        elif args.cmd == "label":
            pipeline.label(cfg, store)
        elif args.cmd == "histories":
            m = args.max_authors if args.max_authors is not None else cfg.get("histories.max_authors")
            pipeline.histories(cfg, store, args.backend or cfg.get("histories.backend", "api"), m or None)
        elif args.cmd == "export":
            from .export import export
            export(cfg, store)
        elif args.cmd == "status":
            pipeline.status(cfg, store)
    except KeyboardInterrupt:
        print("\nInterrupted — progress is saved; re-run the same command to resume.", file=sys.stderr)
    finally:
        store.close()


if __name__ == "__main__":
    main()
