from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import uvicorn

from .config import AppConfig, RoiConfig, StreamConfig, load_config
from .server import create_app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="breath-vis",
        description="Local Eulerian luma breathing-motion visualizer for video streams.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to YAML config file (or set BREATH_VIS_CONFIG env var).",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Quick single-stream override: RTSP URL, local video path, or synthetic://breathing",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run with the built-in synthetic 24 BPM IR demo stream.",
    )
    parser.add_argument("--host", type=str, default=None, help="Bind host override.")
    parser.add_argument("--port", type=int, default=None, help="Bind port override.")
    parser.add_argument(
        "--no-loop",
        action="store_true",
        help="Disable looping when playing a local video file via --source.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = build_parser().parse_args(argv)

    env_cfg = os.environ.get("BREATH_VIS_CONFIG")
    config_path = args.config or (Path(env_cfg) if env_cfg else None)

    if args.source:
        app_config = AppConfig(
            streams={
                "live": StreamConfig(
                    url=args.source,
                    label="Video",
                    loop=not args.no_loop,
                    roi=RoiConfig(x=0.25, y=0.20, w=0.50, h=0.60),
                )
            }
        )
        config_path = None
    elif args.demo:
        app_config = AppConfig.default_demo()
        config_path = None
    elif config_path is not None:
        app_config = load_config(config_path)
    else:
        app_config = AppConfig.default_demo()

    host = args.host or os.environ.get("BREATH_VIS_HOST") or app_config.server.host
    port = args.port or int(os.environ.get("BREATH_VIS_PORT", "0") or app_config.server.port)

    app = create_app(app_config, config_path=config_path)
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
