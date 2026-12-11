"""Entry point for Veil.

Run with ``python -m veil`` or the ``veil`` console script.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="veil", description="Veil - adaptive screen privacy for Windows")
    parser.add_argument("--settings", type=str, default=None, help="Path to a settings JSON file")
    parser.add_argument("--camera", type=str, default=None, help="Webcam index or an image/video file path")
    parser.add_argument("--diagnostics", action="store_true", help="Open the diagnostics window")
    parser.add_argument("--manual", action="store_true", help="Force protection on at startup")
    parser.add_argument("--effect", type=str, default=None, help="Override the privacy effect")
    parser.add_argument("--config-check", action="store_true", help="Validate imports and exit (no GUI)")
    args = parser.parse_args(argv)

    if args.config_check:
        from .config import Settings
        from .pipeline import PrivacyPipeline
        from .privacy.masks import MaskSpec, generate_field

        settings = Settings.load(Path(args.settings) if args.settings else None)
        field = generate_field(MaskSpec(shape=settings.mask_shape), width=32, height=18)
        PrivacyPipeline(settings)
        print(f"Veil configuration OK. Effect={settings.effect}, mask={field.shape}, mean={field.mean():.3f}")
        return 0

    from PySide6.QtWidgets import QApplication

    from .config import Settings
    from .overlay import win32

    win32.enable_per_monitor_dpi_awareness()
    app = QApplication(sys.argv[:1])
    app.setApplicationName("Veil")
    app.setQuitOnLastWindowClosed(False)

    settings = Settings.load(Path(args.settings) if args.settings else None)
    overrides = {}
    if args.diagnostics:
        overrides["diagnostics"] = True
    if args.manual:
        overrides["manual_protection"] = True
    if args.effect:
        overrides["effect"] = args.effect
    if args.camera:
        if args.camera.isdigit():
            overrides["camera_index"] = int(args.camera)
            overrides["camera_source"] = ""
        else:
            overrides["camera_source"] = args.camera
    persist_exceptions = {key: (getattr(settings, key), value) for key, value in overrides.items()}
    for key, value in overrides.items():
        setattr(settings, key, value)

    from .app import VeilApp

    veil = VeilApp(app, settings, persist_exceptions=persist_exceptions)
    if args.settings:
        veil.config_path = Path(args.settings)
    veil.start()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
