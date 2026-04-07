import argparse
import os
import sys
from pathlib import Path

import uvicorn

_PROJECT_DIR = Path(__file__).resolve().parent
_SRC_DIR = _PROJECT_DIR / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from config import get_settings


def main() -> None:
    parser = argparse.ArgumentParser(
        description="InferenceRouter2 server launcher (port from config/appsettings.json / optional env fallback)."
    )
    parser.add_argument("--reload", action="store_true", help="Enable uvicorn auto-reload.")
    parser.add_argument("--host", default=os.getenv("HOST", "0.0.0.0"), help="Bind host.")
    parser.add_argument("--log-level", default=os.getenv("LOG_LEVEL", "info"), help="Uvicorn log level.")
    args = parser.parse_args()

    settings = get_settings()
    port = settings.port

    env_layer = (os.getenv("APPSETTINGS_ENVIRONMENT") or os.getenv("ASPNETCORE_ENVIRONMENT") or "").strip()
    extra = (os.getenv("APPSETTINGS") or os.getenv("ROUTER_CONFIG") or "").strip()
    parts = ["config/appsettings.json"]
    if env_layer:
        parts.append(f"config/appsettings.{env_layer}.json (if present)")
    if extra:
        parts.append(extra)
    print(f"[serve] Starting InferenceRouter2 on http://{args.host}:{port} (config: {' + '.join(parts)}).")
    # Use import string so uvicorn can manage reload workers correctly.
    uvicorn.run(
        "app:app",
        host=args.host,
        port=port,
        reload=args.reload,
        log_level=args.log_level,
    )


if __name__ == "__main__":
    main()

