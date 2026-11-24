"""Start the bot: web app + worker in one process.

Used by the Pelican egg (deploy/pelican/), and works anywhere:

    python run.py                    # port from SERVER_PORT (Pelican) or PORT, else 8000
    python run.py --port 8080
    python run.py --prefetch         # download the models now and exit
    python run.py --backfill 30      # load 30 pages of TurnBackHoax fact-checks and exit
"""
import argparse
import os
import site
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def use_local_packages() -> None:
    """The Pelican egg installs packages with `pip install --prefix .local` next to
    this file; make them importable whichever user or container runs us."""
    local = HERE / ".local" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    if local.is_dir():
        site.addsitedir(str(local))
    sys.path.insert(0, str(HERE))


def prefetch() -> None:
    """Download the models the current settings need, so the first start is quick."""
    from antihoax import config
    s = config.settings
    if s.matcher in ("embedding", "hybrid"):
        from antihoax.matching import DEFAULT_MODEL, Embedder
        Embedder(DEFAULT_MODEL)(["pemanasan"])
        print(f"embedding model ready: {DEFAULT_MODEL}")
    if s.claim_check:
        from antihoax.claimcheck import NliChecker
        NliChecker().probs("pemanasan", "pemanasan")
        print("claim-check model ready")


def main() -> None:
    os.chdir(HERE)  # data/, data/models and .env are relative to the project
    use_local_packages()

    default_port = int(os.environ.get("SERVER_PORT") or os.environ.get("PORT") or 8000)
    ap = argparse.ArgumentParser(description="Run the anti-hoax WhatsApp bot")
    ap.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"),
                    help="address to listen on (0.0.0.0 inside a container)")
    ap.add_argument("--port", type=int, default=default_port)
    ap.add_argument("--prefetch", action="store_true", help="download the models and exit")
    ap.add_argument("--backfill", type=int, metavar="PAGES", help="backfill TurnBackHoax pages and exit")
    args = ap.parse_args()

    if args.prefetch:
        prefetch()
        return
    if args.backfill is not None:
        from antihoax.backfill import run
        print(run(pages=args.backfill))
        return

    import uvicorn
    # Logs "Application startup complete." when ready; the Pelican egg waits for it.
    uvicorn.run("antihoax.app:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
