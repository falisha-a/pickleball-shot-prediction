"""Download a chunk of a pklmart game video from YouTube into data/.

Usage:
    python scripts/get_game.py G23 60            # 60 s starting at the game's URL timestamp
    python scripts/get_game.py G23 60 --offset 30  # skip 30 s into the game first
    python scripts/get_game.py G23 20 --offset 120 --out data/G23_rally.mp4
    python scripts/get_game.py G6 8 --start-sec 2236 --out data/x.mp4   # absolute YouTube time

Looks the game up in games.csv (columns: game_id, youtube_id, url_t_sec, ...).
games.csv is searched for in pkl/, the repo root and data/; if none exists it is read
from origin/main:pkl/games.csv with `git show`.

Output: data/<game_id>_chunk.mp4, or --out PATH
"""
import argparse
import csv
import io
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
DOWNLOAD_CONFIG = REPO / "configs" / "download.json"
BOT_CHECK = "to confirm you"          # "Sign in to confirm you're not a bot" (the apostrophe varies)


def download_config() -> dict:
    cfg = {"cookies_from_browser": "", "attempts": 4, "backoff_s": 20, "timeout_s": 300}
    if DOWNLOAD_CONFIG.exists():
        cfg.update(json.loads(DOWNLOAD_CONFIG.read_text()))
    return cfg


def auth_args() -> list[str]:
    """yt-dlp options every call needs: browser cookies (from the config) and the JavaScript runtime."""
    cfg = download_config()
    args = ["--cookies-from-browser", cfg["cookies_from_browser"]] if cfg["cookies_from_browser"] else []
    deno = Path(sys.executable).parent / "deno"
    if deno.exists():
        args += ["--js-runtimes", f"deno:{deno}"]
    return args


def load_games_csv(explicit: str | None) -> list[dict]:
    if explicit:
        return list(csv.DictReader(open(explicit, newline="")))
    for p in (REPO / "pkl" / "games.csv", REPO / "games.csv", DATA / "games.csv"):
        if p.exists():
            return list(csv.DictReader(open(p, newline="")))
    try:
        text = subprocess.run(
            ["git", "-C", str(REPO), "show", "origin/main:pkl/games.csv"],
            check=True, capture_output=True, text=True,
        ).stdout
    except subprocess.CalledProcessError as e:
        sys.exit(f"games.csv not found locally or on origin/test_data: {e.stderr.strip()}")
    return list(csv.DictReader(io.StringIO(text)))


def find_tool(name: str) -> str:
    # Prefer the tool in the active Python env (conda installs ffmpeg/yt-dlp there).
    local = Path(sys.executable).parent / name
    if local.exists():
        return str(local)
    found = shutil.which(name)
    if not found:
        sys.exit(f"{name} not found; install it in the env (conda install -c conda-forge {name})")
    return found


def download_section(yt_id: str, start: float, end: float, out: Path, max_height: int = 1080,
                     quiet: bool = True, timeout_s: float | None = None) -> Path:
    """Download YouTube seconds [start, end] of video yt_id to `out` (mp4, <= max_height, H.264 if offered)."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        find_tool("yt-dlp"),
        f"https://www.youtube.com/watch?v={yt_id}",
        "--download-sections", f"*{start:.2f}-{end:.2f}",
        "--force-keyframes-at-cuts",  # exact cut points instead of nearest keyframe
        "-f", f"bv*[height<={max_height}][vcodec^=avc1]+ba[ext=m4a]/"
              f"b[height<={max_height}][ext=mp4]/bv*[height<={max_height}]+ba/b",
        "--merge-output-format", "mp4",
        "--ffmpeg-location", find_tool("ffmpeg"),
        "--force-overwrites",
        "-o", str(out),
        *auth_args(),
    ]
    return run_ytdlp(cmd, out, f"{yt_id} {start:.1f}-{end:.1f}", timeout_s)


def download_full(yt_id: str, out: Path, max_height: int = 1080, timeout_s: float = 3600) -> Path:
    """Download a whole video with yt-dlp's own downloader (8 parallel fragments). Much faster than a long section,
    which goes through ffmpeg and gets throttled, and needs no cutting: frame 0 is YouTube second 0."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [find_tool("yt-dlp"), f"https://www.youtube.com/watch?v={yt_id}",
           "-f", f"bv*[height<={max_height}][vcodec^=avc1]+ba[ext=m4a]/b[height<={max_height}][ext=mp4]",
           "-N", "8", "--merge-output-format", "mp4", "--ffmpeg-location", find_tool("ffmpeg"), "-o", str(out),
           *auth_args()]
    return run_ytdlp(cmd, out, yt_id, timeout_s)


def run_ytdlp(cmd: list, out: Path, what: str, timeout_s: float | None = None) -> Path:
    """Run a yt-dlp command with retries and backoff; RuntimeError with a readable reason if every try fails."""
    cfg = download_config()
    if timeout_s:
        cfg["timeout_s"] = timeout_s          # long downloads need more than the per-clip default
    n, wait = max(1, int(cfg["attempts"])), float(cfg["backoff_s"])
    for attempt in range(1, n + 1):
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=float(cfg["timeout_s"]))
            code, log = p.returncode, p.stderr
        except subprocess.TimeoutExpired:
            code, log = 1, (f"timed out after {cfg['timeout_s']}s (if cookies come from Chrome on macOS, check for a "
                            "Keychain prompt and click 'Always Allow')")
        if not code and out.exists():
            return out
        err = log.strip()[-400:] or "yt-dlp wrote no file"
        if BOT_CHECK in log:
            err = ("YouTube BOT CHECK ('sign in to confirm you're not a bot'). Log in to YouTube in "
                   f"{cfg['cookies_from_browser'] or 'a browser, then set cookies_from_browser in configs/download.json'} "
                   "and run again. " + err)
        if attempt < n:
            print(f"  download attempt {attempt}/{n} failed for {what}; retrying in {wait:.0f}s: {err[:200]}",
                  file=sys.stderr, flush=True)
            time.sleep(wait)
            wait *= 2
    raise RuntimeError(f"yt-dlp failed after {n} attempts for {what}: {err}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("game_id", help="e.g. G23")
    ap.add_argument("seconds", type=float, help="length of the chunk to download")
    ap.add_argument("--start-sec", type=float, default=None,
                    help="absolute YouTube start time in seconds (overrides games.csv; --offset still added)")
    ap.add_argument("--offset", type=float, default=0.0, help="seconds after the game start to begin")
    ap.add_argument("--games-csv", default=None, help="path to games.csv (default: auto)")
    ap.add_argument("--max-height", type=int, default=1080)
    ap.add_argument("--out", default=None, help="output path (default: data/<game_id>_chunk.mp4)")
    args = ap.parse_args()

    rows = {r["game_id"]: r for r in load_games_csv(args.games_csv)}
    if args.game_id not in rows:
        sys.exit(f"{args.game_id} not in games.csv")
    row = rows[args.game_id]
    yt_id = row["youtube_id"]
    # Start at first serve if known, else the timestamp in the VOD URL, else 0.
    if args.start_sec is not None:
        start = args.start_sec + args.offset
    else:
        start = float(row.get("first_serve_sec") or row.get("url_t_sec") or 0) + args.offset
    end = start + args.seconds

    DATA.mkdir(exist_ok=True)
    out = Path(args.out) if args.out else DATA / f"{args.game_id}_chunk.mp4"
    print(f"{args.game_id}: youtube {yt_id}, {start:.1f}s -> {end:.1f}s")
    download_section(yt_id, start, end, out, args.max_height, quiet=False)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
