"""Preview a request or create a separate, resumable Bailian ranking cache."""
import argparse
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from EverywherePP.dataset import load_labels
from .ranking import BASE_URL, HERE, parse_response, request_for


def request_rank(row, key, font):
    body = json.dumps(request_for(row, font)).encode("utf-8")
    req = Request(BASE_URL + "/chat/completions", data=body,
                  headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=120) as response:
            reply = json.load(response)
        return parse_response(reply["choices"][0]["message"]["content"])
    except HTTPError as exc:
        raise SystemExit(f"Bailian HTTP {exc.code} for {row['filename']}. Earlier results are saved.") from None
    except (URLError, TimeoutError, ValueError, TypeError, KeyError, IndexError) as exc:
        raise SystemExit(f"{type(exc).__name__} for {row['filename']}. Check the request and resume.") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "rankings.local.json")
    parser.add_argument("--limit", type=int, help="Process only the first N labels")
    parser.add_argument("--font", help="Path to DejaVuSans-Bold.ttf")
    parser.add_argument("--dry-run", action="store_true", help="Preview both prompts without sending a request")
    args = parser.parse_args()
    rows = load_labels()
    if args.limit is not None and not 1 <= args.limit <= len(rows):
        parser.error("--limit must lie within the label set")
    if args.dry_run:
        system, user = request_for(rows[0], args.font)["messages"]
        print(system["content"], user["content"][0]["text"], sep="\n\n")
        print("One montage with 16 numbered views. No requests sent.")
        return
    path = args.output.resolve()
    if not path.name.endswith(".local.json"):
        parser.error("Use a private *.local.json cache. The published rankings are read-only.")
    from dotenv import load_dotenv
    load_dotenv(HERE / ".env", override=False)
    key = os.getenv("DASHSCOPE_API_KEY")
    if not key or not os.getenv("API_MODEL"):
        parser.error("Set DASHSCOPE_API_KEY and API_MODEL in api/.env or the environment")
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if not isinstance(cache, dict) or set(cache) - {r["filename"] for r in rows}:
        parser.error("Cache entries must match the image filenames")
    for rank in cache.values():
        parse_response(json.dumps({"ranking": rank}))
    path.parent.mkdir(exist_ok=True, parents=True)
    for row in rows[:args.limit]:
        name = row["filename"]
        if name in cache:
            continue
        cache[name] = request_rank(row, key, args.font)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(cache, indent=2), encoding="utf-8")
        tmp.replace(path)
        print(f"{len(cache)}/{len(rows)} {name}", flush=True)


if __name__ == "__main__":
    main()
