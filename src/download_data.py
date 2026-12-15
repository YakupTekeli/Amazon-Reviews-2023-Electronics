"""Step 1 - Download the raw Amazon Reviews'23 Electronics files.

Two files are fetched from the dataset's HuggingFace mirror into data/raw/:
  * Electronics_5core.csv   (user_id, parent_asin, rating, timestamp)
  * meta_Electronics.jsonl  (one JSON object per product)

Run:  python src/download_data.py
A file that is already complete is skipped; a partial one is resumed.
"""
import sys
import urllib.request

import config


def download(url, dest):
    """Stream `url` to `dest`, resuming from a .part file if one exists."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    head = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(head) as resp:
        total = int(resp.headers["Content-Length"])

    if dest.exists() and dest.stat().st_size == total:
        print(f"[skip] {dest.name} already downloaded ({total / 1e6:.0f} MB)")
        return

    part = dest.with_name(dest.name + ".part")
    done = part.stat().st_size if part.exists() else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"})
    with urllib.request.urlopen(request) as resp:
        if resp.status != 206:      # server ignored the Range header: restart
            done = 0
        with open(part, "ab" if done else "wb") as out:
            next_report = done
            while chunk := resp.read(1 << 20):
                out.write(chunk)
                done += len(chunk)
                if done >= next_report:
                    print(f"  {dest.name}: {done / 1e6:7.0f} / {total / 1e6:.0f} MB",
                          flush=True)
                    next_report = done + 100 * (1 << 20)

    if done != total:
        sys.exit(f"Incomplete download of {dest.name}: {done} of {total} bytes. "
                 "Run the script again to resume.")
    part.replace(dest)
    print(f"[done] {dest.name} ({total / 1e6:.0f} MB)")


if __name__ == "__main__":
    download(config.RATINGS_URL, config.RATINGS_FILE)
    download(config.META_URL, config.META_FILE)
