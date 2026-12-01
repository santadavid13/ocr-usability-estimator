import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytesseract
from datasets import load_dataset
from tqdm import tqdm

from degradations import degrade_image
from metrics import compute_cer_and_usability, normalize_text

TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def extract_ref_text(pdf_cells) -> str:
    texts = []
    for group in pdf_cells:
        for cell in group:
            if isinstance(cell, dict) and cell.get("text"):
                texts.append(cell["text"])
    return normalize_text(" ".join(texts))


def process_one(args):
    global_idx, img_rgb, ref_len_hint, doc_name, doc_category, out_dir = args
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

    deg_rgb, params = degrade_image(img_rgb, seed=10000 + global_idx)

    if params["severity"] == "clean":
        cer, usability = 0.0, 1.0
        ref_len = ref_len_hint
    else:
        clean_text = normalize_text(pytesseract.image_to_string(img_rgb, lang="eng"))
        if len(clean_text) < 50:
            return None
        deg_text = pytesseract.image_to_string(deg_rgb, lang="eng")
        cer, usability = compute_cer_and_usability(deg_text, clean_text)
        ref_len = len(clean_text)

    img_name = f"page_{global_idx:06d}.jpg"
    cv2.imwrite(
        str(Path(out_dir) / img_name),
        cv2.cvtColor(deg_rgb, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, 85],
    )

    return {
        "idx": global_idx,
        "filename": img_name,
        "doc_name": doc_name,
        "doc_category": doc_category,
        "severity": params["severity"],
        "ops": "|".join(params["ops"]),
        "ref_len": ref_len,
        "cer": round(cer, 5),
        "usability": round(usability, 5),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=10000)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    data_dir = Path("data")
    img_dir = data_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / "labels.csv"

    done_ids = set()
    if csv_path.exists():
        existing = pd.read_csv(csv_path)
        done_ids = set(existing["idx"].tolist())
        print(f"Resuming: {len(done_ids)} pages already processed.")

    shards = sorted((data_dir / "shards").glob("*.parquet"))
    if not shards:
        raise FileNotFoundError("No .parquet shards found in data/shards/")

    global_idx = 0
    buffer = []

    def flush():
        nonlocal buffer
        if not buffer:
            return
        df_chunk = pd.DataFrame(buffer)
        df_chunk.to_csv(csv_path, mode="a", header=not csv_path.exists(), index=False)
        buffer = []

    pbar = tqdm(total=args.target, initial=len(done_ids))
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for shard in shards:
            if len(done_ids) >= args.target:
                break
            ds = load_dataset("parquet", data_files=str(shard), split="train")
            tasks = []
            for item in ds:
                idx = global_idx
                global_idx += 1
                if idx in done_ids:
                    continue
                if len(done_ids) + len(tasks) >= args.target:
                    break

                ref_text = extract_ref_text(item["pdf_cells"])
                if len(ref_text) < 50:
                    continue

                meta = item.get("metadata", {})
                img_rgb = np.array(item["image"].convert("RGB"))
                tasks.append((
                    idx,
                    img_rgb,
                    len(ref_text),
                    meta.get("doc_name", f"doc_{idx}"),
                    meta.get("doc_category", "unknown"),
                    str(img_dir),
                ))

                if len(tasks) >= 60:
                    for fut in as_completed([ex.submit(process_one, t) for t in tasks]):
                        res = fut.result()
                        if res is not None:
                            buffer.append(res)
                            done_ids.add(res["idx"])
                            pbar.update(1)
                    tasks = []
                    if len(buffer) >= 200:
                        flush()

            if tasks:
                for fut in as_completed([ex.submit(process_one, t) for t in tasks]):
                    res = fut.result()
                    if res is not None:
                        buffer.append(res)
                        done_ids.add(res["idx"])
                        pbar.update(1)
            flush()

    pbar.close()
    print(f"Done! Total labelled pages: {len(done_ids)} -> {csv_path}")


if __name__ == "__main__":
    main()
