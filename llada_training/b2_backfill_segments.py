"""
Backfill missing segments.json files without rerunning LLM alignment.

This script reconstructs per-subject transcript segments from task_map.json
and annotation tables, then writes segments.json into aligned output folders.
"""

import json
import argparse
from pathlib import Path

import pandas as pd


def load_transcripts_by_task(transcript_dir: Path) -> dict:
    candidate_files = list(transcript_dir.glob("*.tsv")) + list(transcript_dir.glob("*.csv"))
    transcripts = {}

    for file_path in candidate_files:
        task_name = file_path.stem.replace("task-", "")
        df = pd.read_csv(file_path, sep="\t" if file_path.suffix == ".tsv" else ",")
        df.columns = [str(c).strip().lower() for c in df.columns]

        word_col = "word" if "word" in df.columns else ("token" if "token" in df.columns else None)
        onset_col = "onset" if "onset" in df.columns else ("start" if "start" in df.columns else None)
        if word_col is None or onset_col is None:
            continue

        rows = []
        for _, row in df.iterrows():
            word = str(row.get(word_col, "")).strip()
            onset = row.get(onset_col)
            if not word or pd.isna(onset):
                continue
            rows.append(
                {
                    "word": word,
                    "onset": float(onset),
                    "offset": float(row.get("offset", row.get("end", float(onset) + 0.1))),
                }
            )

        if not rows:
            continue

        # Heuristic: some tables store onset/offset in centiseconds (10 ms units).
        max_off = float(max(r["offset"] for r in rows))
        if max_off > 5_000:
            for r in rows:
                r["onset"] = float(r["onset"]) * 0.01
                r["offset"] = float(r["offset"]) * 0.01

        transcripts[task_name] = rows

    return transcripts


def _apply_multitalker_aliases(transcripts: dict) -> dict:
    if "single_male_word_information" in transcripts:
        transcripts.setdefault("mixed_male_word_information", transcripts["single_male_word_information"])
        transcripts.setdefault("mix_male_word_information", transcripts["single_male_word_information"])
    if "single_female_word_information" in transcripts:
        transcripts.setdefault("mixed_female_word_information", transcripts["single_female_word_information"])
        transcripts.setdefault("mix_female_word_information", transcripts["single_female_word_information"])
    return transcripts


def build_segments_for_subject(sub_str: str, task_map: dict, transcripts: dict,
                               window_sec: float = 2.0, step_sec: float = 0.5) -> list[dict]:
    if sub_str not in task_map:
        return []

    sub_segments = []
    global_seg_idx = 0

    transcripts = _apply_multitalker_aliases(transcripts)

    # Default assumption for 4-run experiments (per dataset README):
    #   run-1 single male, run-2 single female, run-3 mixed male, run-4 mixed female
    default_by_pos = ["single_male_word_information",
                      "single_female_word_information",
                      "mixed_male_word_information",
                      "mixed_female_word_information"]

    run_to_task: dict[int, str] = {}
    for run_key, task_name in task_map[sub_str].items():
        try:
            run_id = int(str(run_key).split("-")[1])
        except Exception:
            continue
        run_to_task[run_id] = str(task_name)

    # Fill missing run ids 1..4 with defaults if absent
    for pos, run_id in enumerate([1, 2, 3, 4]):
        if run_id not in run_to_task and pos < len(default_by_pos):
            run_to_task[run_id] = default_by_pos[pos]

    for run_id in sorted(run_to_task.keys()):
        task_name = run_to_task[run_id]
        if task_name not in transcripts:
            continue
        words = transcripts[task_name]
        if not words:
            continue

        max_t = words[-1]["offset"]
        t = 0.0
        while t < max_t:
            seg_words = [w["word"] for w in words if w["onset"] >= t and w["onset"] < t + window_sec]
            text = " ".join(seg_words).strip()
            if text:
                sub_segments.append(
                    {
                        "text": text,
                        "onset": t,
                        "run": run_id,
                        "seg_idx": global_seg_idx,
                    }
                )
                global_seg_idx += 1
            t += step_sec

    return sub_segments


def resolve_subject_output_dir(aligned_dir: Path, model_tag: str, sub: str) -> Path | None:
    preferred = aligned_dir / sub / model_tag
    if preferred.exists():
        return preferred

    flat = aligned_dir / sub
    if flat.exists():
        return flat

    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--aligned_dir", required=True)
    parser.add_argument("--model_tag", required=True)
    parser.add_argument("--transcript_dir", required=True)
    parser.add_argument("--task_map", default="task_map.json")
    parser.add_argument("--subjects", nargs="+", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    aligned_dir = Path(args.aligned_dir)
    transcript_dir = Path(args.transcript_dir)
    task_map_path = Path(args.task_map)

    if not aligned_dir.exists():
        print(f"[WARN] aligned_dir not found: {aligned_dir}")
        return
    if not transcript_dir.exists():
        print(f"[WARN] transcript_dir not found: {transcript_dir}")
        return
    if not task_map_path.exists():
        print(f"[WARN] task_map not found: {task_map_path}")
        return

    with open(task_map_path, "r", encoding="utf-8") as f:
        task_map = json.load(f)

    transcripts = _apply_multitalker_aliases(load_transcripts_by_task(transcript_dir))
    if not transcripts:
        print(f"[WARN] No transcript tables loaded from {transcript_dir}")
        return

    subjects = sorted([d.name for d in aligned_dir.iterdir() if d.is_dir() and d.name.startswith("sub-")])
    if args.subjects:
        subjects = [s for s in subjects if s in args.subjects]

    wrote = 0
    skipped = 0
    for sub in subjects:
        out_dir = resolve_subject_output_dir(aligned_dir, args.model_tag, sub)
        if out_dir is None:
            continue

        llm_path = out_dir / "llm_embeddings.npy"
        labels_path = out_dir / "labels.npy"
        if not llm_path.exists() or not labels_path.exists():
            continue

        seg_path = out_dir / "segments.json"
        if seg_path.exists() and not args.overwrite:
            skipped += 1
            continue

        segments = build_segments_for_subject(sub, task_map, transcripts)
        if not segments:
            print(f"[WARN] Could not build segments for {sub}")
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        with open(seg_path, "w", encoding="utf-8") as f:
            json.dump(segments, f, indent=2)
        wrote += 1

    print(f"segments backfill done: wrote={wrote}, skipped={skipped}, subjects={len(subjects)}")


if __name__ == "__main__":
    main()
