#!/usr/bin/env bash
set -euo pipefail

# Recursively collect result files and flatten their relative paths into a
# single destination directory by replacing path separators with hyphens.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_SOURCE_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SOURCE_ROOT="$DEFAULT_SOURCE_ROOT"
DEST_DIR="$SCRIPT_DIR/results_flattened"

show_usage() {
  cat <<'USAGE'
Usage:
  copy_recursive_results.sh [--input-dir DIR] [--output-dir DIR]
  copy_recursive_results.sh [DIR] [OUT_DIR]

If no directories are provided, the script uses the repository root as input
and qwen_embedding_top_k_ret_single/results_flattened as output.
USAGE
}

if [ "$#" -gt 0 ]; then
  case "$1" in
    -h|--help)
      show_usage
      exit 0
      ;;
  esac
fi

while [ "$#" -gt 0 ]; do
  case "$1" in
    -i|--input-dir)
      SOURCE_ROOT="${2:-}"
      shift 2
      ;;
    -o|--output-dir)
      DEST_DIR="${2:-}"
      shift 2
      ;;
    --)
      shift
      break
      ;;
    -* )
      echo "Unknown option: $1" >&2
      show_usage
      exit 1
      ;;
    *)
      if [ "$SOURCE_ROOT" = "$DEFAULT_SOURCE_ROOT" ]; then
        SOURCE_ROOT="$1"
      elif [ "$DEST_DIR" = "$SCRIPT_DIR/results_flattened" ]; then
        DEST_DIR="$1"
      else
        echo "Too many positional arguments." >&2
        show_usage
        exit 1
      fi
      shift
      ;;
  esac
done

if [ ! -d "$SOURCE_ROOT" ]; then
  echo "Source root does not exist: $SOURCE_ROOT" >&2
  exit 1
fi

mkdir -p "$DEST_DIR"

echo "Collecting result files from: $SOURCE_ROOT"
echo "Writing flattened copies into: $DEST_DIR"

count=0
while IFS= read -r -d '' source_file; do
  relative_path="${source_file#"$SOURCE_ROOT"/}"
  flat_name="${relative_path//\//-}"
  destination_file="$DEST_DIR/$flat_name"
  mkdir -p "$(dirname "$destination_file")"
  cp -f "$source_file" "$destination_file"
  echo "Copied: $relative_path -> ${destination_file#$DEST_DIR/}"
  count=$((count + 1))
done < <(find "$SOURCE_ROOT" -type f \( -iname '*result*' -o -iname '*results*' \) -print0)

if [ "$count" -eq 0 ]; then
  echo "No result files found."
  exit 0
fi

echo "Copied $count file(s)."
