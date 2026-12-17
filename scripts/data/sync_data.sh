#!/bin/bash
# Sync the git-ignored project folders with a cloud remote through rclone.
#
# Usage:
#   scripts/data/sync_data.sh push|pull [--force] [--dry-run] [folder ...]
#
#   push       copy local folders to the remote (local -> remote)
#   pull       copy remote folders to the local repo (remote -> local)
#   --force    also overwrite files that exist on both sides with different
#              content (no backup of the overwritten version)
#   --dry-run  show what would be copied without copying anything
#   folder     limit the sync to some of: data diagnostics checkpoints
#
# By default only files missing on the destination are copied: existing
# files are never overwritten, and those whose content differs (by hash)
# are listed at the end. Nothing is ever deleted on either side.
#
# Configuration is read from the environment or from .env in the repo root
# (see .env.example):
#   SYNC_REMOTE        rclone remote and base path, e.g. b2:my-bucket
#   RCLONE_CONFIG_*    rclone remote definition, e.g. RCLONE_CONFIG_B2_KEY
#   RCLONE             rclone binary (default: rclone on PATH, then ~/bin/rclone)

set -euo pipefail

SCRIPT="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
REPO_ROOT="$(cd "$(dirname "$SCRIPT")/../.." && pwd)"
DEFAULT_FOLDERS="data diagnostics checkpoints"

usage() {
    sed -n '2,22p' "$SCRIPT" | sed 's/^# \{0,1\}//'
    exit 1
}

# Values already set in the environment take precedence over .env.
if [ -f "$REPO_ROOT/.env" ]; then
    while IFS= read -r line || [ -n "$line" ]; do
        line="${line%$'\r'}"
        case "$line" in
            ''|'#'*) continue ;;
        esac
        name="${line%%=*}"
        case "$name" in
            SYNC_REMOTE|RCLONE|RCLONE_CONFIG_*) ;;
            *) continue ;;
        esac
        value="${line#*=}"
        # Strip one pair of surrounding quotes, as in VAR="value".
        case "$value" in
            \"*\") value="${value#\"}"; value="${value%\"}" ;;
            \'*\') value="${value#\'}"; value="${value%\'}" ;;
        esac
        if [ -z "${!name:-}" ]; then
            export "$name=$value"
        fi
    done < "$REPO_ROOT/.env"
fi

if [ -z "${SYNC_REMOTE:-}" ]; then
    echo "Error: SYNC_REMOTE is not set. Add it to .env (see .env.example)."
    exit 1
fi
REMOTE="$SYNC_REMOTE"

if [ -n "${RCLONE:-}" ]; then
    RCLONE_BIN="$RCLONE"
elif command -v rclone >/dev/null 2>&1; then
    RCLONE_BIN="rclone"
elif [ -x "$HOME/bin/rclone" ]; then
    RCLONE_BIN="$HOME/bin/rclone"
else
    echo "Error: rclone not found. Install it or set RCLONE=/path/to/rclone."
    exit 1
fi

[ $# -ge 1 ] || usage
DIRECTION="$1"
shift
case "$DIRECTION" in
    push|pull) ;;
    *) usage ;;
esac

FORCE=0
DRY_RUN=0
FOLDERS=""
for arg in "$@"; do
    case "$arg" in
        --force) FORCE=1 ;;
        --dry-run) DRY_RUN=1 ;;
        data|diagnostics|checkpoints) FOLDERS="$FOLDERS $arg" ;;
        *) echo "Error: unknown argument: $arg"; usage ;;
    esac
done
[ -n "$FOLDERS" ] || FOLDERS="$DEFAULT_FOLDERS"

# The array always holds at least one element, so it expands safely under
# `set -u` with the bash 3.2 shipped on macOS.
COPY_FLAGS=(--exclude "__pycache__/**" --exclude ".DS_Store")
if [ "$FORCE" = 1 ]; then
    # Compare by hash: identical files are skipped whatever their dates.
    COPY_FLAGS+=(--checksum)
else
    COPY_FLAGS+=(--ignore-existing)
fi
[ "$DRY_RUN" = 0 ] || COPY_FLAGS+=(--dry-run)

MODE="safe"
[ "$FORCE" = 0 ] || MODE="force"
[ "$DRY_RUN" = 0 ] || MODE="$MODE, dry run"

# Run from the repository root so folder names resolve the same everywhere.
cd "$REPO_ROOT"

# Fail early if the remote cannot be reached (e.g. missing or revoked key),
# instead of mistaking it for missing folders.
case "$REMOTE" in
    *:*) REMOTE_ROOT="${REMOTE%%:*}:" ;;
    *) REMOTE_ROOT="$REMOTE" ;;
esac
if ! "$RCLONE_BIN" lsf --max-depth 1 "$REMOTE_ROOT" >/dev/null 2>&1; then
    echo "Error: cannot reach $REMOTE_ROOT."
    echo "Check the remote definition in .env (see .env.example) and its key."
    exit 1
fi

echo "=========================================="
echo "Sync: $DIRECTION ($MODE)"
echo "Remote:  $REMOTE"
echo "Folders:$FOLDERS"
echo "=========================================="

DIFFER_LIST="$(mktemp)"
trap 'rm -f "$DIFFER_LIST"' EXIT
SKIPPED_TOTAL=0

for folder in $FOLDERS; do
    if [ "$DIRECTION" = "push" ]; then
        if [ ! -d "$folder" ]; then
            echo "Skipping $folder: not found locally"
            continue
        fi
        src="$folder"
        dst="$REMOTE/$folder"
    else
        if ! "$RCLONE_BIN" lsjson --stat "$REMOTE/$folder" >/dev/null 2>&1; then
            echo "Skipping $folder: not found on $REMOTE"
            continue
        fi
        src="$REMOTE/$folder"
        dst="$folder"
    fi

    echo "--- $src -> $dst"
    "$RCLONE_BIN" copy "$src" "$dst" "${COPY_FLAGS[@]}" --transfers 8 --progress

    if [ "$FORCE" = 0 ] && { [ "$DIRECTION" = "pull" ] || "$RCLONE_BIN" lsjson --stat "$dst" >/dev/null 2>&1; }; then
        # Files present on both sides whose content differs were left as they are.
        : > "$DIFFER_LIST"
        "$RCLONE_BIN" check "$src" "$dst" --one-way --differ "$DIFFER_LIST" \
            --exclude "__pycache__/**" --exclude ".DS_Store" >/dev/null 2>&1 || true
        count=$(grep -c . "$DIFFER_LIST" || true)
        if [ "$count" -gt 0 ]; then
            SKIPPED_TOTAL=$((SKIPPED_TOTAL + count))
            echo "Not overwritten in $dst ($count files differ):"
            sed "s|^|    $folder/|" "$DIFFER_LIST"
        fi
    fi
done

echo "=========================================="
if [ "$SKIPPED_TOTAL" -gt 0 ]; then
    echo "Sync completed. $SKIPPED_TOTAL existing files differ and were NOT overwritten."
    echo "Re-run with --force to overwrite them."
else
    echo "Sync completed!"
fi
echo "=========================================="
