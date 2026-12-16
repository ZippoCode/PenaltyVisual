#!/bin/bash
# Sync the git-ignored project folders with Google Drive through rclone.
#
# Usage:
#   scripts/data/sync_data.sh push|pull [--force] [--dry-run] [folder ...]
#
#   push       copy local folders to Drive (local -> Drive)
#   pull       copy Drive folders to the local repo (Drive -> local)
#   --force    also overwrite files that exist on both sides with different
#              content (no backup of the overwritten version)
#   --dry-run  show what would be copied without copying anything
#   folder     limit the sync to some of: data diagnostics checkpoints
#
# By default only files missing on the destination are copied: existing
# files are never overwritten, and those whose content differs (by hash)
# are listed at the end. Nothing is ever deleted on either side.
#
# Environment:
#   RCLONE         rclone binary (default: rclone on PATH, then ~/bin/rclone)
#   RCLONE_REMOTE  remote and base folder (default: gdrive:PenaltyVisual)

set -euo pipefail

DEFAULT_FOLDERS="data diagnostics checkpoints"
REMOTE="${RCLONE_REMOTE:-gdrive:PenaltyVisual}"

usage() {
    sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
}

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
cd "$(dirname "$0")/../.."

# Fail early if the remote cannot be reached (e.g. expired OAuth token),
# instead of mistaking it for missing folders.
case "$REMOTE" in
    *:*) REMOTE_ROOT="${REMOTE%%:*}:" ;;
    *) REMOTE_ROOT="$REMOTE" ;;
esac
if ! "$RCLONE_BIN" lsf --max-depth 1 "$REMOTE_ROOT" >/dev/null 2>&1; then
    echo "Error: cannot reach $REMOTE_ROOT."
    echo "If the OAuth token expired, renew it on a machine with a browser:"
    echo "    rclone config reconnect $REMOTE_ROOT"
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
