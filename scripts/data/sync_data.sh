#!/bin/bash
# Keep the git-ignored folders listed in SYNC_FOLDERS aligned with a cloud bucket
# through rclone. The bucket holds the reference copy.
#
# Usage:
#   scripts/data/sync_data.sh push    make the bucket identical to this computer
#   scripts/data/sync_data.sh pull    make this computer identical to the bucket
#
# New files are copied, changed files are replaced and files that no longer
# exist on the source are deleted. The changes are listed first and nothing is
# done until you confirm. On pull, the local files that are replaced or deleted
# are moved to sync_backup/<date>/. On push, B2 keeps the previous versions.
#
# Configuration is read from the environment or from .env in the repo root
# (see .env.example):
#   SYNC_REMOTE        rclone remote and base path, e.g. b2:my-bucket
#   SYNC_FOLDERS       folders to copy, from the repo root, separated by spaces
#   SYNC_EXCLUDE       optional, paths inside those folders that are never copied nor
#                      deleted, separated by spaces, e.g. data/videos
#   RCLONE_CONFIG_*    rclone remote definition, e.g. RCLONE_CONFIG_B2_KEY
#   RCLONE             rclone binary (default: rclone on PATH, then ~/bin/rclone)

set -euo pipefail

SCRIPT="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
REPO_ROOT="$(cd "$(dirname "$SCRIPT")/../.." && pwd)"

usage() {
    sed -n '2,21p' "$SCRIPT" | sed 's/^# \{0,1\}//'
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
            SYNC_REMOTE|SYNC_FOLDERS|SYNC_EXCLUDE|RCLONE|RCLONE_CONFIG_*) ;;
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

if [ -z "${SYNC_FOLDERS:-}" ]; then
    echo "Error: SYNC_FOLDERS is not set. Add it to .env (see .env.example)."
    exit 1
fi
FOLDERS="$SYNC_FOLDERS"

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

[ $# -eq 1 ] || usage
DIRECTION="$1"
case "$DIRECTION" in
    push|pull) ;;
    *) usage ;;
esac

set_excludes() {
    # $1: folder. The rclone filters are relative to the folder being copied.
    local path
    EXCLUDES=(--exclude "__pycache__/**" --exclude ".DS_Store")
    for path in ${SYNC_EXCLUDE:-}; do
        path="${path%/}"
        case "$path" in
            "$1"/*) EXCLUDES+=(--exclude "/${path#"$1"/}/**") ;;
        esac
    done
}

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

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

list_files() {
    "$RCLONE_BIN" lsf -R --files-only "${EXCLUDES[@]}" "$1"
}

set_paths() {
    if [ "$DIRECTION" = "push" ]; then
        src="$1"
        dst="$REMOTE/$1"
    else
        src="$REMOTE/$1"
        dst="$1"
    fi
}

print_changes() {
    # $1: change list, $2: marker used by rclone check, $3: label
    local count
    count=$(grep -c "^$2 " "$1" || true)
    [ "$count" -gt 0 ] || return 0
    echo "  $3: $count"
    # Not "head": it closes the pipe early, which stops the script under pipefail.
    grep "^$2 " "$1" | awk 'NR <= 20 { print "      " substr($0, 3) }'
    [ "$count" -le 20 ] || echo "      ... and $((count - 20)) more"
}

echo "Comparing with $REMOTE ..."
CHANGED=""
for folder in $FOLDERS; do
    set_paths "$folder"
    set_excludes "$folder"
    changes="$WORK_DIR/$folder"

    # A missing or empty source must never empty the destination.
    if ! list_files "$src" > "$WORK_DIR/source" 2>/dev/null || [ ! -s "$WORK_DIR/source" ]; then
        echo "$folder: skipped, nothing found in $src"
        continue
    fi

    if list_files "$dst" > "$WORK_DIR/destination" 2>/dev/null && [ -s "$WORK_DIR/destination" ]; then
        # Markers: "+" only on source, "-" only on destination, "*" different, "!" error.
        "$RCLONE_BIN" check "$src" "$dst" "${EXCLUDES[@]}" --combined "$changes" > "$WORK_DIR/log" 2>&1 || true
        if [ ! -s "$changes" ] || grep -q "^! " "$changes"; then
            echo "Error: could not compare $src with $dst. Nothing was changed."
            cat "$WORK_DIR/log"
            exit 1
        fi
    else
        sed 's/^/+ /' "$WORK_DIR/source" > "$changes"
    fi

    if grep -q "^[-+*] " "$changes"; then
        echo "$folder:"
        print_changes "$changes" "-" "to delete from $dst"
        print_changes "$changes" "\\*" "to replace in $dst"
        print_changes "$changes" "+" "to copy to $dst"
        CHANGED="$CHANGED $folder"
    else
        echo "$folder: already identical"
    fi
done

if [ -z "$CHANGED" ]; then
    echo "Nothing to do."
    exit 0
fi

printf 'Apply these changes? [y/n] '
read -r answer || answer=""
case "$answer" in
    y|Y|yes|Yes|YES|s|S|si|Si|SI|sì|Sì) ;;
    *)
        echo "Cancelled. Nothing was changed."
        exit 1
        ;;
esac

BACKUP_DIR="$REPO_ROOT/sync_backup/$(date +%Y%m%d_%H%M%S)"
for folder in $CHANGED; do
    set_paths "$folder"
    set_excludes "$folder"
    SYNC_FLAGS=(--checksum --transfers 8 --progress)
    [ "$DIRECTION" = "push" ] || SYNC_FLAGS+=(--backup-dir "$BACKUP_DIR/$folder")
    echo "--- $src -> $dst"
    "$RCLONE_BIN" sync "$src" "$dst" "${EXCLUDES[@]}" "${SYNC_FLAGS[@]}"
done

echo "Sync completed!"
[ ! -d "$BACKUP_DIR" ] || echo "Replaced and deleted files are in $BACKUP_DIR"
