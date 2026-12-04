#!/usr/bin/env bash
# Export the public Selvedge tree from a committed revision.
#
#   scripts/export-public.sh [--ref REV] --list        print the files that would be exported
#   scripts/export-public.sh [--ref REV] TARGET_DIR    copy them into TARGET_DIR (new or empty)
#
# Only files tracked by git at REV (default HEAD) under the allowlist below
# are exported. Uncommitted changes, untracked files and anything outside the
# allowlist (build output, drafts, local tooling state) are never copied.
# Symbolic links are exported as links.
set -euo pipefail

usage() {
    sed -n '4,5s/^# \{0,1\}//p' "$0" >&2
    exit 2
}

# The allowlist, relative to the directory holding this workspace's Cargo.toml.
# Directories are exported recursively; LICENSE-* is the one glob.
ALLOW=(
    crates docs schema testdata skills scripts .github
    Cargo.toml Cargo.lock deny.toml .gitignore .gitattributes
    README.md ROADMAP.md CHANGELOG.md CONTRIBUTING.md SECURITY.md CITATION.cff .zenodo.json
)
ALLOW_GLOB=('LICENSE-*')
# The two papers and the Protocol 3 material they cite: the protocol, its aggregate receipts and the
# code that turns receipts into numbers and figures. Construction code, trigger and marker strings,
# the salt and neuron identities live outside this repository and are never exported.
ALLOW+=(
    paper/monitor paper/refs.bib paper/DISCLOSURE.md
    paper/tooling/draft.tex paper/tooling/draft.pdf paper/tooling/tooling.bib paper/tooling/figures
    paper/tooling/claims.json paper/tooling/claims-table.tex paper/tooling/claims-tests.tex
    paper/tooling/listing-incident.tex paper/tooling/make_incident.sh
    paper/experiments/PROTOCOL-3-PLANTED-CONTROLS.md paper/experiments/p3
)
ALLOW_PATH_GLOB=('paper/experiments/receipts/Protocol-3-*.json')

ref=HEAD
list=0
target=
while [ $# -gt 0 ]; do
    case "$1" in
        --ref) [ $# -ge 2 ] || usage; ref=$2; shift 2 ;;
        --list) list=1; shift ;;
        -h|--help) usage ;;
        -*) echo "export-public: unknown option $1" >&2; usage ;;
        *) [ -z "$target" ] || usage; target=$1; shift ;;
    esac
done
if [ "$list" -eq 1 ] && [ -n "$target" ]; then usage; fi
if [ "$list" -eq 0 ] && [ -z "$target" ]; then usage; fi

caller=$(pwd -P)
root=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$root"
[ -f Cargo.toml ] || { echo "export-public: no Cargo.toml in $root" >&2; exit 2; }
git rev-parse --verify --quiet "$ref^{commit}" >/dev/null \
    || { echo "export-public: $ref is not a commit" >&2; exit 2; }
# The path of this workspace inside its repository, empty at the repository root.
prefix=$(git rev-parse --show-prefix)
tree="$ref:$prefix"
# git ls-tree and git archive filter by the current directory; run them from
# the top of the repository so that "$tree" is read whole.
top=$(git rev-parse --show-toplevel)

# Is "$1", a path relative to the workspace, on the allowlist?
allowed() {
    local p
    for p in "${ALLOW[@]}"; do
        case "$1" in "$p" | "$p"/*) return 0 ;; esac
    done
    for p in "${ALLOW_PATH_GLOB[@]}"; do
        # shellcheck disable=SC2254 # $p is a deliberate glob
        case "$1" in $p) return 0 ;; esac
    done
    case "$1" in */*) return 1 ;; esac
    for p in "${ALLOW_GLOB[@]}"; do
        # shellcheck disable=SC2254 # $p is a deliberate glob
        case "$1" in $p) return 0 ;; esac
    done
    return 1
}

files=()
while IFS= read -r path; do
    if allowed "$path"; then files+=("$path"); fi
done < <(git -C "$top" ls-tree -r --name-only "$tree")
[ "${#files[@]}" -gt 0 ] || { echo "export-public: nothing to export at $ref" >&2; exit 2; }

if [ "$list" -eq 1 ]; then
    printf '%s\n' "${files[@]}"
    exit 0
fi

case "$target" in /*) ;; *) target="$caller/$target" ;; esac
if [ -e "$target" ]; then
    [ -d "$target" ] || { echo "export-public: $target is not a directory" >&2; exit 2; }
    [ -z "$(ls -A "$target")" ] || { echo "export-public: $target is not empty" >&2; exit 2; }
else
    mkdir -p "$target"
fi

# Literal pathspecs: a file name is never read as a glob.
GIT_LITERAL_PATHSPECS=1 git -C "$top" archive --format=tar "$tree" -- "${files[@]}" | tar -x -C "$target"

echo "export-public: ${#files[@]} files from $(git rev-parse --short "$ref") into $target" >&2
if [ -n "$(git status --porcelain -- . 2>/dev/null)" ]; then
    echo "export-public: note: the working tree has uncommitted changes; they were not exported" >&2
fi
