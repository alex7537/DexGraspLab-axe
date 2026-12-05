#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_command="${DEXGRASPLAB_PYTHON:-python}"
export PYTHONPATH="$project_root/src:$project_root${PYTHONPATH:+:$PYTHONPATH}"

if "$python_command" -c 'import ctypes; ctypes.CDLL("libcuda.so")' >/dev/null 2>&1; then
    exec "$python_command" "$@"
fi

# Some driver installations provide libcuda.so.1 without the unversioned name
# loaded by PhysX. Expose that same installed library only to this child process.
driver_library="$("$python_command" -c 'import ctypes; ctypes.CDLL("libcuda.so.1"); print(next(line.split()[-1] for line in open("/proc/self/maps") if "/libcuda.so." in line))')"
loader_directory="$(mktemp -d "${TMPDIR:-/tmp}/dexgrasplab-cuda.XXXXXX")"
trap 'rm -rf -- "$loader_directory"' EXIT
ln -s -- "$driver_library" "$loader_directory/libcuda.so"
LD_LIBRARY_PATH="$loader_directory${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$python_command" "$@"
