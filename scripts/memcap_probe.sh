#!/usr/bin/env bash
# Run peak_mem.py in both modes under a hard memory cap and report which survived.
# Usage: scripts/memcap_probe.sh <cap>   e.g. scripts/memcap_probe.sh 1500M
set -u

if [ $# -lt 1 ]; then
  echo "usage: $0 <cap>   (a systemd MemoryMax value, e.g. 1500M or 2G)" >&2
  exit 2
fi
cap="$1"
cd "$(dirname "$0")/.." || exit 1

ctl="/sys/fs/cgroup/user.slice/user-$UID.slice/user@$UID.service/cgroup.controllers"
if ! grep -qw memory "$ctl" 2>/dev/null; then
  echo "memory controller is not delegated to the user systemd manager ($ctl);" >&2
  echo "MemoryMax would be ignored. Use docker run --memory <cap> --memory-swap <cap> instead." >&2
  exit 3
fi

for mode in train score; do
  out=$(systemd-run --scope --user -q -p MemoryMax="$cap" -p MemorySwapMax=0 \
        .venv/bin/python scripts/peak_mem.py "$mode" 2>&1)
  code=$?
  if [ $code -eq 0 ]; then
    echo "$mode: survived ($(echo "$out" | grep PEAK_RSS_MB=))"
  elif [ $code -eq 137 ]; then
    echo "$mode: killed (OOM, exit 137)"
  else
    echo "$mode: failed (exit $code)"
    echo "$out" | tail -n 10
  fi
done
