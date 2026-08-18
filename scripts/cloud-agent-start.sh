#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

DOCKER=(docker)
if ! docker info >/dev/null 2>&1; then
  if sudo docker info >/dev/null 2>&1; then
    DOCKER=(sudo docker)
  fi
fi

start_dockerd() {
  if "${DOCKER[@]}" info >/dev/null 2>&1; then
    return 0
  fi

  if [[ ! -S /var/run/docker.sock ]]; then
    sudo dockerd --iptables=false --storage-driver=fuse-overlayfs >/tmp/dockerd.log 2>&1 &
    for _ in $(seq 1 30); do
      if "${DOCKER[@]}" info >/dev/null 2>&1; then
        return 0
      fi
      sleep 1
    done
    echo "Docker daemon failed to start. See /tmp/dockerd.log" >&2
    tail -50 /tmp/dockerd.log >&2 || true
    return 1
  fi

  if sudo docker info >/dev/null 2>&1; then
    DOCKER=(sudo docker)
    return 0
  fi

  for _ in $(seq 1 15); do
    if "${DOCKER[@]}" info >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done

  echo "Docker socket exists but daemon is not responding." >&2
  return 1
}

wait_for_service() {
  local name="$1"
  local check_cmd="$2"
  for _ in $(seq 1 30); do
    if eval "$check_cmd"; then
      echo "$name is ready"
      return 0
    fi
    sleep 1
  done
  echo "$name failed readiness check" >&2
  return 1
}

start_dockerd
"${DOCKER[@]}" compose up -d

if ! wait_for_service "Qdrant" "curl -sf http://localhost:6333/ >/dev/null"; then
  echo "Qdrant unhealthy — recreating with a fresh volume..." >&2
  "${DOCKER[@]}" compose stop qdrant || true
  "${DOCKER[@]}" compose rm -f qdrant || true
  qdrant_volume="$("${DOCKER[@]}" volume ls -q --filter name=qdrant_data | head -1)"
  if [[ -n "$qdrant_volume" ]]; then
    "${DOCKER[@]}" volume rm -f "$qdrant_volume" || true
  fi
  "${DOCKER[@]}" compose up -d qdrant
  wait_for_service "Qdrant" "curl -sf http://localhost:6333/ >/dev/null"
fi

wait_for_service "Redis" "${DOCKER[*]} compose exec -T redis redis-cli ping | grep -q PONG"

echo "Infrastructure ready (Qdrant + Redis)"
