#!/usr/bin/env bash
set -euo pipefail
cd /home/gao/Documents/RoMo-GS
W=/home/gao/Documents/Codex/2026-11-20/new-chat/work
T=runs/validation
while ! test -s "$T/evblender-modp-1000-iteration/paired-scores.json"; do
    stat="$(ps -o stat= -p "$(cat "$W/queue_modp_1000.pid")")" || true
    if test -z "$stat" || [[ "$stat" == Z* ]]; then echo "1000 queue stopped"; exit 1; fi
    sleep 15
done
while ! test -s "$T/synthetic-modp-tanabata-birth-audit/blurtanabata/100-pose8/budget-audit.json"; do
    stat="$(ps -o stat= -p "$(cat "$W/queue_tanabata_birth_observations.pid")")" || true
    if test -z "$stat" || [[ "$stat" == Z* ]]; then echo "Birth observations queue stopped"; exit 1; fi
    sleep 5
done
exec bash "$W/queue_evblender_oracle_fixed.sh" 1000 blurfactory
