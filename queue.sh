#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
source env.sh
exec 9>logs/v2.lock
flock -n 9
trap 'echo $? >logs/queue.status' EXIT
for model in pe moe; do
    job=pe2
    if [[ "$model" == moe ]]; then job=moe; fi
    while ! test -f "logs/$job.status"; do sleep 10; done
    test "$(cat "logs/$job.status")" = 0
    python -u rebuild.py "$model" replay
done
for model in pe moe; do
    module=g14.pe_g14.saysee_g14
    minimum=13500
    if [[ "$model" == moe ]]; then module=g14.moevie.saysee_moevie; minimum=21600; fi
    for name in ref_type ref_content bfree wildrf synthbuster; do
        echo "$(date -Is) waiting for $minimum MiB: $model $name"
        until nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits | awk -v m="$minimum" 'NR==1 && $1>=m{ok=1} END{exit !ok}'; do sleep 60; done
        python -u -m "$module" extract --dtype bf16 --batch-size 2 --workers 2 --name "$name" --manifest "results/inputs/$name.jsonl" --out-dir "results/$model/delta"
    done
    python -u rebuild.py "$model" bicubic
done
