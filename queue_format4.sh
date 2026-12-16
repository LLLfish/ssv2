#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
source env.sh
exec 9>logs/format4.lock
flock -n 9
trap 'echo $? >logs/format4.status' EXIT
for model in pe moe; do
 module=g14.pe_g14.saysee_g14
 mem=13500
 if [[ "$model" == moe ]]; then module=g14.moevie.saysee_moevie; mem=21600; fi
 echo "$(date -Is) $model waiting for $mem MiB"
 until nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits | awk -v m="$mem" 'NR==1 && $1>=m{ok=1} END{exit !ok}'; do sleep 60; done
 python -u -m "$module" extract --dtype bf16 --batch-size 2 --workers 2 --name format4 --manifest work/multisource/format4.jsonl --out-dir "results/$model/format4"
 python -u run_format4.py "$model" bicubic
done
