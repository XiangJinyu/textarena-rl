#!/bin/bash
# Extract experiment data from RunPod and download to local.
# Usage: bash scripts/extract_remote_data.sh <exp_name> <ssh_host> <ssh_port> <output_dir_on_pod>
#
# Example:
#   bash scripts/extract_remote_data.sh e2 216.249.100.66 20572 "/root/outputs/2026-03-11/02-36-28/E2-Uniform-MultiGame-Qwen3-1.7B-Base-1773196581"

set -e

EXP=$1
HOST=$2
PORT=$3
REMOTE_DIR=$4
LOCAL_DIR="data/${EXP}"
SSH_KEY="$HOME/.ssh/id_ed25519"
SSH="ssh -o StrictHostKeyChecking=no -o ServerAliveInterval=60 -i $SSH_KEY root@$HOST -p $PORT"
SCP="scp -o StrictHostKeyChecking=no -i $SSH_KEY -P $PORT"

if [ -z "$REMOTE_DIR" ]; then
    echo "Usage: $0 <exp_name> <host> <port> <remote_output_dir>"
    exit 1
fi

echo "=== Extracting $EXP from $HOST:$PORT ==="
mkdir -p "$LOCAL_DIR"

# 1. Run extraction script on remote
echo "[1/3] Extracting analysis data on remote..."
$SSH "python3 -c '
import csv, os, json
TRAIN_DIR = \"${REMOTE_DIR}/training_data\"
EVAL_DIR = \"${REMOTE_DIR}/eval_data\"
cases = {}
for step in [0, 10, 25, 50, 75, 100, 125, 150, 175, 198]:
    fpath = os.path.join(TRAIN_DIR, \"train_data_step_%d.csv\" % step)
    if not os.path.exists(fpath): continue
    with open(fpath) as f:
        rows = list(csv.DictReader(f))
        if rows:
            cases[step] = {\"reward\": rows[0].get(\"reward\"), \"action\": rows[0].get(\"act\", \"\")[:1500], \"env_id\": rows[0].get(\"env_id\")}
eval_results = []
for fn in sorted(os.listdir(EVAL_DIR)):
    if not fn.endswith(\".csv\"): continue
    with open(os.path.join(EVAL_DIR, fn)) as f:
        rows = list(csv.DictReader(f))
        if not rows: continue
        name_field = rows[0].get(\"name\", \"\")
        iteration = -1
        if \"iteration-\" in name_field:
            try: iteration = int(name_field.split(\"iteration-\")[-1].split(\"/\")[0].split(\",\")[0])
            except: pass
        env_id = fn.rsplit(\"-\", 1)[0]
        reward = float(rows[-1].get(\"final_reward\", 0))
        eval_results.append({\"env_id\": env_id, \"iteration\": iteration, \"reward\": reward,
                             \"opponent\": rows[-1].get(\"eval_opponent_name\", \"\"),
                             \"win\": 1 if reward > 0 else 0})
output = {\"cases\": cases, \"eval_results\": eval_results}
with open(\"/workspace/${EXP}_analysis_data.json\", \"w\") as f:
    json.dump(output, f, indent=2)
print(\"Extracted: %d cases, %d eval results\" % (len(cases), len(eval_results)))
'"

# 2. Generate eval summary on remote
echo "[2/3] Computing eval summary..."
$SSH "python3 -c '
import json
from collections import defaultdict
with open(\"/workspace/${EXP}_analysis_data.json\") as f:
    data = json.load(f)
results = defaultdict(lambda: {\"wins\": 0, \"losses\": 0, \"draws\": 0, \"total\": 0})
for r in data[\"eval_results\"]:
    key = r[\"env_id\"] + \"_vs_\" + (r[\"opponent\"] or \"self\")
    results[key][\"total\"] += 1
    if r[\"win\"]: results[key][\"wins\"] += 1
    elif r[\"reward\"] < 0: results[key][\"losses\"] += 1
    else: results[key][\"draws\"] += 1
with open(\"/workspace/${EXP}_eval_summary.json\", \"w\") as f:
    json.dump(dict(results), f, indent=2)
for k, v in sorted(results.items()):
    wr = v[\"wins\"]/v[\"total\"]*100 if v[\"total\"]>0 else 0
    print(\"  %s: WR=%.1f%% (N=%d)\" % (k, wr, v[\"total\"]))
'"

# 3. Download to local
echo "[3/3] Downloading to $LOCAL_DIR..."
$SCP "root@$HOST:/workspace/${EXP}_analysis_data.json" "$LOCAL_DIR/analysis_data.json"
$SCP "root@$HOST:/workspace/${EXP}_eval_summary.json" "$LOCAL_DIR/eval_summary.json"
$SCP "root@$HOST:${REMOTE_DIR}/logs/learner.log" "$LOCAL_DIR/learner.log"

echo "=== Done! Files in $LOCAL_DIR ==="
ls -la "$LOCAL_DIR"
