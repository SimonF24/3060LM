#!/bin/bash
# The final model's post-training after the combined SFT, sft-v4 (README, "The final model, end to end"),
# from the reading SFT to the first vote round. Driver 621.47 (2026-12-09) sometimes wedges a process's GPU context
# inside a kernel launch, so SFT checkpoints every 5 minutes, 5 minutes without a heartbeat counts as a hang, and the
# labelling jobs (which can't resume) are watched through chat.generate's HEARTBEAT_FILE and rerun from the start.
cd "$(dirname "$0")/../3060lm" || exit 1
L=../training_runs
P=$L/post-v4.log
log() { echo "$1 $(date) load $(cut -d' ' -f1-3 /proc/loadavg)" >> $P; }
fail() { log "FAILED $1"; echo FAILED > $L/post-v4.status; exit 1; }
# watch <pid> <heartbeat file> <stale s> <done file>: kills the process if its heartbeat goes stale; returns 1 if it did
watch() {
  local pid=$1 hbf=$2 stale=$3 donef=$4 start=$(date +%s)
  while kill -0 $pid 2>/dev/null; do
    /bin/sleep 30
    [ -n "$donef" ] && [ -f $donef ] && [ $(stat -c %Y $donef) -ge $start ] && continue  # in its final eval
    now=$(date +%s); hb=$(stat -c %Y $hbf 2>/dev/null || echo 0)
    [ $hb -lt $start ] && hb=0
    if { [ $hb -gt 0 ] && [ $((now - hb)) -gt $stale ]; } || { [ $hb -eq 0 ] && [ $((now - start)) -gt 900 ]; }; then
      kill -USR1 $pid 2>/dev/null; /bin/sleep 3  # sft.py prints its stack on USR1
      kill -9 $pid; return 1
    fi
  done
  return 0
}
# stage <name> <script> <args...>: an sft.py or rl.py run, resumed from latest.pt after a crash or hang
stage() {
  N=$1; shift
  for attempt in $(seq 1 30); do
    extra=""; [ -f $L/$N/latest.pt ] && extra="--resume=true"
    ../.venv/bin/python "$@" --name=$N $extra >> $L/$N.log 2>&1 &
    pid=$!
    echo "attempt $attempt started $(date) $extra" >> $L/$N.supervisor.log
    watch $pid $L/$N/heartbeat 300 $L/$N/final.pt || echo "HUNG, killed $(date)" >> $L/$N.supervisor.log
    wait $pid; code=$?
    [ $code -eq 0 ] && { echo "DONE $(date)" >> $L/$N.supervisor.log; return 0; }
    echo "attempt $attempt ended with code $code $(date)" >> $L/$N.supervisor.log
  done
  return 1
}
# job <name> <script> <args...>: a labelling or eval run that can't resume, rerun from the start after a hang
job() {
  N=$1; shift
  for attempt in 1 2 3 4 5 6; do
    HEARTBEAT_FILE=$L/$N.heartbeat ../.venv/bin/python "$@" >> $L/$N.log 2>&1 &
    pid=$!
    echo "attempt $attempt started $(date)" >> $L/$N.supervisor.log
    watch $pid $L/$N.heartbeat 600 "" || echo "HUNG, killed $(date)" >> $L/$N.supervisor.log
    wait $pid; code=$?
    [ $code -eq 0 ] && { echo "DONE $(date)" >> $L/$N.supervisor.log; return 0; }
    echo "attempt $attempt ended with code $code $(date)" >> $L/$N.supervisor.log
  done
  return 1
}
T=--tokenizer=tokenizer/stem32k-v2.json
log "sft-readpilot-v4"
[ -f $L/sft-readpilot-v4/final.pt ] || stage sft-readpilot-v4 sft.py --init=$L/sft-v4/final.pt \
  --data_dir=../data/sft-readpilot-v3 --lr=1e-4 --muon_lr=1e-4 --warmup_steps=30 --eval_every=200 \
  --benchmarks=gsm8k,svamp --ckpt_every_min=5 || fail sft-readpilot-v4
log "relabel-readv4"
[ -s ../data/qa/relabel-readv4_nq.jsonl ] || job relabel-readv4 qa.py --relabel=$L/sft-readpilot-v4/final.pt \
  --out=relabel-readv4 || fail relabel-readv4
log "prepare sft-abstain-read-v4"
[ -f ../data/sft-abstain-read-v4/meta.json ] || ../.venv/bin/python prepare_sft.py --out=sft-abstain-read-v4 --seq_len=1024 \
  --qa=1 --qa_demos=relabel-readv4 --tinygsm_shards=1 --tinygsm_groups=100 --gsm8k_repeats=0 --smoltalk_groups=20 $T \
  >> $L/prepare-sft-abstain-read-v4.log 2>&1 || fail prepare-sft-abstain-read-v4
log "sft-abstain-read-v4"
[ -f $L/sft-abstain-read-v4/final.pt ] || stage sft-abstain-read-v4 sft.py --init=$L/sft-readpilot-v4/final.pt \
  --data_dir=../data/sft-abstain-read-v4 --lr=1e-4 --muon_lr=1e-4 --warmup_steps=30 --eval_every=200 \
  --benchmarks=gsm8k,svamp,triviaqa,nq --ckpt_every_min=5 || fail sft-abstain-read-v4
log "rl-abstain-read-v4"
[ -f $L/rl-abstain-read-v4/final.pt ] || stage rl-abstain-read-v4 rl.py --init=$L/sft-abstain-read-v4/final.pt \
  --tasks=math --problems=32 --steps=150 || fail rl-abstain-read-v4
log "vote-read-r1-v4"
[ -s ../data/qa/vote-read-r1-v4.jsonl ] || job vote-read-r1-v4 selfvote.py $L/rl-abstain-read-v4/final.pt \
  --out=vote-read-r1-v4 --k=8 --problems=16000 || fail vote-read-r1-v4
[ -f ../data/sft-vote-read-r1-v4/meta.json ] || ../.venv/bin/python prepare_sft.py --out=sft-vote-read-r1-v4 --seq_len=1024 \
  --messages=vote-read-r1-v4 --qa=1 --qa_demos=relabel-readv4 --qa_chunks=2 --smoltalk_groups=5 --gsm8k_repeats=0 $T \
  >> $L/prepare-sft-vote-read-r1-v4.log 2>&1 || fail prepare-sft-vote-read-r1-v4
log "sft-vote-read-r1-v4"
[ -f $L/sft-vote-read-r1-v4/final.pt ] || stage sft-vote-read-r1-v4 sft.py --init=$L/rl-abstain-read-v4/final.pt \
  --data_dir=../data/sft-vote-read-r1-v4 --lr=5e-5 --muon_lr=5e-5 --warmup_steps=10 --eval_every=50 \
  --benchmarks=gsm8k,svamp --ckpt_every_min=5 || fail sft-vote-read-r1-v4
log "rl-vote-read-r1-v4"
[ -f $L/rl-vote-read-r1-v4/final.pt ] || stage rl-vote-read-r1-v4 rl.py --init=$L/sft-vote-read-r1-v4/final.pt \
  --tasks=math --problems=32 --steps=100 || fail rl-vote-read-r1-v4
log "posteval"
job posteval-v4 posteval.py --val_data=sft-v3 $L/rl-vote-read-r1-v4/final.pt || log "posteval failed"
../.venv/bin/python budget.py rl-vote-read-r1-v4 > $L/budget-v4.txt 2>&1
log "DONE"
echo DONE > $L/post-v4.status
