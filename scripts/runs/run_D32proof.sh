#!/bin/bash
# D32 proof: base eval of the failure-trained nets with n=8 FIRST, so restore_intact() has already
# reordered the links before n=0/n=2 (as after training). Prediction: fail0/fail2/fail8 equal the originals.
# Writes host_data/results/D32proof/<run>/; originals and D32/ untouched. Run from anywhere on the server.
cd ~/maddpg-adversarial-experiments; R=$(pwd); RES=host_data/results; M=$RES/D32proof; mkdir -p $M ~/idqn
P=${P:-9}; D=~/idqn/run_D32proof.done
job() { run=$1; s=$2; ckpt=$3; final=$4; shift 4; out=$M/$run; mkdir -p $out; cp -n $RES/$run/$ckpt $out/
  name=maddpg-D32proof-$run-s$s
  docker run --rm --name $name -e TQDM_DISABLE=1 --cpus 1 -v $R/host_data:/workspace/data -v $R/src:/workspace/src \
    -v $R/configs:/workspace/configs -w /workspace --entrypoint python3 maddpg-exp:latest src/idqn_control.py --eval-only \
    --out data/results/D32proof/$run "$@" > ~/idqn/$name.log 2>&1
  f=$out/${final%%_seed*}_seed${s}_proof.json
  [ -f $f ] && echo "$(date -u +%m-%d\ %H:%M) ok $run s$s" >> $D || echo "$(date -u +%m-%d\ %H:%M) FAIL $run s$s" >> $D; }
export -f job; export R RES M D
grep -E '^(idqn_p4_rhf|idqn_p4_fail|ac_(local|central)(_duel)?_rhf) ' tools/d32_jobs.txt | grep -E -- '--eval-tag base *$' \
  | sed -E 's/--eval-failures [^ ]+/--eval-failures 8,0,2/; s/--eval-stale [^ ]+/--eval-stale 0/; s/--eval-tag base/--eval-tag proof/' > $M/jobs.txt
[ -n "$DRY" ] && { wc -l < $M/jobs.txt; head -2 $M/jobs.txt; exit; }
xargs -P $P -L 1 bash -c 'job "$@"' _ < $M/jobs.txt
docker run --rm -v $R/$M:/r maddpg-exp:latest chown -R $(id -u):$(id -g) /r >/dev/null 2>&1
echo "$(date -u +%m-%d\ %H:%M) D32proof all done" >> $D
