#!/bin/bash
# D32 (+P3, D34): eval-only re-runs of every learner cell paper1_tables.py reads, saving per-episode
# pdr_series (paired-episode CIs, A050). Jobs from tools/d32_jobs.txt (tools/d32_plan.py).
# Writes to a MIRROR tree host_data/results/D32/<run>/ with the original file names; originals untouched.
# tools/d32_check.py compares mirror vs original means before anything is promoted (Pedro decides).
# Run from the repo root on the server. P parallel jobs (1 cpu each). SMOKE=<regex>: first matching job only, 1 episode.
cd ~/maddpg-adversarial-experiments; R=$(pwd); RES=host_data/results; M=$RES/D32; mkdir -p $M ~/idqn
P=${P:-10}; D=~/idqn/run_D32.done
job() { run=$1; s=$2; ckpt=$3; final=$4; shift 4; out=$M/$run; mkdir -p $out; cp -n $RES/$run/$ckpt $out/
  tag=$(echo "$@" | sed 's/.*--eval-tag \([^ ]*\).*/\1/'); name=maddpg-D32-$(echo $run | tr / _)-s$s-$tag
  extra=""; [ -n "$SMOKE" ] && extra="--eval-episodes 1"
  docker run --rm --name $name -e TQDM_DISABLE=1 --cpus 1 -v $R/host_data:/workspace/data -v $R/src:/workspace/src \
    -v $R/configs:/workspace/configs -w /workspace --entrypoint python3 maddpg-exp:latest src/idqn_control.py --eval-only \
    --out data/results/D32/$run "$@" $extra > ~/idqn/$name.log 2>&1
  pre=${final%%_seed*}; [ "$tag" = base ] && mv -f $out/${pre}_seed${s}_base.json $out/$final
  [ -f $out/$final ] && echo "$(date -u +%m-%d\ %H:%M) ok $run $final" >> $D || echo "$(date -u +%m-%d\ %H:%M) FAIL $run $final" >> $D; }
export -f job; export R RES M D SMOKE
if [ -n "$SMOKE" ]; then grep -m1 -E "$SMOKE" tools/d32_jobs.txt | while read -r l; do job $l; done; tail -n 1 $D; exit; fi
xargs -P $P -L 1 bash -c 'job "$@"' _ < tools/d32_jobs.txt
docker run --rm -v $R/$M:/r maddpg-exp:latest chown -R $(id -u):$(id -g) /r >/dev/null 2>&1
echo "$(date -u +%m-%d\ %H:%M) D32 all done" >> $D
