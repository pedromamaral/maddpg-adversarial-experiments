#!/bin/bash
# K29 check: n=8 FIRST, then n=0, so n=0 is measured in the post-restore link order.
#  - 12 SP-86 nets trained WITHOUT failures (native order = build): does the reordering cost them PDR?
#  - 3 E028 SP-86 nets without the fallback margin (E033 arm A): n=0 in their native (post-restore) order,
#    to compare with E028's own fail0. Only fail0 is meant to be read (fail8 ep 1 is in build order).
# Writes host_data/results/K29check/<name>/; everything else untouched. Run from anywhere on the server.
cd ~/maddpg-adversarial-experiments; R=$(pwd); RES=host_data/results; M=$RES/K29check; mkdir -p $M ~/idqn
P=${P:-8}; D=~/idqn/run_K29check.done
job() { run=$1; s=$2; src=$3; shift 3; name=$(echo $run | tr / _); out=$M/$name; mkdir -p $out; cp -n $RES/$src $out/
  c=maddpg-K29-$name-s$s
  docker run --rm --name $c -e TQDM_DISABLE=1 --cpus 1 -v $R/host_data:/workspace/data -v $R/src:/workspace/src \
    -v $R/configs:/workspace/configs -w /workspace --entrypoint python3 maddpg-exp:latest src/idqn_control.py --eval-only \
    --out data/results/K29check/$name "$@" > ~/idqn/$c.log 2>&1
  ls $out/*_seed${s}_k29.json >/dev/null 2>&1 && r=ok || r=FAIL
  echo "$(date -u +%m-%d\ %H:%M) $r $name s$s" >> $D; }
export -f job; export R RES M D
{ grep -E '^(idqn_p4|idqn_p4_rh|ac_local_p4|ac_central_p4) ' tools/d32_jobs.txt | grep -E -- '--eval-tag base *$' \
    | sed -E 's/--eval-failures [^ ]+/--eval-failures 8,0/; s/--eval-stale [^ ]+/--eval-stale 0/; s/--eval-tag base/--eval-tag k29/' \
    | awk '{run=$1; s=$2; ck=$3; $1=$2=$3=$4=""; print run, s, run "/" ck, $0}'
  for s in 0 1 2; do echo "E028_sp_nofb $s E028/sp_s$s/qnet_seed$s.pt --learner dqn --seed $s --config configs/v2_pilot4_lc.json --eval-failures 8,0 --eval-stale 0 --eval-tag k29"; done
} > $M/jobs.txt
[ -n "$DRY" ] && { wc -l < $M/jobs.txt; cat $M/jobs.txt; exit; }
xargs -P $P -L 1 bash -c 'job "$@"' _ < $M/jobs.txt
docker run --rm -v $R/$M:/r maddpg-exp:latest chown -R $(id -u):$(id -g) /r >/dev/null 2>&1
echo "$(date -u +%m-%d\ %H:%M) K29check all done" >> $D
