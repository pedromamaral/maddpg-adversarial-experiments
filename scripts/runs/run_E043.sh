#!/bin/bash
# E043 (A025, D38, KILL-2'): does a blame-share difference reward keep the E026 system table that own-flow credit undoes (K23)?
# All arms: DQN, --credit diff, n=0 training, fixed hotspot, 750 eps, 3 seeds; protocol as E030 (scripts/runs/run_E030.sh).
#  dcW  Deltacom warm start on E026 table, flat eps 0.05   (kill test, H1)
#  spW  SP-86 warm start on E026 table, flat eps 0.05      (control, H2)
#  dcC  Deltacom cold start, usual eps decay 1.0 -> 0.05    (H3, read only if GO)
# CPU only. Run from the repo root on the server. Two chains per seed (6 parallel): dcW then dcC; spW.
cd ~/maddpg-adversarial-experiments; R=$(pwd); RES=host_data/results; O=$RES/E043; mkdir -p $O ~/idqn
docker run --rm -v $R/$O:/r maddpg-exp:latest chown -R $(id -u):$(id -g) /r >/dev/null 2>&1
dr() { n=$1; shift; docker run --rm --name maddpg-E043-$n -e TQDM_DISABLE=1 --cpus 2 -v $R/host_data:/workspace/data -v $R/src:/workspace/src \
  -v $R/configs:/workspace/configs -w /workspace --entrypoint python3 maddpg-exp:latest src/idqn_control.py --learner dqn \
  --credit diff --out data/results/E043/$n --eval-failures 0,4,8 --track-every 100 "$@" > ~/idqn/maddpg-E043-$n.log 2>&1; }
DC="--config configs/v2_deltacom.json"; SP="--config configs/v2_pilot4_lc.json"
WDC="--warm-table data/results/E026_dc/table_best.json --sp-pretrain 50"
WSP="--warm-table data/results/E026_sp/table_best.json --sp-pretrain 50"
dc() { s=$1
  dr dcW_s$s $DC $WDC --eps-start 0.05 --seed $s
  dr dcC_s$s $DC --seed $s
  echo "$(date -u +%m-%d\ %H:%M) E043 dc s$s done" >> ~/idqn/run_E043.done; }
sp() { s=$1
  dr spW_s$s $SP $WSP --eps-start 0.05 --seed $s
  echo "$(date -u +%m-%d\ %H:%M) E043 sp s$s done" >> ~/idqn/run_E043.done; }
for s in 0 1 2; do dc $s & sp $s & done
wait
docker run --rm -v $R/$O:/r maddpg-exp:latest chown -R $(id -u):$(id -g) /r >/dev/null 2>&1
echo "$(date -u +%m-%d\ %H:%M) E043 all done" >> ~/idqn/run_E043.done
