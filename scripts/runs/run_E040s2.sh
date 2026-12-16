#!/bin/bash
# E040 stage 2 (A043, D31): step vs flow MADDPG-LC on Geant2012 10x, fixed hotspot, n=0 training, 750 eps, seeds 0-2.
#  step: E037 pipeline -> host_data/results/E040s2_step_s<s> (flat: run_eval.sh needs a flat run name); (standalone runner LC-Simple, config training.seed) + run_eval.sh policy/ECMP/greedy n=0/4/8, 20 paired eps.
#  flow: E021 pipeline (idqn_control --learner ac --critic local --batch 256 --updates 20), eval n=0/4/8 + whole-obs shuffle n=0.
#  screen: own_flow_effect.py --load 10 with 2 extra seeds (headroom SE).
# Configs configs/v2_zoo_geant2012_10x_s{0,1,2}.json differ from v2_zoo_geant2012.json only in load (10x) and training.seed.
# Run from the repo root on the server. Done markers in ~/idqn/run_E040s2.done.
cd ~/maddpg-adversarial-experiments; R=$(pwd); RES=host_data/results; O=$RES/E040s2; mkdir -p $O ~/idqn
D=~/idqn/run_E040s2.done; MNT="-v $R/host_data:/workspace/data -v $R/src:/workspace/src -v $R/configs:/workspace/configs"
dr() { n=$1; shift; docker run --rm --name maddpg-E040s2-$n -e TQDM_DISABLE=1 --cpus 2 $MNT -v $R/tools:/workspace/tools -w /workspace \
  --entrypoint python3 maddpg-exp:latest "$@" > ~/idqn/maddpg-E040s2-$n.log 2>&1; }
step() { s=$1; run=E040s2_step_s$s; cfg=configs/v2_zoo_geant2012_10x_s$s.json; mkdir -p $RES/$run
  docker run --rm --name maddpg-E040s2-step_s$s --gpus all --cpus 2 -e TQDM_DISABLE=1 $MNT -v $R/host_logs:/workspace/logs \
    maddpg-exp:latest python src/standalone_experiment_runner.py --config $cfg --gpu 0 --phase train \
    --results-dir data/results/$run --variants LC-Simple > ~/idqn/maddpg-E040s2-step_s$s.log 2>&1
  LOAD=10 EVAL_NAME=E040s2_eval DOCKER_EXTRA="--cpus 2" NO_ATTR=1 RULES="policy random+flow greedy" TQDM_DISABLE=1 \
    bash tools/run_eval.sh $run $cfg LC-Simple "0 4 8" > ~/idqn/maddpg-E040s2-step_eval_s$s.log 2>&1
  echo "$(date -u +%m-%d\ %H:%M) E040s2 step s$s done" >> $D; }
flow() { s=$1; cfg=configs/v2_zoo_geant2012_10x_s$s.json; F="--learner ac --critic local --seed $s --out data/results/E040s2/flow"
  dr flow_s$s src/idqn_control.py --config $cfg $F --batch 256 --updates 20 --eval-failures 0,4,8
  dr flow_shufall_s$s src/idqn_control.py --config $cfg $F --eval-only --eval-shuffle all --eval-failures 0
  echo "$(date -u +%m-%d\ %H:%M) E040s2 flow s$s done" >> $D; }
screen() { s=$1; dr screen_sd$s tools/own_flow_effect.py --src src --episodes 20 --config configs/v2_zoo_geant2012.json --load 10 \
  --seed $s --out data/results/E040s2/screen_L10_sd$s.json; echo "$(date -u +%m-%d\ %H:%M) E040s2 screen sd$s done" >> $D; }
for s in 0 1 2; do step $s & flow $s & done
screen 1 & screen 2 &
wait
docker run --rm -v $R/$O:/r maddpg-exp:latest chown -R $(id -u):$(id -g) /r >/dev/null 2>&1
echo "$(date -u +%m-%d\ %H:%M) E040s2 all done" >> $D
