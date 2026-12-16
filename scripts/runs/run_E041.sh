#!/bin/bash
# E041 (A052, D34): credit-signal measurement, rules only (ECMP rollouts), 20 eps, traffic seed 20240601.
# r1 = rerun 12-10 with the training reward (first run, results/E041, used a legacy reward: invalid).
# SP-86 3x, Deltacom 8x, Geant2012 10x; one container per graph, 1 cpu each. Out host_data/results/E041r1/<g>.{json,npz}.
# Run from the repo root on the server. Done markers in ~/idqn/run_E041r1.done. Compare: python3 tools/e041_compare.py
cd ~/maddpg-adversarial-experiments; R=$(pwd); O=host_data/results/E041r1; mkdir -p $O ~/idqn; D=~/idqn/run_E041r1.done
one() { g=$1; cfg=$2; load=$3
  docker run --rm --name maddpg-E041r1-$g -e TQDM_DISABLE=1 --cpus 1 -v $R/host_data:/workspace/data -v $R/src:/workspace/src \
    -v $R/configs:/workspace/configs -v $R/tools:/workspace/tools -w /workspace --entrypoint python3 maddpg-exp:latest \
    tools/credit_signal.py --src src --config $cfg --load $load --episodes 20 --out data/results/E041r1/$g.json \
    > ~/idqn/maddpg-E041r1-$g.log 2>&1
  [ -f $O/$g.json ] && echo "$(date -u +%m-%d\ %H:%M) E041 $g done" >> $D || echo "$(date -u +%m-%d\ %H:%M) E041 $g FAIL" >> $D; }
one sp86 configs/v2_pilot4_lc.json 3 &
one deltacom configs/v2_deltacom.json 8 &
one geant2012 configs/v2_zoo_geant2012_10x_s0.json 10 &
wait
docker run --rm -v $R/$O:/r maddpg-exp:latest chown -R $(id -u):$(id -g) /r >/dev/null 2>&1
echo "$(date -u +%m-%d\ %H:%M) E041 all done" >> $D
