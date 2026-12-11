#!/bin/bash
# E042 (D35): which part of per-decision credit makes SP-86 3x learn? Step reward on live decisions only.
#  A  dqn, gamma 0    B  dqn, gamma 0.95 + target net    C  MADDPG-LC, gamma 0      x seeds 0-2
# Recipe = the existing flow arms: idqn_p4 (DQN defaults), ac_local_p4 (--batch 256 --updates 20, run_ac4.sh).
# SMOKE=1: 8 episodes of each arm + flow DQN/LC, to check the flow path still reproduces idqn_p4 / ac_local_p4.
# CPU only, 9 parallel, 1 cpu each. Run from anywhere on the server.
cd ~/maddpg-adversarial-experiments; R=$(pwd); O=host_data/results/E042; mkdir -p $O ~/idqn
D=~/idqn/run_E042.done
dr() { n=$1; out=$2; shift 2; docker run --rm --name maddpg-E042-$n -e TQDM_DISABLE=1 --cpus 1 -v $R/host_data:/workspace/data \
  -v $R/src:/workspace/src -v $R/configs:/workspace/configs -w /workspace --entrypoint python3 maddpg-exp:latest \
  src/idqn_control.py --config configs/v2_pilot4_lc.json --out data/results/E042/$out "$@" > ~/idqn/maddpg-E042-$n.log 2>&1
  rc=$?; echo "$(date -u +%m-%d\ %H:%M) $([ $rc = 0 ] && echo ok || echo FAIL) $n" >> $D; }
A="--credit step-live --gamma 0"; B="--credit step-live --gamma 0.95"; C="--learner ac --critic local --batch 256 --updates 20"
if [ -n "$SMOKE" ]; then
  X="--seed 0 --episodes 8 --eval-failures 0 --eval-episodes 1"
  dr smoke_flowdqn smoke/flowdqn $X & dr smoke_flowlc smoke/flowlc $C $X &
  dr smoke_A smoke/A $A $X & dr smoke_B smoke/B $B $X & dr smoke_C smoke/C $C $A $X & wait; tail -n 5 $D; exit
fi
E="--eval-failures 0,4,8"
for s in 0 1 2; do
  dr A_s$s A_s$s $A --seed $s $E & dr B_s$s B_s$s $B --seed $s $E & dr C_s$s C_s$s $C $A --seed $s $E &
done; wait
docker run --rm -v $R/$O:/r maddpg-exp:latest chown -R $(id -u):$(id -g) /r >/dev/null 2>&1
echo "$(date -u +%m-%d\ %H:%M) E042 all done" >> $D
