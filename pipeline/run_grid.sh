export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
# activate an environment with the DiffPuter requirements (Python 3.10, torch 2.5)
cd $DIFFPUTER_ROOT
i=0
for job in "adult 1" "default 20" "default 1" "shoppers 20" "shoppers 1"; do
  set -- $job; d=$1; t=$2
  for r in 30 60; do for s in 0 1; do
    g=$((i % 8))
    python $DTMR_OUT/runner.py --dataname $d --split_idx $s --ratio $r --max_iter 5 --num_trials $t --gpu $g > $DTMR_OUT/grid_${d}_t${t}_r${r}_s${s}.log 2>&1 &
    i=$((i+1))
  done; done
done
wait
echo DONE > $DTMR_OUT/done_grid.flag
