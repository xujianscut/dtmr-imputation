export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
# activate an environment with the DiffPuter requirements (Python 3.10, torch 2.5)
cd $DIFFPUTER_ROOT
i=0
for r in 30 60; do for s in 0 1; do
  python main.py --dataname adult --split_idx $s --ratio $r --max_iter 5 --gpu $i > $DTMR_OUT/log_r${r}_s${s}.log 2>&1 &
  i=$((i+1))
done; done
wait
echo DONE > $DTMR_OUT/done.flag
