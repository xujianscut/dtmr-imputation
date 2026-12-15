export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
# activate an environment with the DiffPuter requirements (Python 3.10, torch 2.5)
cd $DIFFPUTER_ROOT
G=(0 2 3 4 5 6); i=0
for t in 2 5 10; do for d in adult default; do for s in 0 1; do
  g=${G[$((i % 6))]}
  python $DTMR_OUT/runner.py --dataname $d --split_idx $s --ratio 60 --max_iter 5 --num_trials $t --gpu $g > $DTMR_OUT/fn_${d}_t${t}_s${s}.log 2>&1 &
  i=$((i+1))
done; done; done
wait
echo DONE > $DTMR_OUT/done_finiteN.flag
