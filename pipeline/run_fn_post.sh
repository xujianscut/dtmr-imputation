until [ -f $DTMR_OUT/done_finiteN.flag ]; do sleep 120; done
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
# activate an environment with the DiffPuter requirements (Python 3.10, torch 2.5)
cd $DTMR_OUT
python ana_fn.py > ana_fn.log 2>&1
i=0
for t in 2 5 10; do for d in adult default; do for s in 0 1; do
  echo "$d 60 $s $t $(echo 0 2 3 4 5 6 | cut -d" " -f$((i % 6 + 1)))"; i=$((i+1))
done; done; done | xargs -P 6 -L 1 sh -c "python report2.py --data \$0 --ratio \$1 --split \$2 --trials \$3 --K 20 --gpu \$4 > log_r2_\$0_\$1_\$2_\$3.log 2>&1"
OMP_NUM_THREADS=4 python analyze_draws.py > analyze_draws.log 2>&1
echo DONE > done_fn_post.flag
