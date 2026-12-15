# Round-3 runs: Shoppers N sweep + extra masks (adult 2,3; default 2,5; shoppers 2,3) for N in {1,2,20}, rate 60.
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
# activate an environment with the DiffPuter requirements (Python 3.10, torch 2.5)
cd $DIFFPUTER_ROOT
awk "{print \$0, (NR-1)%8}" $DTMR_OUT/jobs_r3.txt | xargs -P 16 -L 1 sh -c "python $DTMR_OUT/runner.py --dataname \$0 --split_idx \$1 --ratio 60 --max_iter 5 --num_trials \$2 --gpu \$3 > $DTMR_OUT/r3_\$0_t\$2_s\$1.log 2>&1"
echo DONE > $DTMR_OUT/done_r3_train.flag
cd $DTMR_OUT
python ana_fn.py > ana_fn_r3.log 2>&1
awk "{print \$1, 60, \$2, \$3, (NR-1)%8}" jobs_r3.txt | xargs -P 8 -L 1 sh -c "python report2.py --data \$0 --ratio \$1 --split \$2 --trials \$3 --K 20 --gpu \$4 > log_r2_\$0_\$1_\$2_\$3.log 2>&1"
OMP_NUM_THREADS=4 python analyze_draws.py > analyze_draws_r3.log 2>&1
echo DONE > done_r3.flag
