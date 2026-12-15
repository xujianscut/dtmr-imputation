export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
# activate an environment with the DiffPuter requirements (Python 3.10, torch 2.5)
cd $DTMR_OUT
i=0
for d in adult default shoppers; do for r in 30 60; do
  if [ $d = default ] && [ $r = 30 ]; then S="0 2"; else S="0 1"; fi
  for s in $S; do for t in 20 1; do
    echo "$d $r $s $t $(echo 0 2 3 4 5 6 | cut -d" " -f$((i % 6 + 1)))"; i=$((i+1))
  done; done
done; done | xargs -P 6 -L 1 sh -c "python report2.py --data \$0 --ratio \$1 --split \$2 --trials \$3 --K 20 --gpu \$4 > log_r2_\$0_\$1_\$2_\$3.log 2>&1"
echo DONE > done_report2.flag
