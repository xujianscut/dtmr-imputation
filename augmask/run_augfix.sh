# (originally queued after the held-out draws finished)
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
# activate an environment with the DiffPuter requirements (Python 3.10, torch 2.5)
cd $DTMR_OUT
i=0
for sc in aug aug2; do for d in bike california; do for s in 0 1 2; do
  echo "$sc $d $s $(echo 0 2 3 4 5 6 | cut -d" " -f$((i % 6 + 1)))"; i=$((i+1))
done; done; done | xargs -P 6 -L 1 sh -c "CUDA_VISIBLE_DEVICES=\$3 python \$0.py --data \$1 --p 0.6 --seed \$2 --out \$0_fix.jsonl > logs/\$0fix_\$1_\$2.log 2>&1"
echo DONE > done_augfix.flag
