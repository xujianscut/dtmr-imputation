# Train on Few Draws, Report for the Loss

Code, masks and per-model scores for the paper

> Jian Xu, Delu Zeng, Qibin Zhao. *Train on Few Draws, Report for the Loss: What Self-Training Diffusion Imputers Should Feed Back and Return.*

Self-training diffusion imputers average posterior draws twice: to build the next training table and to report the imputation. The paper separates the two uses. **DTMR (draw-train, mean-report)** feeds back joint draws, and computes a point estimate that matches the loss (the mean for squared error, the median for absolute error, a vote for accuracy) only when one is requested.

Every experiment runs the authors' [DiffPuter](https://github.com/hengruizhang98/DiffPuter) code at commit `2fa5537`. The model, sampler, training schedule and data processing are unchanged. The only addition is a wrapper that sets the data-loader worker count to zero. The number of averaged draws is DiffPuter's own `--num_trials` argument.

## Layout

| Path | Contents |
|---|---|
| `pipeline/` | Data preparation, EM training runs, held-out draws, scoring |
| `masks/` | Every MCAR mask used, in DiffPuter's `datasets/<name>/masks/` layout |
| `results/` | Per-model scores (`*.jsonl`); every table and figure is built from these files |
| `figures/` | `make_tables.py` and `make_figs.py`, which rebuild all tables and figures from `results/` |
| `synthetic/` | Controlled test of the finite-N recursion (Figure 4) |
| `augmask/` | Masked-loss training with augmented fills (Appendix B) |

## Rebuild the tables and figures

This step needs only numpy and matplotlib.

```bash
cd figures
python make_tables.py   # LaTeX rows of all tables
python make_figs.py     # fig_puzzle, fig_rounds, fig_synth, fig_K
```

## Rerun the experiments

1. Clone DiffPuter, check out `2fa5537` and install its requirements. We used Python 3.10 and torch 2.5.1.
2. Set the two paths:

   ```bash
   export DIFFPUTER_ROOT=/path/to/DiffPuter
   export DTMR_OUT=/path/to/this/repo/pipeline
   ```

3. Prepare the data. `pipeline/prep.py` (Adult) and `pipeline/prep2.py` (Default, Shoppers) download the data and use DiffPuter's 70/30 split with its fixed seed. Then copy `masks/` into `$DIFFPUTER_ROOT/datasets/` so that the masks are exactly those used in the paper.
4. Train. The training fill is the mean of `--num_trials` draws. `N=20` is the repository default, and `N=1` is DTMR.
   - `run_dp.sh` and `run_grid.sh` run the main grid: three datasets at 30% and 60% missingness, `N` in {1, 20}, five EM rounds.
   - Default at 30% uses masks 0 and 2. Mask 1 has a code bit that is constant on the observed cells, so DiffPuter's standardisation returns NaN. That run uses the same `runner.py` command with `--split_idx 2`.
   - `run_finiteN.sh` and `run_r3.sh` run the 60% sweeps: `N` in {2, 5, 10}, plus masks 2 and 3 for Adult and Shoppers and masks 2 and 5 for Default.
   - `gen_masks23.py` and `gen_mask_default5.py` create these extra masks with fixed seeds. Default masks 3 and 4 had the same constant bit and are not used.
5. Score.
   - `report2.py` (driven by `run_report2.sh`, `run_fn_post.sh` and `run_r3.sh`) saves 20 joint draws of the test rows from each final model.
   - `analyze_draws.py` scores every saved draw file and writes `draws_scores.jsonl`.
   - `ana_grid.py`, `ana_fn.py`, `spread.py` and `frac_fill.py` score the fed-back training tables.
   - `marginal_ctrl.py` computes the marginal-sampling control.
6. Run the synthetic test and AugMask.
   - `synthetic/synthN.py` runs the controlled finite-N test.
   - `augmask/run_augfix.sh` runs `aug.py` and `aug2.py` on Bike and California, which are fetched through scikit-learn.

The launch scripts assign jobs to GPUs by index; adjust these to your machine.

## License

MIT for the code in this repository. DiffPuter and the datasets keep their own licenses.
