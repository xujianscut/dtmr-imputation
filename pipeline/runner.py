# Run the official DiffPuter main.py unchanged, except DataLoader workers (in-memory array, no effect on the algorithm).
import os, sys, runpy, torch.utils.data as tud
sys.path.insert(0, os.getcwd())
_DL = tud.DataLoader
class DL(_DL):
    def __init__(self, *a, **k):
        k["num_workers"] = 0
        super().__init__(*a, **k)
tud.DataLoader = DL
sys.argv = ["main.py"] + sys.argv[1:]
runpy.run_path("main.py", run_name="__main__")
