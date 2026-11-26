"""Run a question script, but if it asks for a model that q1 is still training,
wait for q1 to save it instead of training a duplicate copy.
Usage: python logs/wait_for_q1.py q3.py --mode full"""
import os, sys, time, runpy
ML3 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ML3)
os.chdir(ML3)
import shared_models as SM

Q1_MODELS = {"mlp_matched_clean", "mlp_matched_perm", "cnn_matched_clean", "cnn_matched_perm"}

def q1_running():
    return os.system("pgrep -f 'q1.py --mode full' >/dev/null") == 0

_orig = SM.get_or_train
def get_or_train(name, *a, **k):
    meta = os.path.join(ML3, "results", "shared", f"meta_{name}.json")
    if name in Q1_MODELS and not os.path.exists(meta) and q1_running():
        print(f"[wait] {name} is still being trained by q1 -- waiting for it", flush=True)
        while not os.path.exists(meta) and q1_running():
            time.sleep(30)
        time.sleep(20)  # let q1 finish writing the checkpoint
        print(f"[wait] {name} ready, continuing", flush=True)
    return _orig(name, *a, **k)
SM.get_or_train = get_or_train

script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(os.path.join(ML3, script), run_name="__main__")
