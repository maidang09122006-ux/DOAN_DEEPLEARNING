"""Kernel Kaggle (GPU), P0-7: dự đoán TEST một lần cho 3 run R4 đã huấn luyện (preregistration mục 2).

Đầu vào: dataset ds201-slu-bundle (code + data) và output của kernel ds201-p04-s2a, ds201-p04-s2b
(runs.zip + models/<run_id>.pt). Không huấn luyện lại.
Mỗi run: dựng lại thư mục run, nạp model.pt, chạy eval_suite --split dev --only orig để kiểm Slot F1 khớp
metrics.json (lệch > 0,002 thì dừng, không dự đoán test), rồi eval_suite --split test (CHỈ lưu dự đoán).
Output: /kaggle/working/runs.zip chứa suite_preds_test/, suite_orig.json, log và sha256 của model. Không chứa model.
"""
import glob
import hashlib
import os
import shutil
import subprocess
import sys
import zipfile

src = glob.glob("/kaggle/input/**/train.py", recursive=True)[0]
proj = "/kaggle/working/proj"
shutil.copytree(os.path.dirname(src), proj, dirs_exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "seqeval", "sklearn-crfsuite", "underthesea"], check=False)

# thư mục run R4: đã giải nén sẵn, hoặc nằm trong runs.zip của kernel nguồn
cfgs = [p for p in glob.glob("/kaggle/input/**/config.yaml", recursive=True)
        if os.path.basename(os.path.dirname(p)).startswith("p04_r4_s")]
if not cfgs:
    for z in glob.glob("/kaggle/input/**/runs.zip", recursive=True):
        with zipfile.ZipFile(z) as f:
            f.extractall("/kaggle/working/src")
    cfgs = [p for p in glob.glob("/kaggle/working/src/**/config.yaml", recursive=True)
            if os.path.basename(os.path.dirname(p)).startswith("p04_r4_s")]
run_src = sorted({os.path.dirname(p) for p in cfgs})
models = {os.path.basename(p)[:-3]: p for p in glob.glob("/kaggle/input/**/p04_r4_s*.pt", recursive=True)}
print("runs:", [os.path.basename(r) for r in run_src], "models:", sorted(models), flush=True)
assert len(run_src) == 3 and len(models) == 3, "cần đúng 3 run R4 và 3 model"

out = f"{proj}/experiments/runs"
os.makedirs(out, exist_ok=True)
log = []
for r in run_src:
    rid = os.path.basename(r)
    rd = f"{out}/{rid}"
    shutil.copytree(r, rd, dirs_exist_ok=True)
    for sub in ("suite_preds", "suite_preds_test"):
        shutil.rmtree(f"{rd}/{sub}", ignore_errors=True)
    shutil.copy(models[rid], f"{rd}/model.pt")
    h = hashlib.sha256(open(f"{rd}/model.pt", "rb").read()).hexdigest()
    open(f"{rd}/model_sha256.txt", "w").write(h + "\n")
    print("=" * 20, rid, "model sha256", h, flush=True)
    chk = subprocess.run([sys.executable, "-X", "utf8", "scripts/eval_suite.py", "--run", rd, "--split", "dev", "--only", "orig"],
                         cwd=proj, capture_output=True, text=True)
    open(f"{rd}/check_dev.log", "w").write(chk.stdout + chk.stderr)
    print(chk.stdout[-600:], chk.stderr[-600:], flush=True)
    if chk.returncode != 0:
        log.append(f"{rid}: KIỂM TRA DEV LỖI, không dự đoán test")
        continue
    t = subprocess.run([sys.executable, "-X", "utf8", "scripts/eval_suite.py", "--run", rd, "--split", "test"],
                       cwd=proj, capture_output=True, text=True)
    open(f"{rd}/predict_test.log", "w").write(t.stdout + t.stderr)
    print(t.stdout[-400:], t.stderr[-600:], flush=True)
    log.append(f"{rid}: dev ok, test {'ok' if t.returncode == 0 else 'LỖI'}")
    os.remove(f"{rd}/model.pt")

with zipfile.ZipFile("/kaggle/working/runs.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in glob.glob(f"{out}/*/**", recursive=True):
        rel = os.path.relpath(p, f"{proj}/experiments")
        if os.path.isfile(p) and ("suite_preds_test" in rel or rel.endswith((".log", "suite_orig.json", "model_sha256.txt"))):
            z.write(p, rel)
print("\n".join(log), flush=True)
shutil.rmtree(proj)
shutil.rmtree("/kaggle/working/src", ignore_errors=True)
