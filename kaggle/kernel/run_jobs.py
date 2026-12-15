"""Kernel Kaggle (GPU): chạy danh sách job "config:seed" rồi nén kết quả vào /kaggle/working/runs.zip.
Danh sách JOBS (và SPLITS) được push_kernel.sh chèn vào đầu file.
GĐ4: sau mỗi job, chạy luôn eval_suite trên GPU: --split dev (có metric) và --split test (CHỈ lưu dự đoán).
P0-B: SPLITS mặc định chỉ ["dev"]. Chỉ thêm "test" cho lần chấm test duy nhất của GĐ5, sau preregistration (P0-7).
P0-4: sau eval_suite, model.pt chuyển sang /kaggle/working/models/<run_id>.pt (KHÔNG vào runs.zip, 531 MB/run);
tải về máy chỉ runs.zip (kaggle kernels output ... --file-pattern "runs\.zip"), model tải riêng khi cần (P0-5, P0-7)."""
import glob
import os
import shutil
import subprocess
import sys

src = glob.glob("/kaggle/input/**/train.py", recursive=True)[0]
proj = "/kaggle/working/proj"
shutil.copytree(os.path.dirname(src), proj, dirs_exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "seqeval", "sklearn-crfsuite", "underthesea"], check=False)
SPLITS = globals().get("SPLITS", ["dev"])
for j in JOBS:  # noqa: F821  (JOBS được push_kernel.sh chèn vào đầu file)
    cfg, seed = j.split(":")
    print("=" * 20, j, flush=True)
    before = set(glob.glob(f"{proj}/experiments/runs/*"))
    subprocess.run([sys.executable, "-X", "utf8", "train.py", "--config", cfg, "--seed", seed], cwd=proj, check=False)
    new = sorted(set(glob.glob(f"{proj}/experiments/runs/*")) - before)
    if new and os.path.exists(f"{new[-1]}/model.pt") and os.path.exists(f"{proj}/scripts/eval_suite.py"):
        for split in SPLITS:
            subprocess.run([sys.executable, "-X", "utf8", "scripts/eval_suite.py", "--run", new[-1], "--split", split],
                           cwd=proj, check=False)
    if new and os.path.exists(f"{new[-1]}/model.pt"):
        os.makedirs("/kaggle/working/models", exist_ok=True)
        shutil.move(f"{new[-1]}/model.pt", f"/kaggle/working/models/{os.path.basename(new[-1])}.pt")
    shutil.make_archive("/kaggle/working/runs", "zip", f"{proj}/experiments")   # nén lại sau MỖI job: lỗi giữa chừng vẫn còn log
shutil.rmtree(proj)  # giữ output gọn: runs.zip (+ models/)
