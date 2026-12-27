"""Read GPU load and TensorBoard ETA. Run python scripts/utils/monitor_training.py --watch 5."""
import argparse
import os
from datetime import datetime, timedelta
from pathlib import Path
import re
import subprocess
import time

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def gpu_status():
    fields = "index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw"
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
            text=True, timeout=5, stderr=subprocess.STDOUT,
        )
        for line in output.splitlines():
            idx, name, util, used, total, temp, watts = [v.strip() for v in line.split(",")]
            print(f"GPU {idx}  {name}  利用率 {util}%  显存 {used}/{total} MiB  {temp}°C  {watts} W")
    except (OSError, subprocess.SubprocessError, ValueError):
        print("无法读取 GPU，请检查 nvidia-smi")


def active(event):
    # TensorBoard filenames end with the writer process ID and a sequence number.
    match = re.search(r"\.(\d+)\.\d+$", event.name)
    if not match:
        return False
    try:
        cmd = Path("/proc", match[1], "cmdline").read_bytes()
        return b"train.py" in cmd
    except OSError:
        return False


def progress(event, events, start):
    print("训练目录", event.parent)
    cfg = event.parent / "params/agent.yaml"
    if not cfg.exists():
        print("正在等待训练配置")
        return
    params = dict(re.findall(r"^(\w+): (.+)$", cfg.read_text(), re.M))
    if "max_iterations" not in params:
        return
    total = int(params["max_iterations"])
    events.Reload()
    tag = "Perf/total_iter_time"
    if tag not in events.Tags()["scalars"]:
        print("尚无迭代耗时记录" if active(event) else "没有检测到本机训练进程或迭代记录")
        return
    points = events.Scalars(tag)
    last = points[-1]
    if start is None:
        if params.get("resume") == "true":
            match = re.search(r"model_(\d+)\.pt$", params.get("load_checkpoint", ""))
            if not match:
                print(f"当前日志步数 {last.step}，续训请用 --start 指定此前已完成的轮数")
                return
            start = int(match[1]) + 1
        else:
            start = 0
    done = max(1, last.step - start)
    print(f"已记录 {done:,}/{total:,} 轮 ({done/total:.3%})  日志更新于 {datetime.fromtimestamp(last.wall_time):%H:%M:%S}")
    if done >= total:
        print("已达到目标轮数")
        return
    if not active(event):
        print("没有检测到对应的本机训练进程，暂停估算")
        return
    # Step zero is a preview of the first rollout. Ignore warm-up once regular samples exist.
    recent = [p for p in points[-11:] if p.step > 0]
    if len(recent) >= 2:
        first = recent[0]
        seconds = (last.wall_time - first.wall_time) / max(1, last.step - first.step)
        label = f"最近 {last.step-first.step} 轮"
    elif recent and points[0].step == 0 and last.step > 1:
        seconds = (last.wall_time - points[0].wall_time) / (last.step - 1)
        label = "已排除首轮，粗估"
    elif recent:
        seconds = last.value
        label = "首个日志窗口，粗估"
    else:
        print(f"首轮耗时 {last.value:.2f} 秒，等待第一个完整日志窗口再估算")
        return
    if seconds <= 0:
        return
    finish = datetime.fromtimestamp(last.wall_time) + timedelta(seconds=(total-done)*seconds)
    if time.time()-last.wall_time > max(120, seconds*int(params.get("log_interval",10))*3):
        print("日志长时间未更新，暂停估算")
        return
    remaining = int((finish-datetime.now()).total_seconds())
    if remaining <= 0:
        print("等待下一次日志更新")
        return
    hours, rem = divmod(remaining, 3600)
    print(f"{label}  {seconds:.3f} 秒/轮  预计剩余 {hours} 小时 {rem//60:02d} 分 {rem%60:02d} 秒")
    print(f"预计结束 {finish:%Y-%m-%d %H:%M:%S}（本机时间）")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path, help="指定训练日志目录，默认使用最近活跃的任务")
    parser.add_argument("--watch", type=float, default=0, help="刷新间隔（秒），默认只查询一次")
    parser.add_argument("--start", type=int, help="续训前已完成轮数，例如 model_500.pt 对应 501")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2] / "logs/rsl_rl"
    previous = None
    while True:
        if args.watch and os.isatty(1):
            print("\033[2J\033[H", end="")
        print(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        gpu_status()
        files = args.run.glob("events.out.tfevents.*") if args.run else root.glob("*/*/events.out.tfevents.*")
        event = max(files, key=lambda f: (active(f), f.stat().st_mtime), default=None)
        if event:
            if event != previous:
                events = EventAccumulator(str(event), size_guidance={"scalars": 0})
                previous = event
            progress(event, events, args.start)
        else:
            print("尚未找到 TensorBoard 日志")
        if args.watch <= 0:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
