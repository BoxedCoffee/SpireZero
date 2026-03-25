from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from spirezero.windows_job import WindowsJob
from scripts.run_parity import _write_commmod_config


def _latest_parity_dir(out_root: Path) -> Path | None:
    if not out_root.exists():
        return None
    candidates = [p for p in out_root.iterdir() if p.is_dir()]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _auto_play(*, window_title_contains: str, play_button_text: str, timeout_s: float) -> None:
    ps = (
        "$ErrorActionPreference='Stop';"
        "Add-Type -AssemblyName UIAutomationClient,UIAutomationTypes;"
        f"$title='{window_title_contains}';"
        f"$btn='{play_button_text}';"
        f"$timeout={float(timeout_s)};"
        "$sw=[Diagnostics.Stopwatch]::StartNew();"
        "while($sw.Elapsed.TotalSeconds -lt $timeout){"
        "  $root=[Windows.Automation.AutomationElement]::RootElement;"
        "  $wins=$root.FindAll([Windows.Automation.TreeScope]::Children,[Windows.Automation.Condition]::TrueCondition);"
        "  $win=$null;"
        "  foreach($w in $wins){"
        "    try { $n=$w.Current.Name } catch { continue }"
        "    if($n -like ('*' + $title + '*')){ $win=$w; break }"
        "  }"
        "  if($win){"
        "    $actualTitle=$win.Current.Name;"
        "    $bcond=New-Object Windows.Automation.AndCondition("
        "      (New-Object Windows.Automation.PropertyCondition([Windows.Automation.AutomationElement]::NameProperty,$btn)),"
        "      (New-Object Windows.Automation.PropertyCondition([Windows.Automation.AutomationElement]::ControlTypeProperty,[Windows.Automation.ControlType]::Button))"
        "    );"
        "    $button=$win.FindFirst([Windows.Automation.TreeScope]::Descendants,$bcond);"
        "    if($button){"
        "      $pattern=$button.GetCurrentPattern([Windows.Automation.InvokePattern]::Pattern);"
        "      $pattern.Invoke();"
        "      exit 0;"
        "    }"
        "    $ws = New-Object -ComObject WScript.Shell;"
        "    $null = $ws.AppActivate($actualTitle);"
        "    $ws.SendKeys('{ENTER}');"
        "    exit 0;"
        "  }"
        "  Start-Sleep -Milliseconds 250;"
        "}"
        "exit 1;"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=False)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--launch", type=str, required=True)
    parser.add_argument("--auto-play", action="store_true")
    parser.add_argument("--auto-play-delay", type=float, default=2.0)
    parser.add_argument("--auto-play-timeout", type=float, default=30.0)
    parser.add_argument("--launcher-window-title", type=str, default="ModTheSpire")
    parser.add_argument("--launcher-play-button", type=str, default="Play")

    parser.add_argument("--resume-from", type=str, default="")

    parser.add_argument("--stall-timeout", type=float, default=90.0)
    parser.add_argument("--restart-delay", type=float, default=2.0)
    parser.add_argument("--max-restarts", type=int, default=9999)

    parser.add_argument("--sweep-count", type=int, default=50)
    parser.add_argument("--sweep-max-act", type=int, default=1)
    parser.add_argument("--deep-max-act", type=int, default=3)
    parser.add_argument("--deep-seed", type=int, action="append", default=[])
    parser.add_argument("--player-class", type=str, default="IRONCLAD")
    parser.add_argument("--ascension", type=int, default=0)
    parser.add_argument("--max-failures", type=int, default=1)
    parser.add_argument("--max-steps-per-run", type=int, default=50000)
    parser.add_argument("--suicide-after-act", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument(
        "--out-root",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "logs" / "parity"),
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    out_root = Path(args.out_root)
    python_exe = Path(sys.executable).resolve()
    entrypoint = repo_root / "commmod_parity_entrypoint.py"
    if not entrypoint.exists():
        sys.stderr.write(f"missing entrypoint: {entrypoint}\n")
        return 2

    launch_path = Path(args.launch)
    if not launch_path.exists():
        sys.stderr.write(f"launch target not found: {launch_path}\n")
        return 2

    restarts = 0
    while restarts <= int(args.max_restarts):
        cmd = [
            str(python_exe),
            "-u",
            str(repo_root / "scripts" / "run_parity.py"),
            "--sweep-count",
            str(int(args.sweep_count)),
            "--sweep-max-act",
            str(int(args.sweep_max_act)),
            "--deep-max-act",
            str(int(args.deep_max_act)),
            "--player-class",
            str(args.player_class),
            "--ascension",
            str(int(args.ascension)),
            "--max-failures",
            str(int(args.max_failures)),
            "--max-steps-per-run",
            str(int(args.max_steps_per_run)),
            "--suicide-after-act",
            str(int(args.suicide_after_act)),
            "--seed",
            str(int(args.seed)),
            "--timeout",
            str(int(args.timeout)),
            "--out-root",
            str(out_root),
        ]
        resume_from = str(args.resume_from).strip()
        if resume_from:
            cmd.extend(["--resume-from", resume_from])
        for s in args.deep_seed:
            cmd.extend(["--deep-seed", str(int(s))])

        subprocess.run(cmd, check=True)
        out_dir = _latest_parity_dir(out_root)
        if out_dir is None:
            sys.stderr.write("no parity output dir created\n")
            return 2

        plan_path = out_dir / "plan.json"
        if not plan_path.exists():
            sys.stderr.write(f"missing plan.json: {plan_path}\n")
            return 2

        command_parts = [
            str(python_exe),
            "-u",
            str(entrypoint),
            "--plan",
            str(plan_path),
        ]
        if resume_from:
            command_parts.extend(["--resume-from", resume_from])
        command = " ".join(command_parts)
        _write_commmod_config(command=command, timeout_s=int(args.timeout))

        with WindowsJob() as job:
            proc = subprocess.Popen(
                ["cmd", "/c", str(launch_path)],
                cwd=str(launch_path.parent),
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
            )
            job.assign_pid(proc.pid)

            if args.auto_play:
                delay_s = float(args.auto_play_delay)
                if delay_s > 0:
                    time.sleep(delay_s)
                _auto_play(
                    window_title_contains=str(args.launcher_window_title),
                    play_button_text=str(args.launcher_play_button),
                    timeout_s=float(args.auto_play_timeout),
                )

            last_activity = time.monotonic()
            last_size: int | None = None
            parity_path = out_dir / "parity.jsonl"
            while True:
                fails = sorted(out_dir.glob("fail_*.json"), key=lambda p: p.stat().st_mtime)
                if fails:
                    sys.stdout.write(f"fail={fails[-1]}\n")
                    return 1

                if parity_path.exists():
                    size = parity_path.stat().st_size
                    if last_size is None or size != last_size:
                        last_size = size
                        last_activity = time.monotonic()

                if proc.poll() is not None:
                    break

                if time.monotonic() - last_activity > float(args.stall_timeout):
                    break

                time.sleep(0.25)

        restarts += 1
        sys.stdout.write(f"restart={restarts}\n")
        delay_s = float(args.restart_delay)
        if delay_s > 0:
            time.sleep(delay_s)

    sys.stderr.write("max restarts exceeded\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
