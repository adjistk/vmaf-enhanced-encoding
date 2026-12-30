"""Post-task power actions: shut down or sleep after a delay."""

import json
import logging
import os
import platform
import signal
import subprocess
import time
from pathlib import Path

log = logging.getLogger(__name__)

AFTER_COMPLETE_CHOICES = ("none", "shutdown", "sleep")
AFTER_COMPLETE_DELAY_SECONDS = 60
CANCEL_HINT = "python -m vmaf_enhanced cancel"


def _state_path() -> Path:
    return Path.home() / ".vmaf_enhanced" / "pending_power.json"


def _write_state(state: dict) -> None:
    path = _state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state), encoding="utf-8")


def _clear_state() -> None:
    try:
        _state_path().unlink()
    except OSError:
        pass


def build_power_command(action: str, delay_seconds: int = AFTER_COMPLETE_DELAY_SECONDS,
                        system: str = None):
    """Return the argv that performs ``action`` after ``delay_seconds``."""
    if action not in ("shutdown", "sleep"):
        raise ValueError(f"Unsupported after-complete action: {action}")
    system = system or platform.system()
    delay = max(0, int(delay_seconds))

    if action == "shutdown":
        if system == "Windows":
            return ["shutdown", "/s", "/t", str(delay)]
        if system == "Darwin":
            return ["sh", "-c", f"sleep {delay} && sudo shutdown -h now"]
        return ["sh", "-c", f"sleep {delay} && shutdown -h now"]

    # action == "sleep"
    if system == "Windows":
        script = (
            f"Start-Sleep -Seconds {delay}; "
            "Add-Type -AssemblyName System.Windows.Forms; "
            "[System.Windows.Forms.Application]::SetSuspendState('Suspend', $false, $false)"
        )
        return [
            "powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", script,
        ]
    if system == "Darwin":
        return ["sh", "-c", f"sleep {delay} && pmset sleepnow"]
    return ["sh", "-c", f"sleep {delay} && systemctl suspend"]


def schedule_after_complete(action: str,
                            delay_seconds: int = AFTER_COMPLETE_DELAY_SECONDS):
    """Schedule shutdown/sleep once the task has finished; no-op for ``none``."""
    if action == "none":
        return None
    system = platform.system()
    cmd = build_power_command(action, delay_seconds, system=system)
    verb = "shut down" if action == "shutdown" else "sleep"

    if action == "shutdown" and system == "Windows":
        # shutdown.exe registers the delayed shutdown and returns immediately,
        # so `shutdown /a` cancels it.
        try:
            subprocess.run(cmd, check=True, capture_output=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            log.error("Failed to schedule shutdown after completion: %s", exc)
            return None
        _write_state({
            "action": action,
            "method": "shutdown",
            "scheduled_at": time.time(),
            "delay_seconds": delay_seconds,
        })
        log.info("System will %s in %d seconds (--after-complete %s). "
                 "Run 'shutdown /a' or '%s' to cancel.",
                 verb, delay_seconds, action, CANCEL_HINT)
        return None

    kwargs = {}
    if system == "Windows":
        # DETACHED_PROCESS makes PowerShell exit immediately without running
        # -Command, so use CREATE_NO_WINDOW to keep it hidden but functional.
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    else:
        kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(cmd, **kwargs)
    except OSError as exc:
        log.error("Failed to schedule %s after completion: %s", action, exc)
        return None
    _write_state({
        "action": action,
        "method": "process",
        "pid": proc.pid,
        "scheduled_at": time.time(),
        "delay_seconds": delay_seconds,
    })
    log.info("System will %s in %d seconds (--after-complete %s). "
             "Run '%s' to cancel.", verb, delay_seconds, action, CANCEL_HINT)
    return proc


def _kill_scheduled_process(pid: int, action: str, system: str = None) -> bool:
    """Terminate a pending sleep/shutdown process if it is still the one we started."""
    system = system or platform.system()
    if pid <= 0:
        return False
    if system == "Windows":
        script = (
            f"$p = Get-CimInstance Win32_Process -Filter \"ProcessId={pid}\"; "
            "if ($p -and $p.CommandLine -like '*SetSuspendState*') { "
            f"Stop-Process -Id {pid} -Force; exit 0 }} else {{ exit 1 }}"
        )
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            capture_output=True, text=True,
        )
        return r.returncode == 0

    marker = "pmset sleepnow" if action == "sleep" else "shutdown -h now"
    try:
        ps = subprocess.run(
            ["ps", "-p", str(pid), "-o", "command="],
            capture_output=True, text=True,
        )
    except OSError:
        return False
    if ps.returncode != 0 or marker not in ps.stdout:
        return False
    try:
        os.killpg(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        try:
            os.kill(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            return False
    return True


def cancel_after_complete():
    """Cancel a pending --after-complete action.

    Returns ``(cancelled, message)``.
    """
    path = _state_path()
    if not path.exists():
        return False, "No pending after-complete action found."
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        _clear_state()
        return False, f"Could not read pending action state: {exc}"

    action = state.get("action", "")
    method = state.get("method", "")
    system = platform.system()
    if method == "shutdown" and system == "Windows":
        r = subprocess.run(["shutdown", "/a"], capture_output=True, text=True)
        cancelled = r.returncode == 0
        detail = (r.stderr or r.stdout).strip()
    elif method == "process":
        cancelled = _kill_scheduled_process(int(state.get("pid", 0)), action, system=system)
        detail = "" if cancelled else "scheduled process is no longer running"
    else:
        cancelled = False
        detail = "unsupported pending action state"

    _clear_state()
    if cancelled:
        verb = "shutdown" if action == "shutdown" else "sleep"
        return True, f"Cancelled pending {verb}."
    return False, f"Nothing to cancel ({detail or 'action already fired'})."
