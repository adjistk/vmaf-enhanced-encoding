"""Post-task power actions: shut down or sleep after a delay."""

import logging
import platform
import subprocess

log = logging.getLogger(__name__)

AFTER_COMPLETE_CHOICES = ("none", "shutdown", "sleep")
AFTER_COMPLETE_DELAY_SECONDS = 60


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
    cmd = build_power_command(action, delay_seconds)
    kwargs = {}
    if platform.system() == "Windows":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
    else:
        kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(cmd, **kwargs)
    except OSError as exc:
        log.error("Failed to schedule %s after completion: %s", action, exc)
        return None
    verb = "shut down" if action == "shutdown" else "sleep"
    log.info("System will %s in %d seconds (--after-complete %s).", verb,
             delay_seconds, action)
    if action == "shutdown" and platform.system() == "Windows":
        log.info("Run 'shutdown /a' to cancel.")
    return proc
