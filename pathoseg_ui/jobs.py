"""Start and observe a fine-tuning subprocess, independently of UI reruns.

The worker is the existing train_worker.py. Keeping it in a new process avoids
restarting training when a Streamlit widget causes a page rerender.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

from app_services import PROJECT_ROOT
from pathoseg_ui.config import JOBS


# Start a detached worker so Streamlit reruns do not restart an active GPU job.
def launch_training(job_dir, data_root, checkpoint, epochs, batch, lr, val_root=None):
    """Run trusted local train_worker.py with explicit arguments (no shell)."""
    job_dir = Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    # Record intent before spawning the process to avoid race conditions.
    status = {'state': 'queued', 'step': 0, 'total_steps': 0,
              'base_checkpoint': str(checkpoint), 'training_source': str(data_root)}
    # Write the queued record *before* starting the worker; avoids replacing a
    # completed status if the worker finishes unusually quickly.
    (job_dir / 'status.json').write_text(json.dumps(status, indent=2))
    # Call train_worker.py with the same Python interpreter and explicit arguments.
    command = [sys.executable, str(PROJECT_ROOT / 'train_worker.py'),
               '--job-dir', str(job_dir), '--data-root', str(data_root),
               '--checkpoint', str(checkpoint), '--train-split', 'train',
               '--epochs', str(epochs), '--batch-size', str(batch), '--lr', str(lr)]
    if val_root is not None:
        command.extend(['--val-root', str(val_root), '--val-split', 'val'])
    # Save stdout and errors to disk for progress reports and debugging.
    with open(str(job_dir / 'worker.log'), 'ab', buffering=0) as logfile:
        proc = subprocess.Popen(command, cwd=str(PROJECT_ROOT), stdout=logfile,
                                stderr=subprocess.STDOUT, start_new_session=True)
    (job_dir / 'worker.pid').write_text(str(proc.pid))
    return proc.pid


# Return progress written by the worker; missing/partial JSON is handled gracefully.
def read_status(job_dir):
    """Read status safely even if a worker is replacing the JSON file."""
    filename = Path(job_dir) / 'status.json'
    try:
        return json.loads(filename.read_text()) if filename.exists() else None
    except (ValueError, OSError):
        return None


# Track process ID separately from status so UI refreshes do not interfere.
def worker_pid(job_dir):
    """The pid is stored separately so the worker owns the status JSON."""
    filename = Path(job_dir) / 'worker.pid'
    if filename.exists():
        try:
            return int(filename.read_text().strip())
        except (OSError, ValueError):
            pass
    # Backward compatibility: the previous GUI stored PID in status.json.
    status = read_status(job_dir) or {}
    try:
        return int(status['pid']) if status.get('pid') else None
    except (TypeError, ValueError):
        return None


# Check whether a worker process still exists on this POSIX machine.
def is_process_running(pid):
    if not pid or os.name != 'posix':
        return False
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except ProcessLookupError:
        return False


# Allow at most one in-progress training job on the classroom GPU.
def active_training_job():
    """At most one fine-tuning job at a time on a teaching GPU."""
    for status_file in JOBS.glob('*/status.json'):
        status = read_status(status_file.parent)
        if status and status.get('state') in ('queued', 'running'):
            if is_process_running(worker_pid(status_file.parent)):
                return status_file.parent.name
    return None
