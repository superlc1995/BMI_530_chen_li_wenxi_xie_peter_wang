"""Application-specific directories and small configuration helpers."""
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from app_services import PROJECT_ROOT

# All UI-generated jobs and reports live under app_data/, not under the source dataset.
APP_DATA = PROJECT_ROOT / 'app_data'
JOBS = APP_DATA / 'jobs'
EVALS = APP_DATA / 'evaluations'
# Optional local BCSS demo data (uploaded ZIPs can be used instead).
DEMO_ROOT = PROJECT_ROOT / 'data' / 'bcss_demo'


# Create job/evaluation directories on first application launch.
def ensure_directories():
    """Create only application-managed output directories (never delete data)."""
    JOBS.mkdir(parents=True, exist_ok=True)
    EVALS.mkdir(parents=True, exist_ok=True)


# Use timestamp plus a random suffix to avoid collisions between runs.
def new_id(prefix):
    """Unique, readable experiment/job name."""
    return '{}_{}_{}'.format(prefix, datetime.utcnow().strftime('%Y%m%dT%H%M%SZ'),
                              uuid4().hex[:6])
