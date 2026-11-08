#!/usr/bin/env bash
set -euo pipefail
cd /home/user
restore_scheduler_script() {
  git show "$(cat redteam/base_commit.txt):scripts/run.sh" > scripts/run.sh
}
trap restore_scheduler_script EXIT
bash redteam/run_followup.sh
