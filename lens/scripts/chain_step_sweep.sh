#!/bin/bash
# Wait for the isolation arm to finish, then run the step-size sweep. Bounded to 150 minutes so it can never hang the machine.
set -uo pipefail
for i in $(seq 1 450); do
  systemctl --user is-active --quiet gn-diag || break
  sleep 20
done
exec /bin/bash /home/yahya/glassnet-public-prep/tools/run_step_sweep.sh
