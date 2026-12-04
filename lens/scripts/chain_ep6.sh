#!/bin/bash
# Wait for the gates arm, then run the six-epoch scaling arm. Bounded to 200 minutes so it can never hang the machine.
set -uo pipefail
for i in $(seq 1 600); do
  systemctl --user is-active --quiet gn-gates04 || break
  sleep 20
done
exec /bin/bash /home/yahya/glassnet-public-prep/tools/run_ep6_scaling.sh
