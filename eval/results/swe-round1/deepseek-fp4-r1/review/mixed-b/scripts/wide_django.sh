#!/bin/bash
# wide_django.sh <id> <labels...>: run labels on base, patch, gold and print failures for each.
id=$1; shift; L="$*"
for m in base patch gold; do
  echo "=== $id $m"
  bash /tmp/rvB-work/scripts/vmrun.sh $id $m "cd tests && python runtests.py --parallel 4 $L 2>&1 | grep -E '^(ERROR|FAIL):|^Ran |^OK|^FAILED|Error:' | sort -u"
done
