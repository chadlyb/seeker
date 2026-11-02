#!/bin/bash
# Runs inside the offline container. Applies one source change at a time to a
# copy of the code, and runs the review suite. /tests holds the *_test.go files.
export PATH=$PATH:/usr/local/go/bin
export GOFLAGS=-mod=mod

run_mutant() {
	local id="$1" desc="$2" script="$3"
	rm -rf /m && mkdir /m && cp -r /src/. /m/ && cp /tests/model_test.go /tests/stress_test.go /m/
	cd /m || exit 1
	sed -i -E "$script" dagrun.go
	if cmp -s dagrun.go /src/dagrun.go; then
		echo "$id NOT-APPLIED  $desc"
		return
	fi
	if ! go vet . >/dev/null 2>vet.out && grep -qE 'declared and not used|imported and not used|undefined' vet.out; then
		echo "$id NO-COMPILE   $desc"; head -3 vet.out
		return
	fi
	out=$(timeout 180 go test -race -count=2 -cpu 2 -timeout 150s . 2>&1)
	rc=$?
	if [ $rc -eq 0 ]; then
		echo "$id SURVIVED     $desc"
	else
		first=$(echo "$out" | grep -E -- '--- FAIL|^panic:' | head -3 | tr '\n' ' ')
		echo "$id KILLED       $desc :: $first"
	fi
}

run_mutant M01 "limit off by one: running <= limit (L106)" '106s/running < limit/running <= limit/'
run_mutant M02 "pick largest ready name (L123)" '123s/st\.task\.Name < next\.task\.Name/st.task.Name > next.task.Name/'
run_mutant M03 "start with failed dep: status==0 means not ready (L118)" '118s/d\.status != Succeeded/d.status == 0/'
run_mutant M04 "fail-fast does not cancel running tasks (L159)" '159d'
run_mutant M05 "fail-fast does not stop starts (L158)" '158d'
run_mutant M06 "ctx check before start removed (L107-110)" '107,110d'
run_mutant M07 "ctx check before start and after result removed" '164,166d;107,110d'
run_mutant M08 "Skipped does not propagate past one pass (L179 loop)" '187s/changed = true/changed = false/'
run_mutant M09 "panic not recovered (L137)" '137s/rec := recover\(\); rec != nil/rec := any(nil); rec != nil/'
run_mutant M10 "tasks get parent ctx, not derived ctx (L141)" '141s/runCtx/ctx/;93s/runCtx, cancel :=/_, cancel :=/'
run_mutant M11 "Canceled return gives nil (L198)" '198s/ctx\.Err\(\)/nil/'
run_mutant M12 "failure return gives nil (L194)" '194s/fmt\.Errorf\("%w", ErrTaskFailed\)/nil/'
run_mutant M13 "Errors loses failed tasks (L172)" '172s/st\.err/nil/'
run_mutant M14 "cycle list loses closing name (L274)" '274d'
run_mutant M15 "cycle start wrong: whole stack instead of stack[idx:] (L273)" '273s/stack\[idx:\]/stack[idx*0:]/'
run_mutant M16 "unlimited becomes 1 (L104)" '104s/len\(tasks\)/1/'
run_mutant M17 "Execute returns after first failure without waiting (L149)" '149s/running == 0/running == 0 || len(r.Order) > 0 \&\& opts.FailFast \&\& stopped/'
run_mutant M18 "validation: cycle checked before unknown deps (swap to skip dep check L221)" '221s/!names\[dep\]/false/'
run_mutant M19 "dup deps kept (harmless, expected to survive) (L87)" '87s/!seen\[d\]/true/'
run_mutant M20 "post-result ctx check removed (expected equivalent) (L164-166)" '164,166d'
