package dagrun_test

// Stress and edge tests. Tasks run freely here, so these check invariants
// rather than one exact schedule.

import (
	"context"
	"errors"
	"fmt"
	"math/rand"
	"reflect"
	"runtime"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"dagrun"
)

func TestStressInvariants(t *testing.T) {
	seed := time.Now().UnixNano()
	r := rand.New(rand.NewSource(seed))
	t.Logf("seed %d", seed)
	for iter := 0; iter < 60 && !t.Failed(); iter++ {
		stressOnce(t, r, iter)
	}
}

func stressOnce(t *testing.T, r *rand.Rand, iter int) {
	g := randGraph(r, 120)
	par := []int{0, 1, 2, 4, 16}[r.Intn(5)]
	failFast := r.Intn(3) == 0
	failP := []float64{0, 0.02, 0.1}[r.Intn(3)]
	useCancel := r.Intn(3) == 0
	desc := fmt.Sprintf("iter=%d par=%d ff=%v failP=%v cancel=%v n=%d", iter, par, failFast, failP, useCancel, len(g.names))

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	limit := int32(par)
	if par <= 0 {
		limit = int32(len(g.names))
	}
	var active atomic.Int32
	var runs sync.Map // name -> outcome
	var finished sync.Map
	plan := map[string]outcome{}
	sleep := map[string]int{}
	for _, n := range g.names {
		if r.Float64() < failP {
			plan[n] = outcome(1 + r.Intn(2))
		}
		sleep[n] = r.Intn(4)
	}
	var tasks []dagrun.Task
	for _, name := range g.tasks {
		name := name
		deps := g.deps[name]
		oc, slp := plan[name], sleep[name]
		tasks = append(tasks, dagrun.Task{Name: name, Deps: deps, Run: func(c context.Context) error {
			if _, dup := runs.LoadOrStore(name, oc); dup {
				t.Errorf("%s: %q ran twice", desc, name)
			}
			if a := active.Add(1); a > limit {
				t.Errorf("%s: active %d exceeds limit %d", desc, a, limit)
			}
			defer active.Add(-1)
			for _, d := range deps {
				if v, ok := finished.Load(d); !ok || v.(outcome) != outOK {
					t.Errorf("%s: %q started before dep %q succeeded", desc, name, d)
				}
			}
			switch slp {
			case 1:
				runtime.Gosched()
			case 2:
				time.Sleep(time.Duration(50) * time.Microsecond)
			}
			finished.Store(name, oc)
			switch oc {
			case outErr:
				return namedErr(name)
			case outPanic:
				panic(name)
			}
			return nil
		}})
	}
	if useCancel {
		d := time.Duration(r.Intn(1500)) * time.Microsecond
		go func() { time.Sleep(d); cancel() }()
	}
	rep, err := dagrun.Execute(ctx, tasks, dagrun.Options{Parallelism: par, FailFast: failFast})
	if rep == nil {
		t.Fatalf("%s: nil report", desc)
	}
	if active.Load() != 0 {
		t.Errorf("%s: Execute returned with %d tasks active", desc, active.Load())
	}
	// Order is exactly the set of tasks that ran, without repeats.
	pos := map[string]int{}
	for i, n := range rep.Order {
		if _, dup := pos[n]; dup {
			t.Errorf("%s: %q twice in Order", desc, n)
		}
		pos[n] = i
		if _, ok := runs.Load(n); !ok {
			t.Errorf("%s: %q in Order but never ran", desc, n)
		}
	}
	nruns := 0
	st := map[string]dagrun.Status{}
	wantErrs := 0
	runs.Range(func(k, v any) bool {
		nruns++
		n := k.(string)
		if _, ok := pos[n]; !ok {
			t.Errorf("%s: %q ran but is not in Order", desc, n)
		}
		if v.(outcome) == outOK {
			st[n] = dagrun.Succeeded
		} else {
			st[n] = dagrun.Failed
			wantErrs++
		}
		return true
	})
	if nruns != len(rep.Order) {
		t.Errorf("%s: %d runs, Order %d", desc, nruns, len(rep.Order))
	}
	want := finalStatuses(g, st)
	if !reflect.DeepEqual(want, rep.Status) {
		t.Errorf("%s: Status\n %v\nwant\n %v", desc, rep.Status, want)
	}
	if len(rep.Errors) != wantErrs {
		t.Errorf("%s: Errors %d, want %d", desc, len(rep.Errors), wantErrs)
	}
	anyC := false
	for n, s := range want {
		anyC = anyC || s == dagrun.Canceled
		if s == dagrun.Canceled && !useCancel && !failFast {
			t.Errorf("%s: %q canceled without any stop reason", desc, n)
		}
	}
	switch {
	case wantErrs > 0:
		if !errors.Is(err, dagrun.ErrTaskFailed) {
			t.Errorf("%s: err %v", desc, err)
		}
	case anyC:
		if !errors.Is(err, context.Canceled) {
			t.Errorf("%s: err %v", desc, err)
		}
	case err != nil:
		t.Errorf("%s: err %v", desc, err)
	}
	// Without a limit race, the serial, failure-free schedule is exactly known.
	if par == 1 && !useCancel && wantErrs == 0 {
		var wantOrder []string
		done := map[string]bool{}
		for len(wantOrder) < len(g.names) {
			var ready []string
			for _, n := range g.names {
				if done[n] {
					continue
				}
				ok := true
				for _, d := range g.deps[n] {
					ok = ok && done[d]
				}
				if ok {
					ready = append(ready, n)
				}
			}
			sort.Strings(ready)
			wantOrder = append(wantOrder, ready[0])
			done[ready[0]] = true
		}
		if !reflect.DeepEqual(rep.Order, wantOrder) {
			t.Errorf("%s: serial Order %v want %v", desc, rep.Order, wantOrder)
		}
	}
}

func okRun(context.Context) error { return nil }

func TestValidationExact(t *testing.T) {
	nilRun := func(n string, d ...string) dagrun.Task { return dagrun.Task{Name: n, Deps: d} }
	ok := func(n string, d ...string) dagrun.Task { return dagrun.Task{Name: n, Deps: d, Run: okRun} }
	cases := []struct {
		name  string
		tasks []dagrun.Task
		want  string
	}{
		{"empty", []dagrun.Task{ok("")}, "dagrun: invalid task graph: empty task name"},
		{"empty+nil: empty first", []dagrun.Task{nilRun("")}, "dagrun: invalid task graph: empty task name"},
		{"dup+nil: dup first", []dagrun.Task{ok("a"), nilRun("a")}, `dagrun: invalid task graph: duplicate task "a"`},
		{"slice order nil then empty", []dagrun.Task{nilRun("a"), ok("")}, `dagrun: invalid task graph: task "a" has nil Run`},
		{"slice order empty then nil", []dagrun.Task{ok(""), nilRun("a")}, "dagrun: invalid task graph: empty task name"},
		{"slice order dup then nil", []dagrun.Task{ok("a"), ok("a"), nilRun("b")}, `dagrun: invalid task graph: duplicate task "a"`},
		{"pass 1 before pass 2", []dagrun.Task{ok("a", "nope"), nilRun("b")}, `dagrun: invalid task graph: task "b" has nil Run`},
		{"first dep in order", []dagrun.Task{ok("a", "x1", "x2")}, `dagrun: invalid task graph: task "a" depends on unknown task "x1"`},
		{"empty dep name", []dagrun.Task{ok("a", "")}, `dagrun: invalid task graph: task "a" depends on unknown task ""`},
		{"quoting", []dagrun.Task{ok("a\"b"), ok("a\"b")}, `dagrun: invalid task graph: duplicate task "a\"b"`},
		{"unknown before cycle", []dagrun.Task{ok("a", "a"), ok("b", "zz")}, `dagrun: invalid task graph: task "b" depends on unknown task "zz"`},
		{"self", []dagrun.Task{ok("a", "a")}, "dagrun: cycle: a -> a"},
		{"self dup dep", []dagrun.Task{ok("a", "a", "a")}, "dagrun: cycle: a -> a"},
	}
	for _, c := range cases {
		ran := false
		for i := range c.tasks {
			if c.tasks[i].Run != nil {
				c.tasks[i].Run = func(context.Context) error { ran = true; return nil }
			}
		}
		rep, err := dagrun.Execute(context.Background(), c.tasks, dagrun.Options{})
		if rep != nil || err == nil || err.Error() != c.want {
			t.Errorf("%s: rep=%v err=%v want %q", c.name, rep, err, c.want)
		}
		if ran {
			t.Errorf("%s: a task ran", c.name)
		}
		if strings.HasPrefix(c.want, "dagrun: cycle") {
			if !errors.Is(err, dagrun.ErrCycle) || errors.Is(err, dagrun.ErrInvalid) {
				t.Errorf("%s: sentinel wrong: %v", c.name, err)
			}
		} else if !errors.Is(err, dagrun.ErrInvalid) {
			t.Errorf("%s: sentinel wrong: %v", c.name, err)
		}
	}
	// Validation comes first, even with a canceled context.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if rep, err := dagrun.Execute(ctx, []dagrun.Task{ok("")}, dagrun.Options{}); rep != nil || !errors.Is(err, dagrun.ErrInvalid) {
		t.Errorf("canceled ctx: rep=%v err=%v", rep, err)
	}
}

// Random graphs with a planted cycle: the message must name a real cycle.
func TestCycleMessage(t *testing.T) {
	r := rand.New(rand.NewSource(time.Now().UnixNano()))
	for iter := 0; iter < 2000; iter++ {
		g := randGraph(r, 25)
		deps := map[string][]string{}
		for k, v := range g.deps {
			deps[k] = append([]string{}, v...)
		}
		// Add a back edge: an earlier topological task depends on a later one.
		a, b := r.Intn(len(g.names)), r.Intn(len(g.names))
		if a > b {
			a, b = b, a
		}
		// Force a path b -> ... -> a so the edge a -> b closes a cycle.
		if a != b {
			deps[g.names[b]] = append(deps[g.names[b]], g.names[a])
		}
		deps[g.names[a]] = append(deps[g.names[a]], g.names[b])
		var tasks []dagrun.Task
		for _, n := range g.tasks {
			tasks = append(tasks, dagrun.Task{Name: n, Deps: deps[n], Run: okRun})
		}
		rep, err := dagrun.Execute(context.Background(), tasks, dagrun.Options{})
		if rep != nil || !errors.Is(err, dagrun.ErrCycle) {
			t.Fatalf("rep=%v err=%v deps=%v", rep, err, deps)
		}
		const prefix = "dagrun: cycle: "
		if !strings.HasPrefix(err.Error(), prefix) {
			t.Fatalf("message %q", err)
		}
		parts := strings.Split(strings.TrimPrefix(err.Error(), prefix), " -> ")
		if len(parts) < 2 || parts[0] != parts[len(parts)-1] {
			t.Fatalf("message %q not closed", err)
		}
		seen := map[string]bool{}
		for i := 0; i+1 < len(parts); i++ {
			if seen[parts[i]] {
				t.Fatalf("message %q repeats %q", err, parts[i])
			}
			seen[parts[i]] = true
			found := false
			for _, d := range deps[parts[i]] {
				found = found || d == parts[i+1]
			}
			if !found {
				t.Fatalf("message %q: %q has no dep on %q; deps=%v", err, parts[i], parts[i+1], deps)
			}
		}
	}
}

func TestDAGWithSharedNodesIsNotACycle(t *testing.T) {
	r := rand.New(rand.NewSource(time.Now().UnixNano()))
	for i := 0; i < 2000; i++ {
		g := randGraph(r, 30)
		var tasks []dagrun.Task
		for _, n := range g.tasks {
			tasks = append(tasks, dagrun.Task{Name: n, Deps: g.deps[n], Run: okRun})
		}
		if _, err := dagrun.Execute(context.Background(), tasks, dagrun.Options{}); err != nil {
			t.Fatalf("false error %v deps=%v", err, g.deps)
		}
	}
}

// flipCtx reports nil from Err for its first n calls, and Canceled afterward.
// It proves the executor consults ctx.Err before each start, because Done never
// closes.
type flipCtx struct {
	context.Context
	calls atomic.Int64
	n     int64
}

func (f *flipCtx) Err() error {
	if f.calls.Add(1) > f.n {
		return context.Canceled
	}
	return nil
}

func TestCtxErrCheckedBeforeEachStart(t *testing.T) {
	for k := int64(0); k < 6; k++ {
		var tasks []dagrun.Task
		for i := 0; i < 10; i++ {
			tasks = append(tasks, dagrun.Task{Name: fmt.Sprintf("t%d", i), Run: okRun})
		}
		for _, par := range []int{0, 1, 3} {
			f := &flipCtx{Context: context.Background(), n: k}
			rep, err := dagrun.Execute(f, tasks, dagrun.Options{Parallelism: par})
			if int64(len(rep.Order)) > k {
				t.Errorf("k=%d par=%d: %d tasks started with only %d nil Err results", k, par, len(rep.Order), k)
			}
			if !errors.Is(err, context.Canceled) {
				t.Errorf("k=%d par=%d: err %v", k, par, err)
			}
		}
	}
}

func TestDeadlineReturnedAsCtxErr(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), time.Millisecond)
	defer cancel()
	first := dagrun.Task{Name: "a", Run: func(context.Context) error {
		<-ctx.Done()
		return nil
	}}
	rep, err := dagrun.Execute(ctx, []dagrun.Task{first, {Name: "b", Run: okRun}}, dagrun.Options{Parallelism: 1})
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err %v", err)
	}
	if rep.Status["a"] != dagrun.Succeeded || rep.Status["b"] != dagrun.Canceled {
		t.Fatalf("status %v", rep.Status)
	}
}

// The last running task cancels and succeeds, and everything is finished: no
// task is Canceled, so the result must be nil even though ctx is done.
func TestCancelAfterAllStartedReturnsNil(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	rep, err := dagrun.Execute(ctx, []dagrun.Task{{Name: "a", Run: func(context.Context) error { cancel(); return nil }}}, dagrun.Options{})
	if err != nil || rep.Status["a"] != dagrun.Succeeded {
		t.Fatalf("rep=%v err=%v", rep, err)
	}
}

// Skipped wins over Canceled for a task with one failed and one unstarted dep,
// and it propagates through a chain listed against topological order.
func TestSkippedVersusCanceledMixedDeps(t *testing.T) {
	boom := errors.New("boom")
	tasks := []dagrun.Task{
		{Name: "z5", Deps: []string{"z4"}, Run: okRun},
		{Name: "z4", Deps: []string{"z3", "c"}, Run: okRun},
		{Name: "z3", Deps: []string{"z2"}, Run: okRun},
		{Name: "z2", Deps: []string{"a"}, Run: okRun},
		{Name: "c2", Deps: []string{"c"}, Run: okRun},
		{Name: "c", Run: okRun},
		{Name: "a", Run: func(context.Context) error { return boom }},
	}
	rep, err := dagrun.Execute(context.Background(), tasks, dagrun.Options{Parallelism: 1, FailFast: true})
	if !errors.Is(err, dagrun.ErrTaskFailed) {
		t.Fatal(err)
	}
	want := map[string]dagrun.Status{
		"a": dagrun.Failed, "c": dagrun.Canceled, "c2": dagrun.Canceled,
		"z2": dagrun.Skipped, "z3": dagrun.Skipped, "z4": dagrun.Skipped, "z5": dagrun.Skipped,
	}
	if !reflect.DeepEqual(rep.Status, want) {
		t.Fatalf("status %v want %v", rep.Status, want)
	}
	if rep.Errors["a"] != boom {
		t.Fatalf("error identity lost: %v", rep.Errors["a"])
	}
}

func TestPanicValues(t *testing.T) {
	custom := errors.New("custom")
	cases := []struct {
		name string
		f    func()
		want string
	}{
		{"string", func() { panic("s") }, `dagrun: task "p" panicked: s`},
		{"error", func() { panic(custom) }, `dagrun: task "p" panicked: custom`},
		{"int", func() { panic(7) }, `dagrun: task "p" panicked: 7`},
		{"runtime", func() { var m map[string]int; m["x"] = 1 }, `dagrun: task "p" panicked: assignment to entry in nil map`},
		{"nil", func() { panic(nil) }, `dagrun: task "p" panicked: panic called with nil argument (obsolete and disabled by GODEBUG)`},
	}
	for _, c := range cases {
		f := c.f
		rep, err := dagrun.Execute(context.Background(), []dagrun.Task{
			{Name: "p", Run: func(context.Context) error { f(); return nil }},
			{Name: "q", Deps: []string{"p"}, Run: okRun},
		}, dagrun.Options{})
		if !errors.Is(err, dagrun.ErrTaskFailed) {
			t.Errorf("%s: err %v", c.name, err)
			continue
		}
		if got := rep.Errors["p"]; got == nil || (c.name != "nil" && got.Error() != c.want) {
			t.Errorf("%s: %v want %q", c.name, got, c.want)
		}
		if rep.Status["p"] != dagrun.Failed || rep.Status["q"] != dagrun.Skipped {
			t.Errorf("%s: %v", c.name, rep.Status)
		}
	}
}

func TestNoGoroutineLeak(t *testing.T) {
	base := runtime.NumGoroutine()
	for i := 0; i < 300; i++ {
		var tasks []dagrun.Task
		for j := 0; j < 8; j++ {
			j := j
			tasks = append(tasks, dagrun.Task{Name: fmt.Sprint(j), Run: func(c context.Context) error {
				if j == 3 {
					return errors.New("x")
				}
				<-c.Done()
				return nil
			}})
		}
		_, _ = dagrun.Execute(context.Background(), tasks, dagrun.Options{FailFast: true})
	}
	deadline := time.Now().Add(5 * time.Second)
	for runtime.NumGoroutine() > base+2 && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	if n := runtime.NumGoroutine(); n > base+2 {
		t.Fatalf("goroutines %d, base %d", n, base)
	}
}

// Execute must not retain or alter the caller's slices.
func TestInputUnmodified(t *testing.T) {
	deps := []string{"b", "a", "b"}
	tasks := []dagrun.Task{{Name: "c", Deps: deps, Run: okRun}, {Name: "b", Run: okRun}, {Name: "a", Run: okRun}}
	if _, err := dagrun.Execute(context.Background(), tasks, dagrun.Options{}); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(deps, []string{"b", "a", "b"}) || tasks[0].Name != "c" {
		t.Fatalf("input changed: %v %v", deps, tasks[0].Name)
	}
}
