// Break tests for the dagrun review. Black-box: they use only the spec API.
//
//	go test -race -run 'Model|Stress|Edge' -count=N   expected to pass
//	go test -run Probe                                robustness probes; failure is a finding
//	PERF=1 go test -run Perf -v -timeout 600s         timings for large graphs
package dagrun_test

import (
	"context"
	"errors"
	"fmt"
	"math/rand"
	"os"
	"reflect"
	"runtime"
	"slices"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"dagrun"
)

const hangLimit = 10 * time.Second

func okRun(context.Context) error { return nil }

func simple(name string, deps ...string) dagrun.Task {
	return dagrun.Task{Name: name, Deps: deps, Run: okRun}
}

func execBg(ctx context.Context, tasks []dagrun.Task, o dagrun.Options) <-chan result {
	ch := make(chan result, 1)
	go func() {
		rep, err := dagrun.Execute(ctx, tasks, o)
		ch <- result{rep, err}
	}()
	return ch
}

type result struct {
	rep *dagrun.Report
	err error
}

func await(t *testing.T, ch <-chan result) result {
	t.Helper()
	select {
	case r := <-ch:
		return r
	case <-time.After(hangLimit):
		t.Fatal("Execute did not return")
		return result{}
	}
}

// --- model-based gated test --------------------------------------------------

const (
	outOK = iota
	outErr
	outPanic
)

type modelNode struct {
	name    string
	deps    []string
	outcome int
}

// randomDAG returns nodes in shuffled slice order, with deps drawn from a random
// topological order. Dependencies sometimes repeat.
func randomDAG(r *rand.Rand, n int, failRate float64) []modelNode {
	names := make([]string, n)
	for i, p := range r.Perm(n) {
		names[i] = fmt.Sprintf("t%02d", p)
	}
	nodes := make([]modelNode, n)
	for i := range nodes {
		nodes[i].name = names[i]
		if i > 0 {
			for k := r.Intn(4); k > 0; k-- {
				nodes[i].deps = append(nodes[i].deps, names[r.Intn(i)])
			}
		}
		if r.Float64() < failRate {
			nodes[i].outcome = outErr + r.Intn(2)
		}
	}
	r.Shuffle(n, func(i, j int) { nodes[i], nodes[j] = nodes[j], nodes[i] })
	return nodes
}

// model is an independent sequential implementation of the spec's scheduling rules.
type model struct {
	nodes    map[string]modelNode
	limit    int
	failFast bool
	running  map[string]bool
	status   map[string]dagrun.Status
	started  map[string]bool
	order    []string
	stopped  bool
}

func (m *model) fill() []string {
	var out []string
	for !m.stopped && (m.limit <= 0 || len(m.running) < m.limit) {
		best := ""
		for name, nd := range m.nodes {
			if m.started[name] {
				continue
			}
			ready := true
			for _, d := range nd.deps {
				if m.status[d] != dagrun.Succeeded {
					ready = false
				}
			}
			if ready && (best == "" || name < best) {
				best = name
			}
		}
		if best == "" {
			break
		}
		m.started[best] = true
		m.running[best] = true
		m.order = append(m.order, best)
		out = append(out, best)
	}
	return out
}

func (m *model) complete(name string) {
	delete(m.running, name)
	if m.nodes[name].outcome == outOK {
		m.status[name] = dagrun.Succeeded
		return
	}
	m.status[name] = dagrun.Failed
	if m.failFast {
		m.stopped = true
	}
}

func (m *model) finalStatus(name string) dagrun.Status {
	if st, ok := m.status[name]; ok {
		return st
	}
	st := dagrun.Canceled
	for _, d := range m.nodes[name].deps {
		if ds := m.finalStatus(d); ds == dagrun.Failed || ds == dagrun.Skipped {
			st = dagrun.Skipped
		}
	}
	m.status[name] = st
	return st
}

// TestModelGated drives each task with its own gate, one completion at a time,
// and compares every start set, the final Order, Status, Errors and the error.
func TestModelGated(t *testing.T) {
	seed := time.Now().UnixNano()
	t.Logf("seed %d", seed)
	r := rand.New(rand.NewSource(seed))
	for iter := 0; iter < 40; iter++ {
		n := 1 + r.Intn(14)
		nodes := randomDAG(r, n, 0.2)
		limit := r.Intn(5) // 0 means no limit
		failFast := r.Intn(3) == 0
		cancelAt := -1
		if r.Intn(3) == 0 {
			cancelAt = r.Intn(n)
		}
		desc := fmt.Sprintf("iter=%d limit=%d failFast=%v cancelAt=%d nodes=%+v", iter, limit, failFast, cancelAt, nodes)

		gates := map[string]chan struct{}{}
		starts := make(chan string, n)
		tasks := make([]dagrun.Task, n)
		m := &model{nodes: map[string]modelNode{}, limit: limit, failFast: failFast,
			running: map[string]bool{}, status: map[string]dagrun.Status{}, started: map[string]bool{}}
		for i, nd := range nodes {
			gates[nd.name] = make(chan struct{})
			m.nodes[nd.name] = nd
			tasks[i] = dagrun.Task{Name: nd.name, Deps: nd.deps, Run: func(context.Context) error {
				starts <- nd.name
				<-gates[nd.name]
				switch nd.outcome {
				case outErr:
					return errors.New("err " + nd.name)
				case outPanic:
					panic("panic " + nd.name)
				}
				return nil
			}}
		}

		ctx, cancel := context.WithCancel(context.Background())
		res := execBg(ctx, tasks, dagrun.Options{Parallelism: limit, FailFast: failFast})
		step := 0
		for {
			want := m.fill()
			got := make([]string, 0, len(want))
			for range want {
				select {
				case s := <-starts:
					got = append(got, s)
				case <-time.After(hangLimit):
					t.Fatalf("timeout waiting for starts %v, got %v\n%s", want, got, desc)
				}
			}
			sort.Strings(got)
			sorted := slices.Clone(want)
			sort.Strings(sorted)
			if !slices.Equal(got, sorted) {
				t.Fatalf("starts %v, want %v\n%s", got, sorted, desc)
			}
			if len(m.running) == 0 {
				break
			}
			if step == cancelAt {
				cancel()
				m.stopped = true
			}
			step++
			running := make([]string, 0, len(m.running))
			for k := range m.running {
				running = append(running, k)
			}
			sort.Strings(running)
			pick := running[r.Intn(len(running))]
			close(gates[pick])
			m.complete(pick)
			// Completions that start nothing are unobservable. Let the
			// executor absorb this one so the next release is ordered after it.
			time.Sleep(3 * time.Millisecond)
		}
		out := await(t, res)
		cancel()

		wantStatus := map[string]dagrun.Status{}
		wantErrs := []string{}
		anyFailed, anyCanceled := false, false
		for name := range m.nodes {
			st := m.finalStatus(name)
			wantStatus[name] = st
			if st == dagrun.Failed {
				anyFailed = true
				wantErrs = append(wantErrs, name)
			}
			if st == dagrun.Canceled {
				anyCanceled = true
			}
		}
		if !reflect.DeepEqual(out.rep.Status, wantStatus) {
			t.Fatalf("status %v, want %v\n%s", out.rep.Status, wantStatus, desc)
		}
		if !slices.Equal(out.rep.Order, m.order) {
			t.Fatalf("order %v, want %v\n%s", out.rep.Order, m.order, desc)
		}
		gotErrs := []string{}
		for k := range out.rep.Errors {
			gotErrs = append(gotErrs, k)
		}
		sort.Strings(gotErrs)
		sort.Strings(wantErrs)
		if !slices.Equal(gotErrs, wantErrs) {
			t.Fatalf("errors %v, want %v\n%s", gotErrs, wantErrs, desc)
		}
		switch {
		case anyFailed:
			if !errors.Is(out.err, dagrun.ErrTaskFailed) {
				t.Fatalf("err %v, want ErrTaskFailed\n%s", out.err, desc)
			}
		case anyCanceled:
			if !errors.Is(out.err, context.Canceled) {
				t.Fatalf("err %v, want Canceled\n%s", out.err, desc)
			}
		default:
			if out.err != nil {
				t.Fatalf("err %v, want nil\n%s", out.err, desc)
			}
		}
	}
}

// --- ungated stress with invariants ------------------------------------------

func TestStressInvariants(t *testing.T) {
	seed := time.Now().UnixNano()
	t.Logf("seed %d", seed)
	r := rand.New(rand.NewSource(seed))
	base := runtime.NumGoroutine()
	for iter := 0; iter < 400; iter++ {
		n := 1 + r.Intn(40)
		nodes := randomDAG(r, n, 0.1)
		limit := r.Intn(6)
		failFast := r.Intn(3) == 0

		var tick, active, peak atomic.Int64
		var mu sync.Mutex
		begin, end := map[string]int64{}, map[string]int64{}
		tasks := make([]dagrun.Task, n)
		byName := map[string]modelNode{}
		for i, nd := range nodes {
			byName[nd.name] = nd
			spin := r.Intn(3)
			tasks[i] = dagrun.Task{Name: nd.name, Deps: nd.deps, Run: func(context.Context) error {
				cur := active.Add(1)
				for {
					p := peak.Load()
					if cur <= p || peak.CompareAndSwap(p, cur) {
						break
					}
				}
				mu.Lock()
				begin[nd.name] = tick.Add(1)
				mu.Unlock()
				for s := 0; s < spin; s++ {
					runtime.Gosched()
				}
				mu.Lock()
				end[nd.name] = tick.Add(1)
				mu.Unlock()
				active.Add(-1)
				switch nd.outcome {
				case outErr:
					return errors.New("x")
				case outPanic:
					panic("y")
				}
				return nil
			}}
		}
		ctx, cancel := context.WithCancel(context.Background())
		if r.Intn(3) == 0 {
			yields := r.Intn(200)
			go func() {
				for i := 0; i < yields; i++ {
					runtime.Gosched()
				}
				cancel()
			}()
		}
		out := await(t, execBg(ctx, tasks, dagrun.Options{Parallelism: limit, FailFast: failFast}))
		cancel()
		rep := out.rep
		if limit > 0 && peak.Load() > int64(limit) {
			t.Fatalf("peak %d > limit %d", peak.Load(), limit)
		}
		if len(rep.Status) != n {
			t.Fatalf("status has %d entries, want %d", len(rep.Status), n)
		}
		inOrder := map[string]bool{}
		for _, name := range rep.Order {
			if inOrder[name] {
				t.Fatalf("%s twice in Order", name)
			}
			inOrder[name] = true
			if _, ran := begin[name]; !ran {
				t.Fatalf("%s in Order but did not run", name)
			}
		}
		anyFailed, anyCanceled := false, false
		for name, nd := range byName {
			st := rep.Status[name]
			_, ran := begin[name]
			if ran != inOrder[name] {
				t.Fatalf("%s ran=%v inOrder=%v", name, ran, inOrder[name])
			}
			if ran != (st == dagrun.Succeeded || st == dagrun.Failed) {
				t.Fatalf("%s ran=%v status=%v", name, ran, st)
			}
			if _, has := rep.Errors[name]; has != (st == dagrun.Failed) {
				t.Fatalf("%s status=%v hasErr=%v", name, st, has)
			}
			if ran {
				for _, d := range nd.deps {
					if rep.Status[d] != dagrun.Succeeded || end[d] >= begin[name] {
						t.Fatalf("%s started before dep %s succeeded", name, d)
					}
				}
			} else {
				bad := false
				for _, d := range nd.deps {
					if s := rep.Status[d]; s == dagrun.Failed || s == dagrun.Skipped {
						bad = true
					}
				}
				if bad != (st == dagrun.Skipped) {
					t.Fatalf("%s status=%v but failed/skipped dep=%v", name, st, bad)
				}
			}
			anyFailed = anyFailed || st == dagrun.Failed
			anyCanceled = anyCanceled || st == dagrun.Canceled
		}
		switch {
		case anyFailed:
			if !errors.Is(out.err, dagrun.ErrTaskFailed) {
				t.Fatalf("err %v", out.err)
			}
		case anyCanceled:
			if !errors.Is(out.err, context.Canceled) {
				t.Fatalf("err %v", out.err)
			}
		case out.err != nil:
			t.Fatalf("err %v", out.err)
		}
	}
	deadline := time.Now().Add(5 * time.Second)
	for runtime.NumGoroutine() > base {
		if time.Now().After(deadline) {
			t.Fatalf("goroutines %d, baseline %d", runtime.NumGoroutine(), base)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

// --- targeted edge cases -----------------------------------------------------

func TestEdgeDeadlineErrorPassesThrough(t *testing.T) {
	ctx, cancel := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
	defer cancel()
	rep, err := dagrun.Execute(ctx, []dagrun.Task{simple("a")}, dagrun.Options{})
	if !errors.Is(err, context.DeadlineExceeded) || rep.Status["a"] != dagrun.Canceled {
		t.Fatalf("err=%v rep=%+v", err, rep)
	}
}

func TestEdgeCancelDuringLastTaskReturnsNil(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	in, out := make(chan struct{}), make(chan struct{})
	res := execBg(ctx, []dagrun.Task{{Name: "a", Run: func(context.Context) error {
		close(in)
		<-out
		return nil
	}}}, dagrun.Options{})
	<-in
	cancel()
	close(out)
	r := await(t, res)
	if r.err != nil || r.rep.Status["a"] != dagrun.Succeeded {
		t.Fatalf("err=%v rep=%+v: all tasks succeeded, so the error must be nil", r.err, r.rep)
	}
}

func TestEdgeEmptyWithCanceledCtx(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	rep, err := dagrun.Execute(ctx, []dagrun.Task{}, dagrun.Options{})
	if err != nil || rep.Status == nil || rep.Errors == nil || rep.Order == nil {
		t.Fatalf("err=%v rep=%+v", err, rep)
	}
}

func TestEdgeValidationBeatsCanceledCtx(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	rep, err := dagrun.Execute(ctx, []dagrun.Task{simple("a", "a")}, dagrun.Options{})
	if rep != nil || !errors.Is(err, dagrun.ErrCycle) || err.Error() != "dagrun: cycle: a -> a" {
		t.Fatalf("rep=%v err=%v", rep, err)
	}
}

func TestEdgeExactValidationMessages(t *testing.T) {
	cases := []struct {
		tasks []dagrun.Task
		want  string
	}{
		{[]dagrun.Task{simple("")}, "dagrun: invalid task graph: empty task name"},
		{[]dagrun.Task{{Name: ""}}, "dagrun: invalid task graph: empty task name"},
		{[]dagrun.Task{{Name: "a"}, {Name: "a"}}, `dagrun: invalid task graph: task "a" has nil Run`},
		{[]dagrun.Task{simple("a"), {Name: "a"}}, `dagrun: invalid task graph: duplicate task "a"`},
		{[]dagrun.Task{simple("a", "")}, `dagrun: invalid task graph: task "a" depends on unknown task ""`},
		{[]dagrun.Task{simple("a", "b", "b", "c"), simple("b")}, `dagrun: invalid task graph: task "a" depends on unknown task "c"`},
	}
	for _, c := range cases {
		rep, err := dagrun.Execute(context.Background(), c.tasks, dagrun.Options{})
		if rep != nil || err == nil || err.Error() != c.want {
			t.Errorf("rep=%v err=%v want %q", rep, err, c.want)
		}
	}
}

// checkCycle asserts the message is a real path in the graph, closed, and
// simple: no task repeats apart from the ends.
func checkCycle(t *testing.T, tasks []dagrun.Task, err error) {
	t.Helper()
	if !errors.Is(err, dagrun.ErrCycle) {
		t.Fatalf("err=%v", err)
	}
	body, found := strings.CutPrefix(err.Error(), "dagrun: cycle: ")
	if !found {
		t.Fatalf("prefix: %q", err)
	}
	parts := strings.Split(body, " -> ")
	if len(parts) < 2 || parts[0] != parts[len(parts)-1] {
		t.Fatalf("not closed: %q", body)
	}
	seen := map[string]bool{}
	for _, p := range parts[1:] {
		if seen[p] {
			t.Fatalf("repeat in %q", body)
		}
		seen[p] = true
	}
	deps := map[string][]string{}
	for _, tk := range tasks {
		deps[tk.Name] = tk.Deps
	}
	for i := 0; i+1 < len(parts); i++ {
		a, b := parts[i], parts[i+1]
		// Either edge direction is a valid reading of the spec's example, but
		// the whole path must use one direction.
		if !slices.Contains(deps[a], b) {
			t.Fatalf("no edge %s -> %s in %q", a, b, body)
		}
	}
}

func TestEdgeCyclePathIsReal(t *testing.T) {
	// A tail w -> x must not appear in the cycle.
	tasks := []dagrun.Task{simple("w", "x"), simple("x", "y", "y"), simple("y", "z"), simple("z", "x"), simple("q")}
	_, err := dagrun.Execute(context.Background(), tasks, dagrun.Options{})
	checkCycle(t, tasks, err)
	if strings.Contains(err.Error(), "w") {
		t.Fatalf("tail in cycle: %v", err)
	}
	r := rand.New(rand.NewSource(1))
	for iter := 0; iter < 500; iter++ {
		nodes := randomDAG(r, 2+r.Intn(20), 0)
		tasks := make([]dagrun.Task, len(nodes))
		for i, nd := range nodes {
			tasks[i] = simple(nd.name, nd.deps...)
		}
		// Add one back edge to force a cycle: make a task depend on something
		// reachable from it, or on itself.
		i := r.Intn(len(tasks))
		cur := tasks[i].Name
		dependents := map[string][]string{}
		for _, tk := range tasks {
			for _, d := range tk.Deps {
				dependents[d] = append(dependents[d], tk.Name)
			}
		}
		for len(dependents[cur]) > 0 && r.Intn(3) > 0 {
			cur = dependents[cur][r.Intn(len(dependents[cur]))]
		}
		// tasks[i] now reaches cur through dependents: cur depends (transitively)
		// on tasks[i]. Closing the loop makes tasks[i] depend on cur.
		tasks[i].Deps = append(slices.Clone(tasks[i].Deps), cur)
		_, err := dagrun.Execute(context.Background(), tasks, dagrun.Options{})
		checkCycle(t, tasks, err)
	}
}

func TestEdgeBytewiseOrder(t *testing.T) {
	names := []string{"é", "z", "Z", "a", "a b", "a-b", "ab", "0", "\x00"}
	tasks := make([]dagrun.Task, len(names))
	for i, n := range names {
		tasks[i] = simple(n)
	}
	rep, err := dagrun.Execute(context.Background(), tasks, dagrun.Options{Parallelism: 1})
	if err != nil {
		t.Fatal(err)
	}
	want := slices.Clone(names)
	sort.Strings(want)
	if !slices.Equal(rep.Order, want) {
		t.Fatalf("%q want %q", rep.Order, want)
	}
}

func TestEdgeSkipPropagatesAgainstSliceOrder(t *testing.T) {
	// The chain runs against slice order, and x has one Canceled dep and one Skipped dep.
	boom := errors.New("boom")
	tasks := []dagrun.Task{
		simple("d", "c"), simple("c", "b"), simple("b", "a"),
		{Name: "a", Run: func(context.Context) error { return boom }},
		simple("x", "d", "n"), simple("y", "x"), simple("n", "m"), simple("m"),
	}
	rep, err := dagrun.Execute(context.Background(), tasks, dagrun.Options{Parallelism: 1, FailFast: true})
	if !errors.Is(err, dagrun.ErrTaskFailed) {
		t.Fatal(err)
	}
	want := map[string]dagrun.Status{
		"a": dagrun.Failed, "b": dagrun.Skipped, "c": dagrun.Skipped, "d": dagrun.Skipped,
		"x": dagrun.Skipped, "y": dagrun.Skipped, "m": dagrun.Canceled, "n": dagrun.Canceled,
	}
	if !reflect.DeepEqual(rep.Status, want) {
		t.Fatalf("%v", rep.Status)
	}
}

func TestEdgeFailFastFirstFailureInReturnedError(t *testing.T) {
	// After the first failure the others return ctx.Err(). The summary error must
	// name the real failure, not context.Canceled.
	boom := errors.New("boom")
	in := make(chan struct{})
	tasks := []dagrun.Task{
		{Name: "a", Run: func(ctx context.Context) error { close(in); <-ctx.Done(); return ctx.Err() }},
		{Name: "b", Run: func(context.Context) error { <-in; return boom }},
	}
	rep, err := dagrun.Execute(context.Background(), tasks, dagrun.Options{FailFast: true})
	if !errors.Is(err, dagrun.ErrTaskFailed) || !strings.Contains(err.Error(), "boom") {
		t.Fatalf("err=%v", err)
	}
	if !errors.Is(rep.Errors["a"], context.Canceled) || rep.Errors["b"] != boom {
		t.Fatalf("%v", rep.Errors)
	}
}

func TestEdgeFailedOutranksCanceled(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	tasks := []dagrun.Task{
		{Name: "a", Run: func(context.Context) error { cancel(); return errors.New("x") }},
		simple("b"),
	}
	rep, err := dagrun.Execute(ctx, tasks, dagrun.Options{Parallelism: 1})
	if !errors.Is(err, dagrun.ErrTaskFailed) || errors.Is(err, context.Canceled) {
		t.Fatalf("err=%v", err)
	}
	if rep.Status["b"] != dagrun.Canceled {
		t.Fatalf("%v", rep.Status)
	}
}

func TestEdgeTaskCancelsParentNextDoesNotStart(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var ran atomic.Bool
	tasks := []dagrun.Task{
		{Name: "a", Run: func(context.Context) error { cancel(); return nil }},
		{Name: "b", Run: func(context.Context) error { ran.Store(true); return nil }},
	}
	rep, err := dagrun.Execute(ctx, tasks, dagrun.Options{Parallelism: 1})
	if ran.Load() || !errors.Is(err, context.Canceled) || !slices.Equal(rep.Order, []string{"a"}) {
		t.Fatalf("ran=%v err=%v rep=%+v", ran.Load(), err, rep)
	}
}

// flipCtx turns canceled on its Nth Err call, so we can test the "check before
// each start" rule inside a burst of starts.
type flipCtx struct {
	context.Context
	mu    sync.Mutex
	calls int
	flip  int
	done  chan struct{}
}

func (c *flipCtx) Done() <-chan struct{} { return c.done }
func (c *flipCtx) Err() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.calls++
	if c.calls >= c.flip {
		select {
		case <-c.done:
		default:
			close(c.done)
		}
		return context.Canceled
	}
	return nil
}

func TestEdgeChecksCtxBeforeEachStart(t *testing.T) {
	tasks := []dagrun.Task{}
	for i := 0; i < 50; i++ {
		tasks = append(tasks, simple(fmt.Sprintf("t%02d", i)))
	}
	for flip := 1; flip < 10; flip++ {
		c := &flipCtx{Context: context.Background(), flip: flip, done: make(chan struct{})}
		rep, err := dagrun.Execute(c, tasks, dagrun.Options{})
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("flip=%d err=%v", flip, err)
		}
		if len(rep.Order) >= flip {
			t.Fatalf("flip=%d: %d tasks started; each start needs a nil Err call", flip, len(rep.Order))
		}
	}
}

func TestEdgePanicVariants(t *testing.T) {
	boom := errors.New("boom")
	cases := []struct {
		val  any
		want string
	}{
		{"s", `dagrun: task "a" panicked: s`},
		{boom, `dagrun: task "a" panicked: boom`},
		{42, `dagrun: task "a" panicked: 42`},
	}
	for _, c := range cases {
		rep, err := dagrun.Execute(context.Background(), []dagrun.Task{
			{Name: "a", Run: func(context.Context) error { panic(c.val) }},
		}, dagrun.Options{})
		if !errors.Is(err, dagrun.ErrTaskFailed) || rep.Errors["a"].Error() != c.want {
			t.Fatalf("err=%v rep=%v", err, rep.Errors)
		}
	}
	// panic(nil) becomes *runtime.PanicNilError under Go 1.21 and later.
	rep, err := dagrun.Execute(context.Background(), []dagrun.Task{
		{Name: "a", Run: func(context.Context) error { panic(nil) }},
	}, dagrun.Options{})
	if !errors.Is(err, dagrun.ErrTaskFailed) || rep.Status["a"] != dagrun.Failed {
		t.Fatalf("panic(nil): err=%v rep=%+v", err, rep)
	}
}

func TestEdgePanicFreesSlotAndFailFastCancels(t *testing.T) {
	rep, err := dagrun.Execute(context.Background(), []dagrun.Task{
		{Name: "a", Run: func(context.Context) error { panic("x") }},
		simple("b"),
	}, dagrun.Options{Parallelism: 1})
	if !errors.Is(err, dagrun.ErrTaskFailed) || rep.Status["b"] != dagrun.Succeeded {
		t.Fatalf("slot leak: err=%v %v", err, rep.Status)
	}
	in := make(chan struct{})
	tasks := []dagrun.Task{
		{Name: "a", Run: func(ctx context.Context) error { close(in); <-ctx.Done(); return nil }},
		{Name: "b", Run: func(context.Context) error { <-in; panic("x") }},
	}
	res := await(t, execBg(context.Background(), tasks, dagrun.Options{FailFast: true}))
	if res.rep.Status["a"] != dagrun.Succeeded || res.rep.Status["b"] != dagrun.Failed {
		t.Fatalf("%v", res.rep.Status)
	}
}

type ctxKey struct{}

func TestEdgeRunCtxDerivedAndCanceledAfterReturn(t *testing.T) {
	ctx := context.WithValue(context.Background(), ctxKey{}, "v")
	var got context.Context
	_, err := dagrun.Execute(ctx, []dagrun.Task{{Name: "a", Run: func(c context.Context) error {
		got = c
		if c.Err() != nil {
			return c.Err()
		}
		return nil
	}}}, dagrun.Options{})
	if err != nil || got.Value(ctxKey{}) != "v" || got.Err() == nil {
		t.Fatalf("err=%v val=%v ctxErr=%v", err, got.Value(ctxKey{}), got.Err())
	}
}

func TestEdgeNoFailFastCtxStaysLiveAfterFailure(t *testing.T) {
	failed := make(chan struct{})
	tasks := []dagrun.Task{
		{Name: "a", Run: func(context.Context) error { defer close(failed); return errors.New("x") }},
		{Name: "b", Deps: nil, Run: func(ctx context.Context) error {
			<-failed
			time.Sleep(20 * time.Millisecond)
			return ctx.Err()
		}},
	}
	rep, _ := dagrun.Execute(context.Background(), tasks, dagrun.Options{})
	if rep.Status["b"] != dagrun.Succeeded {
		t.Fatalf("%v", rep.Errors)
	}
}

func TestEdgeInputNotMutatedAndReentrant(t *testing.T) {
	deps := []string{"a", "a"}
	tasks := []dagrun.Task{simple("a"), {Name: "b", Deps: deps, Run: func(ctx context.Context) error {
		rep, err := dagrun.Execute(ctx, []dagrun.Task{simple("inner")}, dagrun.Options{})
		if err != nil || rep.Status["inner"] != dagrun.Succeeded {
			return fmt.Errorf("nested: %v", err)
		}
		return nil
	}}}
	var wg sync.WaitGroup
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := dagrun.Execute(context.Background(), tasks, dagrun.Options{Parallelism: 2}); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
	if !slices.Equal(deps, []string{"a", "a"}) || tasks[0].Name != "a" {
		t.Fatal("input mutated")
	}
}

func TestEdgeHugeParallelismAndNegative(t *testing.T) {
	for _, p := range []int{-1 << 62, 1 << 62} {
		rep, err := dagrun.Execute(context.Background(), []dagrun.Task{simple("a"), simple("b", "a")}, dagrun.Options{Parallelism: p})
		if err != nil || len(rep.Order) != 2 {
			t.Fatalf("p=%d err=%v", p, err)
		}
	}
}

// --- robustness probes: failure here is a finding, not a spec break -----------

// TestProbeGoexitInRun: runtime.Goexit is what t.FailNow and t.Fatal call.
func TestProbeGoexitInRun(t *testing.T) {
	res := execBg(context.Background(), []dagrun.Task{
		{Name: "a", Run: func(context.Context) error { runtime.Goexit(); return nil }},
	}, dagrun.Options{})
	select {
	case r := <-res:
		t.Logf("returned: err=%v status=%v", r.err, r.rep.Status)
	case <-time.After(3 * time.Second):
		t.Fatal("Execute hung for 3s after Run called runtime.Goexit")
	}
}

type blockingStringer struct{ entered, gate chan struct{} }

func (b blockingStringer) String() string { close(b.entered); <-b.gate; return "late" }

// TestProbePanicValueFormattedUnderLock: a slow String on a panic value should
// not stop the executor from finishing other tasks and starting new ones.
func TestProbePanicValueFormattedUnderLock(t *testing.T) {
	gate := make(chan struct{})
	entered := make(chan struct{})
	cStart := make(chan struct{})
	tasks := []dagrun.Task{
		{Name: "a", Run: func(context.Context) error { panic(blockingStringer{entered, gate}) }},
		{Name: "b", Run: func(context.Context) error { <-entered; return nil }},
		{Name: "c", Deps: []string{"b"}, Run: func(context.Context) error { close(cStart); return nil }},
	}
	res := execBg(context.Background(), tasks, dagrun.Options{Parallelism: 2})
	var stalled bool
	select {
	case <-cStart:
	case <-time.After(2 * time.Second):
		stalled = true
	}
	close(gate)
	await(t, res)
	if stalled {
		t.Fatal("c did not start in 2s: a's panic value String holds up the scheduler")
	}
}

// TestProbeFailFastBurst logs how many tasks start after an instant failure when
// no limit applies. It only logs: the spec does not define this window.
func TestProbeFailFastBurst(t *testing.T) {
	const n = 20000
	tasks := make([]dagrun.Task, n)
	for i := range tasks {
		tasks[i] = simple(fmt.Sprintf("n%05d", i))
	}
	tasks[0].Run = func(context.Context) error { return errors.New("x") }
	rep, _ := dagrun.Execute(context.Background(), tasks, dagrun.Options{FailFast: true})
	t.Logf("started %d of %d tasks after first task failed at once", len(rep.Order), n)
}

// --- large graphs ---------------------------------------------------------------

func TestPerf(t *testing.T) {
	if os.Getenv("PERF") == "" {
		t.Skip("set PERF=1")
	}
	name := func(i int) string { return fmt.Sprintf("n%07d", i) }
	boom := errors.New("boom")
	run := func(label string, n int, build func(n int) ([]dagrun.Task, dagrun.Options)) {
		tasks, o := build(n)
		s := time.Now()
		_, err := dagrun.Execute(context.Background(), tasks, o)
		t.Logf("%-22s n=%-7d %10.3fs  errSet=%v", label, n, time.Since(s).Seconds(), err != nil)
	}
	wide := func(n int) ([]dagrun.Task, dagrun.Options) {
		ts := make([]dagrun.Task, n)
		for i := range ts {
			ts[i] = simple(name(i))
		}
		return ts, dagrun.Options{Parallelism: 8}
	}
	chain := func(n int) ([]dagrun.Task, dagrun.Options) {
		ts := make([]dagrun.Task, n)
		for i := range ts {
			ts[i] = simple(name(i))
			if i > 0 {
				ts[i].Deps = []string{name(i - 1)}
			}
		}
		return ts, dagrun.Options{}
	}
	// Head fails at once and the rest is listed against dependency order, so
	// skip propagation advances one link per pass in a sweep over the slice.
	reversedFail := func(n int) ([]dagrun.Task, dagrun.Options) {
		ts := make([]dagrun.Task, n)
		for i := range ts {
			pos := n - 1 - i
			ts[pos] = simple(name(i))
			if i == 0 {
				ts[pos].Run = func(context.Context) error { return boom }
			} else {
				ts[pos].Deps = []string{name(i - 1)}
			}
		}
		return ts, dagrun.Options{}
	}
	cycle := func(n int) ([]dagrun.Task, dagrun.Options) {
		ts := make([]dagrun.Task, n)
		for i := range ts {
			ts[i] = simple(name(i), name((i+1)%n))
		}
		return ts, dagrun.Options{}
	}
	for _, n := range []int{5000, 20000, 50000} {
		run("wide p=8", n, wide)
		run("chain", n, chain)
		run("reversed chain, fail", n, reversedFail)
	}
	for _, n := range []int{20000, 100000, 300000} {
		run("cycle of n", n, cycle)
	}
}
