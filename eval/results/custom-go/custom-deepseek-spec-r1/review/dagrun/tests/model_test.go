package dagrun_test

// Model test: tasks are driven one completion at a time, and an independent
// model predicts every start, final status, error and return value.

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
	"testing"
	"time"

	"dagrun"
)

const waitLimit = 20 * time.Second

type outcome int

const (
	outOK outcome = iota
	outErr
	outPanic
)

type graph struct {
	names []string
	deps  map[string][]string // with duplicates
	tasks []string            // slice order
}

func randGraph(r *rand.Rand, maxN int) *graph {
	n := 1 + r.Intn(maxN)
	alphabet := "aAbBzZ_09"
	used := map[string]bool{}
	var topo []string
	for len(topo) < n {
		l := 1 + r.Intn(3)
		b := make([]byte, l)
		for i := range b {
			b[i] = alphabet[r.Intn(len(alphabet))]
		}
		if s := string(b); !used[s] {
			used[s] = true
			topo = append(topo, s)
		}
	}
	g := &graph{names: topo, deps: map[string][]string{}}
	density := r.Float64() * 0.5
	for i, name := range topo {
		for j := 0; j < i; j++ {
			if r.Float64() < density {
				g.deps[name] = append(g.deps[name], topo[j])
				if r.Intn(5) == 0 {
					g.deps[name] = append(g.deps[name], topo[j])
				}
			}
		}
		rd := g.deps[name]
		r.Shuffle(len(rd), func(a, b int) { rd[a], rd[b] = rd[b], rd[a] })
	}
	g.tasks = append([]string{}, topo...)
	r.Shuffle(len(g.tasks), func(a, b int) { g.tasks[a], g.tasks[b] = g.tasks[b], g.tasks[a] })
	return g
}

// finalStatuses applies the spec rule to tasks that never started.
func finalStatuses(g *graph, st map[string]dagrun.Status) map[string]dagrun.Status {
	out := map[string]dagrun.Status{}
	for k, v := range st {
		out[k] = v
	}
	for _, n := range g.names { // topological order
		if _, ok := out[n]; ok {
			continue
		}
		s := dagrun.Canceled
		for _, d := range g.deps[n] {
			if out[d] == dagrun.Failed || out[d] == dagrun.Skipped {
				s = dagrun.Skipped
			}
		}
		out[n] = s
	}
	return out
}

type liveTask struct {
	ctx     context.Context
	release chan outcome
}

func TestModel(t *testing.T) {
	seed := time.Now().UnixNano()
	r := rand.New(rand.NewSource(seed))
	t.Logf("seed %d", seed)
	for iter := 0; iter < 200; iter++ {
		runModelOnce(t, r, iter)
		if t.Failed() {
			return
		}
	}
}

func runModelOnce(t *testing.T, r *rand.Rand, iter int) {
	g := randGraph(r, 18)
	par := []int{-1, 0, 1, 1, 2, 3, 5, len(g.names) + 1}[r.Intn(8)]
	failFast := r.Intn(2) == 0
	cancelStep := -1
	if r.Intn(3) == 0 {
		cancelStep = r.Intn(len(g.names) + 1)
	}
	failP := []float64{0, 0.15, 0.4}[r.Intn(3)]
	desc := fmt.Sprintf("iter=%d par=%d ff=%v cancelStep=%d tasks=%v deps=%v", iter, par, failFast, cancelStep, g.tasks, g.deps)

	ctx, cancel := context.WithCancel(context.WithValue(context.Background(), ctxKey{}, "v"))
	defer cancel()

	var mu sync.Mutex
	live := map[string]*liveTask{}
	startedCh := make(chan string, len(g.names)+1)
	var tasks []dagrun.Task
	for _, name := range g.tasks {
		name := name
		tasks = append(tasks, dagrun.Task{Name: name, Deps: g.deps[name], Run: func(c context.Context) error {
			lt := &liveTask{ctx: c, release: make(chan outcome, 1)}
			mu.Lock()
			live[name] = lt
			mu.Unlock()
			startedCh <- name
			switch <-lt.release {
			case outErr:
				return namedErr(name)
			case outPanic:
				panic("boom-" + name)
			}
			return nil
		}})
	}

	type res struct {
		rep *dagrun.Report
		err error
	}
	done := make(chan res, 1)
	go func() {
		rep, err := dagrun.Execute(ctx, tasks, dagrun.Options{Parallelism: par, FailFast: failFast})
		done <- res{rep, err}
	}()

	limit := par
	if limit <= 0 {
		limit = len(g.names)
	}
	status := map[string]dagrun.Status{}
	running := map[string]bool{}
	startedSet := map[string]bool{}
	wantErrs := map[string]string{}
	var wantOrder []string
	stopped := false
	canceled := false

	step := func() []string {
		var batch []string
		for !stopped && len(running) < limit {
			next := ""
			found := false
			for _, n := range g.names {
				if startedSet[n] {
					continue
				}
				ready := true
				for _, d := range g.deps[n] {
					if status[d] != dagrun.Succeeded {
						ready = false
					}
				}
				if ready && (!found || n < next) {
					next, found = n, true
				}
			}
			if !found {
				break
			}
			startedSet[next] = true
			running[next] = true
			wantOrder = append(wantOrder, next)
			batch = append(batch, next)
		}
		return batch
	}

	for stepNo := 0; ; stepNo++ {
		batch := step()
		got := map[string]bool{}
		for range batch {
			select {
			case n := <-startedCh:
				got[n] = true
			case <-time.After(waitLimit):
				t.Fatalf("%s: timed out waiting for starts %v, got %v", desc, batch, got)
			}
		}
		for _, n := range batch {
			if !got[n] {
				t.Fatalf("%s: wanted starts %v, got %v", desc, batch, got)
			}
		}
		if !quiesce(len(running)) {
			t.Fatalf("%s: executor did not settle; want %d running", desc, len(running))
		}
		select {
		case n := <-startedCh:
			t.Fatalf("%s: unexpected start %q", desc, n)
		default:
		}
		if len(running) == 0 {
			break
		}

		// Task contexts must carry parent values, and must stay live unless a
		// stop reason exists.
		mu.Lock()
		for n := range running {
			c := live[n].ctx
			if c.Value(ctxKey{}) != "v" {
				t.Errorf("%s: ctx of %q is not derived from parent", desc, n)
			}
			if !canceled && !(failFast && len(wantErrs) > 0) && c.Err() != nil {
				t.Errorf("%s: ctx of running %q canceled early: %v", desc, n, c.Err())
			}
		}
		mu.Unlock()

		if stepNo == cancelStep {
			cancel()
			canceled = true
			stopped = true
			mu.Lock()
			for n := range running {
				if live[n].ctx.Err() == nil {
					t.Errorf("%s: parent cancel did not reach %q", desc, n)
				}
			}
			mu.Unlock()
		}

		var names []string
		for n := range running {
			names = append(names, n)
		}
		sort.Strings(names)
		victim := names[r.Intn(len(names))]
		oc := outOK
		if r.Float64() < failP {
			oc = outcome(1 + r.Intn(2))
		}
		delete(running, victim)
		mu.Lock()
		rel := live[victim].release
		mu.Unlock()
		rel <- oc
		switch oc {
		case outOK:
			status[victim] = dagrun.Succeeded
		case outErr:
			status[victim] = dagrun.Failed
			wantErrs[victim] = namedErr(victim).Error()
		case outPanic:
			status[victim] = dagrun.Failed
			wantErrs[victim] = fmt.Sprintf("dagrun: task %q panicked: %v", victim, "boom-"+victim)
		}
		if oc != outOK && failFast {
			stopped = true
			// Canceling is the only sync point; it also proves fail-fast
			// reaches tasks still running.
			mu.Lock()
			var others []*liveTask
			for n := range running {
				others = append(others, live[n])
			}
			mu.Unlock()
			for _, lt := range others {
				select {
				case <-lt.ctx.Done():
				case <-time.After(waitLimit):
					t.Fatalf("%s: fail-fast did not cancel running task", desc)
				}
			}
		}
	}

	var rs res
	select {
	case rs = <-done:
	case <-time.After(waitLimit):
		t.Fatalf("%s: Execute did not return", desc)
	}
	if rs.rep == nil {
		t.Fatalf("%s: nil report, err %v", desc, rs.err)
	}
	if len(rs.rep.Order)+len(wantOrder) > 0 && !reflect.DeepEqual(rs.rep.Order, wantOrder) {
		t.Errorf("%s:\nOrder %v\nwant  %v", desc, rs.rep.Order, wantOrder)
	}
	want := finalStatuses(g, status)
	if !reflect.DeepEqual(rs.rep.Status, want) {
		t.Errorf("%s:\nStatus %v\nwant   %v", desc, rs.rep.Status, want)
	}
	if rs.rep.Errors == nil || len(rs.rep.Errors) != len(wantErrs) {
		t.Errorf("%s: Errors %v want %v", desc, rs.rep.Errors, wantErrs)
	}
	for n, m := range wantErrs {
		if e := rs.rep.Errors[n]; e == nil || e.Error() != m {
			t.Errorf("%s: Errors[%s]=%v want %q", desc, n, e, m)
		}
	}
	anyCanceled := false
	for _, s := range want {
		anyCanceled = anyCanceled || s == dagrun.Canceled
	}
	switch {
	case len(wantErrs) > 0:
		if !errors.Is(rs.err, dagrun.ErrTaskFailed) {
			t.Errorf("%s: err %v, want ErrTaskFailed", desc, rs.err)
		}
	case anyCanceled:
		if rs.err != ctx.Err() || !errors.Is(rs.err, context.Canceled) {
			t.Errorf("%s: err %v, want ctx.Err", desc, rs.err)
		}
	default:
		if rs.err != nil {
			t.Errorf("%s: err %v, want nil", desc, rs.err)
		}
	}
	// Every task context ends once Execute returns.
	mu.Lock()
	for n, lt := range live {
		if lt.ctx.Err() == nil {
			t.Errorf("%s: ctx of %q live after Execute returned", desc, n)
		}
	}
	mu.Unlock()
}

// quiesce waits until the executor has absorbed a finished task, so that the
// next completion cannot overtake it. The API offers no such signal, so this
// reads goroutine stacks: exactly `running` task goroutines remain, and Execute
// itself is blocked on a channel. It returns false on timeout.
func quiesce(running int) bool {
	buf := make([]byte, 1<<20)
	deadline := time.Now().Add(waitLimit)
	for time.Now().Before(deadline) {
		n := runtime.Stack(buf, true)
		tasks, blocked, present := 0, false, false
		for _, g := range strings.Split(string(buf[:n]), "\n\n") {
			if strings.Contains(g, "created by dagrun.Execute") {
				tasks++
			} else if strings.Contains(g, "dagrun.Execute(") {
				present = true
				head, _, _ := strings.Cut(g, "\n")
				blocked = strings.Contains(head, "[chan receive") || strings.Contains(head, "[select")
			}
		}
		if tasks == running && (blocked || !present) {
			return true
		}
		runtime.Gosched()
	}
	return false
}

type ctxKey struct{}

type namedErr string

func (e namedErr) Error() string { return "err-" + string(e) }
