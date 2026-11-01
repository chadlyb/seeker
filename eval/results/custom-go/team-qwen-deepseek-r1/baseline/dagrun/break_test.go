package brk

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

	cand "brk/cand"
	ref "brk/ref"
)

// spec is a neutral description so one scenario feeds both implementations.
type spec struct {
	name string
	deps []string
	act  int // 0 ok, 1 err, 2 panic, 3 cancel ctx then ok, 4 cancel ctx then err
}

type result struct {
	Status map[string]string
	Errors map[string]string
	Order  []string
	Class  string
	Nil    bool
}

func class(err error, sent ...error) string {
	if err == nil {
		return "nil"
	}
	names := []string{"Invalid", "Cycle", "TaskFailed"}
	for i, s := range sent {
		if errors.Is(err, s) {
			return names[i]
		}
	}
	if errors.Is(err, context.Canceled) {
		return "Canceled"
	}
	if errors.Is(err, context.DeadlineExceeded) {
		return "Deadline"
	}
	return "other:" + err.Error()
}

func act(s spec, cancel func()) func(context.Context) error {
	return func(context.Context) error {
		switch s.act {
		case 1:
			return errors.New("boom " + s.name)
		case 2:
			panic("pp " + s.name)
		case 3:
			cancel()
		case 4:
			cancel()
			return errors.New("boom " + s.name)
		}
		return nil
	}
}

func runCand(sp []spec, p int, ff bool) result {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	ts := make([]cand.Task, len(sp))
	for i, s := range sp {
		ts[i] = cand.Task{Name: s.name, Deps: s.deps, Run: act(s, cancel)}
	}
	r, err := cand.Execute(ctx, ts, cand.Options{Parallelism: p, FailFast: ff})
	return toResC(r, err)
}

func toResC(r *cand.Report, err error) result {
	out := result{Class: class(err, cand.ErrInvalid, cand.ErrCycle, cand.ErrTaskFailed), Nil: r == nil}
	if r == nil {
		return out
	}
	out.Status, out.Errors, out.Order = map[string]string{}, map[string]string{}, r.Order
	for k, v := range r.Status {
		out.Status[k] = v.String()
	}
	for k, v := range r.Errors {
		out.Errors[k] = v.Error()
	}
	return out
}

func runRef(sp []spec, p int, ff bool) result {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	ts := make([]ref.Task, len(sp))
	for i, s := range sp {
		ts[i] = ref.Task{Name: s.name, Deps: s.deps, Run: act(s, cancel)}
	}
	r, err := ref.Execute(ctx, ts, ref.Options{Parallelism: p, FailFast: ff})
	return toResR(r, err)
}

func toResR(r *ref.Report, err error) result {
	out := result{Class: class(err, ref.ErrInvalid, ref.ErrCycle, ref.ErrTaskFailed), Nil: r == nil}
	if r == nil {
		return out
	}
	out.Status, out.Errors, out.Order = map[string]string{}, map[string]string{}, r.Order
	for k, v := range r.Status {
		out.Status[k] = v.String()
	}
	for k, v := range r.Errors {
		out.Errors[k] = v.Error()
	}
	return out
}

func genDAG(r *rand.Rand, n int, pFail int) []spec {
	names := r.Perm(n)
	sp := make([]spec, n)
	for i := 0; i < n; i++ {
		s := spec{name: fmt.Sprintf("t%02d", names[i])}
		for j := 0; j < i; j++ {
			if r.Intn(100) < 25 {
				s.deps = append(s.deps, sp[j].name)
				if r.Intn(5) == 0 {
					s.deps = append(s.deps, sp[j].name)
				}
			}
		}
		if r.Intn(100) < pFail {
			s.act = 1 + r.Intn(4)
		}
		sp[i] = s
	}
	r.Shuffle(n, func(a, b int) { sp[a], sp[b] = sp[b], sp[a] })
	return sp
}

// Parallelism 1 is fully deterministic, so reports must match the reference.
func TestDiffSerial(t *testing.T) {
	r := rand.New(rand.NewSource(7))
	for i := 0; i < 60000; i++ {
		sp := genDAG(r, r.Intn(10), []int{0, 10, 30}[r.Intn(3)])
		ff := r.Intn(2) == 0
		a, b := runCand(sp, 1, ff), runRef(sp, 1, ff)
		if !reflect.DeepEqual(a, b) {
			t.Fatalf("mismatch ff=%v %+v\ncand=%+v\nref =%+v", ff, sp, a, b)
		}
	}
}

// Stepped parallel runs: a controller finishes one running task at a time and
// waits for the executor to settle, so the start order is deterministic.
type stepper struct {
	mu      sync.Mutex
	running map[string]chan struct{}
	maxRun  int
}

func (s *stepper) start(name string) chan struct{} {
	s.mu.Lock()
	defer s.mu.Unlock()
	c := make(chan struct{})
	s.running[name] = c
	if len(s.running) > s.maxRun {
		s.maxRun = len(s.running)
	}
	return c
}

func (s *stepper) finishOne(r *rand.Rand) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.running) == 0 {
		return
	}
	ks := []string{}
	for k := range s.running {
		ks = append(ks, k)
	}
	sort.Strings(ks)
	k := ks[r.Intn(len(ks))]
	close(s.running[k])
	delete(s.running, k)
}

func drive(st *stepper, r *rand.Rand, done chan struct{}) {
	for {
		time.Sleep(2 * time.Millisecond)
		select {
		case <-done:
			return
		default:
		}
		st.finishOne(r)
	}
}

func TestDiffStepped(t *testing.T) {
	gr := rand.New(rand.NewSource(11))
	for i := 0; i < 400; i++ {
		sp := genDAG(gr, 2+gr.Intn(9), []int{0, 15}[gr.Intn(2)])
		for k := range sp {
			if sp[k].act > 2 {
				sp[k].act = 1
			}
		}
		p, ff, seed := 1+gr.Intn(4), gr.Intn(2) == 0, gr.Int63()
		var a, b result
		var ma, mb int
		{
			st := &stepper{running: map[string]chan struct{}{}}
			ts := make([]cand.Task, len(sp))
			for k, s := range sp {
				s := s
				ts[k] = cand.Task{Name: s.name, Deps: s.deps, Run: func(c context.Context) error { <-st.start(s.name); return act(s, nil)(c) }}
			}
			done := make(chan struct{})
			var wg sync.WaitGroup
			wg.Add(1)
			go func() { defer wg.Done(); drive(st, rand.New(rand.NewSource(seed)), done) }()
			rp, err := cand.Execute(context.Background(), ts, cand.Options{Parallelism: p, FailFast: ff})
			close(done)
			wg.Wait()
			a, ma = toResC(rp, err), st.maxRun
		}
		{
			st := &stepper{running: map[string]chan struct{}{}}
			ts := make([]ref.Task, len(sp))
			for k, s := range sp {
				s := s
				ts[k] = ref.Task{Name: s.name, Deps: s.deps, Run: func(c context.Context) error { <-st.start(s.name); return act(s, nil)(c) }}
			}
			done := make(chan struct{})
			var wg sync.WaitGroup
			wg.Add(1)
			go func() { defer wg.Done(); drive(st, rand.New(rand.NewSource(seed)), done) }()
			rp, err := ref.Execute(context.Background(), ts, ref.Options{Parallelism: p, FailFast: ff})
			close(done)
			wg.Wait()
			b, mb = toResR(rp, err), st.maxRun
		}
		if ma > p {
			t.Errorf("cand exceeded parallelism %d: %d", p, ma)
		}
		if mb > p {
			t.Errorf("ref exceeded parallelism %d: %d", p, mb)
		}
		if !reflect.DeepEqual(a, b) {
			t.Errorf("stepped mismatch p=%d ff=%v spec=%+v\ncand=%+v\nref =%+v", p, ff, sp, a, b)
		}
	}
}

func TestValidation(t *testing.T) {
	f := func(context.Context) error { return nil }
	cases := [][]spec{
		{{name: ""}}, {{name: "a"}, {name: "a"}}, {{name: "a", deps: []string{"zz"}}},
		{{name: "a", deps: []string{"a"}}}, {{name: "a", deps: []string{"a", "a"}}},
		{{name: "a", deps: []string{"b"}}, {name: "b", deps: []string{"a"}}},
		{{name: "x", deps: []string{"a"}}, {name: "a", deps: []string{"b"}}, {name: "b", deps: []string{"c"}}, {name: "c", deps: []string{"b"}}},
	}
	for _, c := range cases {
		ts := make([]cand.Task, len(c))
		for i, s := range c {
			ts[i] = cand.Task{Name: s.name, Deps: s.deps, Run: f}
		}
		r, err := cand.Execute(context.Background(), ts, cand.Options{})
		t.Logf("%+v -> report=%v err=%v", c, r != nil, err)
	}
	_, err := cand.Execute(context.Background(), []cand.Task{{Name: "a"}, {Name: ""}}, cand.Options{})
	t.Logf("nil run first: %v", err)

	// Random cyclic graphs: the reported cycle must follow real edges.
	r := rand.New(rand.NewSource(3))
	cycles := 0
	for i := 0; i < 50000; i++ {
		n := 2 + r.Intn(8)
		ts := make([]cand.Task, n)
		edges := map[string]bool{}
		for k := range ts {
			ts[k] = cand.Task{Name: fmt.Sprintf("n%d", k), Run: f}
			for d := 0; d < n; d++ {
				if r.Intn(100) < 18 {
					dep := fmt.Sprintf("n%d", d)
					ts[k].Deps = append(ts[k].Deps, dep)
					edges[ts[k].Name+">"+dep] = true
				}
			}
		}
		_, err := cand.Execute(context.Background(), ts, cand.Options{Parallelism: 1})
		if err == nil {
			continue
		}
		if !errors.Is(err, cand.ErrCycle) || errors.Is(err, cand.ErrInvalid) {
			t.Fatalf("class: %v", err)
		}
		cycles++
		msg := strings.TrimPrefix(err.Error(), "dagrun: cycle: ")
		parts := strings.Split(msg, " -> ")
		if len(parts) < 2 || parts[0] != parts[len(parts)-1] {
			t.Fatalf("bad cycle %q", msg)
		}
		seen := map[string]bool{}
		for k := 0; k+1 < len(parts); k++ {
			if seen[parts[k]] || !edges[parts[k]+">"+parts[k+1]] {
				t.Fatalf("bad cycle %q edges=%v", msg, edges)
			}
			seen[parts[k]] = true
		}
	}
	t.Logf("cycles checked: %d", cycles)
}

func TestContextSemantics(t *testing.T) {
	// Run ctx is canceled after Execute returns; values are inherited.
	type key struct{}
	base := context.WithValue(context.Background(), key{}, "v")
	var got context.Context
	r, err := cand.Execute(base, []cand.Task{{Name: "a", Run: func(c context.Context) error { got = c; return nil }}}, cand.Options{})
	t.Logf("%v %v value=%v ctxErrAfter=%v", r.Status, err, got.Value(key{}), got.Err())
	if got.Err() == nil || got.Value(key{}) != "v" {
		t.Error("task ctx not derived or not canceled")
	}
	// Deadline expiring while a task runs.
	ctx, c := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer c()
	rp, err := cand.Execute(ctx, []cand.Task{
		{Name: "a", Run: func(c context.Context) error { <-c.Done(); return nil }},
		{Name: "b", Deps: []string{"a"}, Run: func(c context.Context) error { return nil }},
	}, cand.Options{})
	t.Logf("deadline: %v %v", rp.Status, err)
	if !errors.Is(err, context.DeadlineExceeded) || rp.Status["a"] != cand.Succeeded || rp.Status["b"] != cand.Canceled {
		t.Error("deadline semantics")
	}
	// Precanceled context.
	pre, c2 := context.WithCancel(context.Background())
	c2()
	rp, err = cand.Execute(pre, []cand.Task{{Name: "a", Run: func(context.Context) error { t.Error("started"); return nil }}, {Name: "b", Deps: []string{"a"}, Run: func(context.Context) error { return nil }}}, cand.Options{})
	t.Logf("precanceled: %v %v order=%v", rp.Status, err, rp.Order)
	rp, err = cand.Execute(pre, nil, cand.Options{})
	t.Logf("empty precanceled: %+v %v", rp, err)
	// Cancel from inside a task must block the next start, every time.
	for i := 0; i < 20000; i++ {
		ctx, cancel := context.WithCancel(context.Background())
		var started atomic.Int32
		cand.Execute(ctx, []cand.Task{
			{Name: "a", Run: func(context.Context) error { cancel(); return nil }},
			{Name: "b", Run: func(context.Context) error { started.Add(1); return nil }},
		}, cand.Options{Parallelism: 1})
		if started.Load() != 0 {
			t.Fatalf("started after cancel at iter %d", i)
		}
		cancel()
	}
	// Panic with nil and with an error value.
	rp, err = cand.Execute(context.Background(), []cand.Task{
		{Name: "n", Run: func(context.Context) error { panic(nil) }},
		{Name: "e", Run: func(context.Context) error { panic(errors.New("x")) }},
	}, cand.Options{})
	t.Logf("panics: %v %v %v", rp.Status, rp.Errors, err)
}

// runtime.Goexit inside Run, which is what t.FailNow does.
func TestGoexit(t *testing.T) {
	run := func(name string, exec func() error) {
		c := make(chan error, 1)
		go func() { c <- exec() }()
		select {
		case e := <-c:
			t.Logf("%s returned %v", name, e)
		case <-time.After(1500 * time.Millisecond):
			t.Logf("%s HANG on Goexit", name)
		}
	}
	run("cand", func() error {
		_, e := cand.Execute(context.Background(), []cand.Task{{Name: "a", Run: func(context.Context) error { runtime.Goexit(); return nil }}}, cand.Options{})
		return e
	})
	run("ref", func() error {
		_, e := ref.Execute(context.Background(), []ref.Task{{Name: "a", Run: func(context.Context) error { runtime.Goexit(); return nil }}}, ref.Options{})
		return e
	})
}

func TestPerf(t *testing.T) {
	f := func(context.Context) error { return nil }
	for _, n := range []int{20000, 100000} {
		tc := make([]cand.Task, n)
		tr := make([]ref.Task, n)
		for i := range tc {
			nm := fmt.Sprintf("t%07d", i)
			tc[i] = cand.Task{Name: nm, Run: f}
			tr[i] = ref.Task{Name: nm, Run: f}
		}
		for _, p := range []int{0, 1} {
			s := time.Now()
			cand.Execute(context.Background(), tc, cand.Options{Parallelism: p})
			dc := time.Since(s)
			s = time.Now()
			ref.Execute(context.Background(), tr, ref.Options{Parallelism: p})
			t.Logf("n=%d p=%d cand=%v ref=%v", n, p, dc, time.Since(s))
		}
	}
	n := 200000
	tc := make([]cand.Task, n)
	for i := range tc {
		tc[i] = cand.Task{Name: fmt.Sprintf("t%07d", i), Run: f}
		if i > 0 {
			tc[i].Deps = []string{tc[i-1].Name}
		}
	}
	s := time.Now()
	_, err := cand.Execute(context.Background(), tc, cand.Options{Parallelism: 1})
	t.Logf("chain n=%d %v %v", n, time.Since(s), err)
}

func TestGoroutineLeak(t *testing.T) {
	before := runtime.NumGoroutine()
	for i := 0; i < 200; i++ {
		cand.Execute(context.Background(), []cand.Task{{Name: "a", Run: func(context.Context) error { return errors.New("x") }}, {Name: "b", Run: func(c context.Context) error { <-c.Done(); return nil }}}, cand.Options{FailFast: true})
	}
	time.Sleep(50 * time.Millisecond)
	if after := runtime.NumGoroutine(); after > before+2 {
		t.Errorf("leak %d -> %d", before, after)
	}
}
