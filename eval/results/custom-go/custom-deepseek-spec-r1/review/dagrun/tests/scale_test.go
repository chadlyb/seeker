package dagrun_test

// Run explicitly with -run 'TestScale|TestObs'. These print measurements and
// observations; they live apart from the pass/fail suite.

import (
	"context"
	"errors"
	"fmt"
	"os"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"

	"dagrun"
)

func sizes(env string, def ...int) []int {
	v := os.Getenv(env)
	if v == "" {
		return def
	}
	var out []int
	for _, s := range strings.Split(v, ",") {
		n, _ := strconv.Atoi(s)
		out = append(out, n)
	}
	return out
}

func name(i int) string { return fmt.Sprintf("t%07d", i) }

func timed(label string, n int, tasks []dagrun.Task, opts dagrun.Options) {
	start := time.Now()
	rep, err := dagrun.Execute(context.Background(), tasks, opts)
	el := time.Since(start)
	started := 0
	if rep != nil {
		started = len(rep.Order)
	}
	fmt.Printf("%-28s n=%-8d par=%-3d %12.3f ms  started=%d err=%v\n", label, n, opts.Parallelism, float64(el.Microseconds())/1000, started, errors.Is(err, dagrun.ErrTaskFailed))
}

func TestScaleIndependent(t *testing.T) {
	for _, n := range sizes("SIZES", 10000, 20000, 40000, 50000) {
		for _, par := range []int{0, 8} {
			tasks := make([]dagrun.Task, n)
			for i := range tasks {
				tasks[i] = dagrun.Task{Name: name(i), Run: okRun}
			}
			timed("independent", n, tasks, dagrun.Options{Parallelism: par})
		}
	}
}

// t0 is last in the slice, so every task appears before its dependency.
func reverseChain(n int, root func(context.Context) error) []dagrun.Task {
	tasks := make([]dagrun.Task, n)
	for i := range tasks {
		id := n - 1 - i
		tasks[i] = dagrun.Task{Name: name(id), Run: okRun}
		if id > 0 {
			tasks[i].Deps = []string{name(id - 1)}
		} else {
			tasks[i].Run = root
		}
	}
	return tasks
}

func TestScaleChain(t *testing.T) {
	for _, n := range sizes("SIZES", 10000, 20000, 40000, 50000) {
		timed("reverse chain ok", n, reverseChain(n, okRun), dagrun.Options{Parallelism: 1})
		timed("reverse chain root fails", n, reverseChain(n, func(context.Context) error { return errors.New("x") }), dagrun.Options{Parallelism: 1})
	}
}

// r roots, and m tasks that each depend on all roots.
func TestScaleFanIn(t *testing.T) {
	for _, r := range sizes("ROOTS", 125, 250, 500) {
		m := 4 * r
		tasks := make([]dagrun.Task, 0, r+m)
		deps := make([]string, r)
		for i := 0; i < r; i++ {
			deps[i] = name(i)
			tasks = append(tasks, dagrun.Task{Name: name(i), Run: okRun})
		}
		for i := 0; i < m; i++ {
			tasks = append(tasks, dagrun.Task{Name: name(r + i), Deps: deps, Run: okRun})
		}
		timed(fmt.Sprintf("fan-in r=%d edges=%d", r, r*m), r+m, tasks, dagrun.Options{Parallelism: 1})
	}
}

func TestScaleCycleMessage(t *testing.T) {
	for _, n := range sizes("CYCLES", 10000, 20000, 40000, 50000, 100000, 200000) {
		tasks := make([]dagrun.Task, n)
		for i := range tasks {
			tasks[i] = dagrun.Task{Name: name(i), Deps: []string{name((i + 1) % n)}, Run: okRun}
		}
		start := time.Now()
		rep, err := dagrun.Execute(context.Background(), tasks, dagrun.Options{})
		el := time.Since(start)
		if rep != nil || !errors.Is(err, dagrun.ErrCycle) {
			t.Fatalf("rep %v err", rep)
		}
		fmt.Printf("%-28s n=%-8d %12.3f ms  msg bytes=%d\n", "cycle message", n, float64(el.Microseconds())/1000, len(err.Error()))
	}
}

func TestObsEmptyOrderNonNil(t *testing.T) {
	rep, err := dagrun.Execute(context.Background(), nil, dagrun.Options{})
	fmt.Printf("empty tasks: Order==nil: %v  err=%v\n", rep.Order == nil, err)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	rep, err = dagrun.Execute(ctx, []dagrun.Task{{Name: "a", Run: okRun}}, dagrun.Options{})
	fmt.Printf("canceled ctx, nothing started: Order==nil: %v  err=%v\n", rep.Order == nil, err)
}

func TestObsFailureErrorText(t *testing.T) {
	_, err := dagrun.Execute(context.Background(), []dagrun.Task{{Name: "a", Run: func(context.Context) error { return errors.New("x") }}}, dagrun.Options{})
	fmt.Printf("failure error text: %q\n", err.Error())
}

// runtime.Goexit is how t.FailNow leaves a task. The spec does not cover it.
func TestObsGoexitInTask(t *testing.T) {
	done := make(chan struct{})
	go func() {
		_, _ = dagrun.Execute(context.Background(), []dagrun.Task{{Name: "a", Run: func(context.Context) error { runtime.Goexit(); return nil }}}, dagrun.Options{})
		close(done)
	}()
	select {
	case <-done:
		fmt.Println("Goexit in task: Execute returned")
	case <-time.After(3 * time.Second):
		fmt.Println("Goexit in task: Execute HUNG (3s limit)")
	}
}
