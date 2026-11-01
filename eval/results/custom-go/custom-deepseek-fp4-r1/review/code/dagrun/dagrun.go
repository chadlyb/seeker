package dagrun

import (
	"context"
	"errors"
	"fmt"
	"sync"
)

type Status int

const (
	Succeeded Status = iota + 1
	Failed
	Skipped
	Canceled
)

func (s Status) String() string {
	switch s {
	case Succeeded:
		return "succeeded"
	case Failed:
		return "failed"
	case Skipped:
		return "skipped"
	case Canceled:
		return "canceled"
	default:
		return "unknown"
	}
}

type Task struct {
	Name string
	Deps []string
	Run  func(ctx context.Context) error
}

type Options struct {
	Parallelism int
	FailFast    bool
}

type Report struct {
	Status map[string]Status
	Errors map[string]error
	Order  []string
}

var (
	ErrInvalid    = errors.New("dagrun: invalid task graph")
	ErrCycle      = errors.New("dagrun: cycle")
	ErrTaskFailed = errors.New("dagrun: task failed")
)

func Execute(ctx context.Context, tasks []Task, opts Options) (*Report, error) {
	if err := validate(tasks); err != nil {
		return nil, err
	}

	n := len(tasks)
	if n == 0 {
		return &Report{
			Status: map[string]Status{},
			Errors: map[string]error{},
			Order:  []string{},
		}, nil
	}

	index := make(map[string]int, n)
	deps := make([][]int, n)
	dependents := make([][]int, n)
	indegree := make([]int, n)

	for i, task := range tasks {
		index[task.Name] = i
	}

	for i, task := range tasks {
		seen := make(map[string]bool, len(task.Deps))
		for _, dep := range task.Deps {
			if seen[dep] {
				continue
			}
			seen[dep] = true
			j := index[dep]
			deps[i] = append(deps[i], j)
			dependents[j] = append(dependents[j], i)
			indegree[i]++
		}
	}

	if cyc := findCycle(tasks, deps); cyc != nil {
		msg := ""
		for i, name := range cyc {
			if i > 0 {
				msg += " -> "
			}
			msg += name
		}
		return nil, fmt.Errorf("%w: %s", ErrCycle, msg)
	}

	report := &Report{
		Status: make(map[string]Status, n),
		Errors: make(map[string]error),
		Order:  make([]string, 0, n),
	}

	runCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	status := make([]Status, n)
	started := make([]bool, n)
	remainingDeps := make([]int, n)
	copy(remainingDeps, indegree)

	var mu sync.Mutex
	cond := sync.NewCond(&mu)

	running := 0
	completed := 0
	stopped := false
	var firstFailure error

	failFast := opts.FailFast
	parallelism := opts.Parallelism

	isReady := func(i int) bool {
		if started[i] || remainingDeps[i] != 0 || status[i] != 0 {
			return false
		}
		for _, dep := range deps[i] {
			if status[dep] != Succeeded {
				return false
			}
		}
		return true
	}

	var completeTask func(i int, st Status, err error)

	startTask := func(i int) {
		started[i] = true
		report.Order = append(report.Order, tasks[i].Name)
		running++
		go func() {
			defer func() {
				if r := recover(); r != nil {
					mu.Lock()
					completeTask(i, Failed, fmt.Errorf("dagrun: task %q panicked: %v", tasks[i].Name, r))
					mu.Unlock()
				}
			}()

			err := tasks[i].Run(runCtx)

			mu.Lock()
			if err != nil {
				completeTask(i, Failed, err)
			} else {
				completeTask(i, Succeeded, nil)
			}
			mu.Unlock()
		}()
	}

	completeTask = func(i int, st Status, err error) {
		if status[i] != 0 {
			return
		}
		status[i] = st
		running--
		completed++

		if st == Failed {
			report.Errors[tasks[i].Name] = err
			if firstFailure == nil {
				firstFailure = err
			}
			if failFast {
				stopped = true
				cancel()
			}
		}

		for _, child := range dependents[i] {
			remainingDeps[child]--
		}
		cond.Broadcast()
	}

	for {
		mu.Lock()

		if !stopped && ctx.Err() != nil {
			stopped = true
			cancel()
		}

		for completed < n {
			if !stopped && ctx.Err() != nil {
				stopped = true
				cancel()
			}
			if !stopped && (parallelism <= 0 || running < parallelism) {
				best := -1
				for i := 0; i < n; i++ {
					if !started[i] && isReady(i) {
						if best == -1 || tasks[i].Name < tasks[best].Name {
							best = i
						}
					}
				}
				if best != -1 {
					startTask(best)
					continue
				}
			}
			if running == 0 {
				break
			}
			cond.Wait()
		}

		if completed >= n {
			mu.Unlock()
			break
		}

		if running == 0 {
			mu.Unlock()
			break
		}
		mu.Unlock()
	}

	mu.Lock()
	for i := 0; i < n; i++ {
		if status[i] == 0 {
			status[i] = Canceled
		}
	}
	changed := true
	for changed {
		changed = false
		for i := 0; i < n; i++ {
			if status[i] != Canceled {
				continue
			}
			for _, dep := range deps[i] {
				if status[dep] == Failed || status[dep] == Skipped {
					status[i] = Skipped
					changed = true
					break
				}
			}
		}
	}
	for i := 0; i < n; i++ {
		report.Status[tasks[i].Name] = status[i]
	}
	mu.Unlock()

	for _, st := range status {
		if st == Failed {
			return report, fmt.Errorf("%w: %v", ErrTaskFailed, firstFailure)
		}
	}

	for _, st := range status {
		if st == Canceled {
			return report, ctx.Err()
		}
	}

	return report, nil
}

func validate(tasks []Task) error {
	seen := make(map[string]bool, len(tasks))
	for _, task := range tasks {
		if task.Name == "" {
			return fmt.Errorf("%w: empty task name", ErrInvalid)
		}
		if seen[task.Name] {
			return fmt.Errorf("%w: duplicate task %q", ErrInvalid, task.Name)
		}
		seen[task.Name] = true
		if task.Run == nil {
			return fmt.Errorf("%w: task %q has nil Run", ErrInvalid, task.Name)
		}
	}

	for _, task := range tasks {
		for _, dep := range task.Deps {
			if !seen[dep] {
				return fmt.Errorf("%w: task %q depends on unknown task %q", ErrInvalid, task.Name, dep)
			}
		}
	}

	return nil
}

func findCycle(tasks []Task, deps [][]int) []string {
	state := make([]int, len(tasks))
	var stack []int
	var cycle []string

	var dfs func(i int) bool
	dfs = func(i int) bool {
		state[i] = 1
		stack = append(stack, i)
		for _, dep := range deps[i] {
			if state[dep] == 0 {
				if dfs(dep) {
					return true
				}
			} else if state[dep] == 1 {
				pos := 0
				for j, v := range stack {
					if v == dep {
						pos = j
						break
					}
				}
				for _, v := range stack[pos:] {
					cycle = append(cycle, tasks[v].Name)
				}
				cycle = append(cycle, tasks[dep].Name)
				return true
			}
		}
		stack = stack[:len(stack)-1]
		state[i] = 2
		return false
	}

	for i := 0; i < len(tasks); i++ {
		if state[i] == 0 && dfs(i) {
			return cycle
		}
	}
	return nil
}
