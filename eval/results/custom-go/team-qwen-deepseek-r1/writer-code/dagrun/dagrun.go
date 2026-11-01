package dagrun

import (
	"context"
	"fmt"
	"sort"
	"strings"
)

// Status represents the final state of a task.
type Status int

const (
	Succeeded Status = iota + 1 // Run returned nil
	Failed                      // Run returned an error or panicked
	Skipped                     // never started because a dependency failed or was skipped
	Canceled                    // never started for any other reason (ctx done, fail-fast)
)

// String returns the string representation of Status.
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

// Task represents a unit of work with dependencies.
type Task struct {
	Name string
	Deps []string
	Run  func(ctx context.Context) error
}

// Options configures the executor behavior.
type Options struct {
	Parallelism int
	FailFast    bool
}

// Report contains the results of execution.
type Report struct {
	Status map[string]Status
	Errors map[string]error
	Order  []string
}

var (
	ErrInvalid    = fmt.Errorf("dagrun: invalid task graph")
	ErrCycle      = fmt.Errorf("dagrun: cycle")
	ErrTaskFailed = fmt.Errorf("dagrun: task failed")
)

func Execute(ctx context.Context, tasks []Task, opts Options) (*Report, error) {
	n := len(tasks)
	if n == 0 {
		return &Report{
			Status: map[string]Status{},
			Errors: map[string]error{},
			Order:  []string{},
		}, nil
	}

	nameToIdx := make(map[string]int, n)
	for i, t := range tasks {
		if t.Name == "" {
			return nil, fmt.Errorf("%w: empty task name", ErrInvalid)
		}
		if _, exists := nameToIdx[t.Name]; exists {
			return nil, fmt.Errorf("%w: duplicate task %q", ErrInvalid, t.Name)
		}
		if t.Run == nil {
			return nil, fmt.Errorf("%w: task %q has nil Run", ErrInvalid, t.Name)
		}
		nameToIdx[t.Name] = i
	}

	for _, t := range tasks {
		for _, dep := range t.Deps {
			if _, exists := nameToIdx[dep]; !exists {
				return nil, fmt.Errorf("%w: task %q depends on unknown task %q", ErrInvalid, t.Name, dep)
			}
		}
	}

	if cycleErr := detectCycle(tasks, nameToIdx); cycleErr != nil {
		return nil, cycleErr
	}

	taskInfo := make(map[string][]string, n)
	dependents := make(map[string][]string, n)
	depCount := make(map[string]int, n)

	for _, t := range tasks {
		seen := make(map[string]bool)
		var uniqueDeps []string
		for _, d := range t.Deps {
			if !seen[d] {
				seen[d] = true
				uniqueDeps = append(uniqueDeps, d)
			}
		}
		taskInfo[t.Name] = uniqueDeps
		depCount[t.Name] = len(uniqueDeps)
		for _, d := range uniqueDeps {
			dependents[d] = append(dependents[d], t.Name)
		}
	}

	topoOrder := computeTopoOrder(tasks, depCount, dependents)

	var ready []string
	for _, t := range tasks {
		if depCount[t.Name] == 0 {
			ready = append(ready, t.Name)
		}
	}
	sort.Strings(ready)

	taskCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	type completion struct {
		name string
		err  error
	}
	doneCh := make(chan completion, n)

	statusMap := make(map[string]Status, n)
	errMap := make(map[string]error)
	order := []string{}
	running := 0
	stopped := false
	hasFailed := false
	maxConc := opts.Parallelism

	processCompletion := func(comp completion) {
		if comp.err != nil {
			statusMap[comp.name] = Failed
			errMap[comp.name] = comp.err
			hasFailed = true
			if opts.FailFast {
				stopped = true
				cancel()
			}
		} else {
			statusMap[comp.name] = Succeeded
			for _, dep := range dependents[comp.name] {
				depCount[dep]--
				if depCount[dep] == 0 {
					ready = append(ready, dep)
				}
			}
		}
	}

	for {
		for {
			if stopped || ctx.Err() != nil {
				break
			}
			if maxConc > 0 && running >= maxConc {
				break
			}
			if len(ready) == 0 {
				break
			}
			sort.Strings(ready)
			name := ready[0]
			ready = ready[1:]
			order = append(order, name)
			running++
			go func(name string, fn func(context.Context) error) {
				var err error
				func() {
					defer func() {
						if r := recover(); r != nil {
							err = fmt.Errorf("dagrun: task %q panicked: %v", name, r)
						}
					}()
					err = fn(taskCtx)
				}()
				doneCh <- completion{name: name, err: err}
			}(name, tasks[nameToIdx[name]].Run)
		}

		if running == 0 {
			break
		}

		if stopped || ctx.Err() != nil {
			for running > 0 {
				comp := <-doneCh
				processCompletion(comp)
				running--
			}
			break
		}

		select {
		case <-ctx.Done():
		case comp := <-doneCh:
			processCompletion(comp)
			running--
		}
	}

	hasCanceled := false
	for _, name := range topoOrder {
		if statusMap[name] != 0 {
			continue
		}
		skipped := false
		for _, dep := range taskInfo[name] {
			if statusMap[dep] == Failed || statusMap[dep] == Skipped {
				skipped = true
				break
			}
		}
		if skipped {
			statusMap[name] = Skipped
		} else {
			statusMap[name] = Canceled
			hasCanceled = true
		}
	}

	var retErr error
	if hasFailed {
		retErr = fmt.Errorf("%w: one or more tasks failed", ErrTaskFailed)
	} else if hasCanceled {
		retErr = ctx.Err()
	}

	return &Report{
		Status: statusMap,
		Errors: errMap,
		Order:  order,
	}, retErr
}

func detectCycle(tasks []Task, nameToIdx map[string]int) error {
	const (
		white = 0
		gray  = 1
		black = 2
	)
	color := make(map[string]int, len(tasks))
	var path []string

	var dfs func(name string) error
	dfs = func(name string) error {
		color[name] = gray
		path = append(path, name)

		seen := make(map[string]bool)
		for _, dep := range tasks[nameToIdx[name]].Deps {
			if seen[dep] {
				continue
			}
			seen[dep] = true
			if color[dep] == gray {
				idx := 0
				for i, p := range path {
					if p == dep {
						idx = i
						break
					}
				}
				cycle := path[idx:]
				parts := make([]string, 0, len(cycle)+1)
				parts = append(parts, cycle...)
				parts = append(parts, dep)
				return fmt.Errorf("%w: %s", ErrCycle, strings.Join(parts, " -> "))
			}
			if color[dep] == white {
				if err := dfs(dep); err != nil {
					return err
				}
			}
		}

		color[name] = black
		path = path[:len(path)-1]
		return nil
	}

	for _, t := range tasks {
		if color[t.Name] == white {
			if err := dfs(t.Name); err != nil {
				return err
			}
		}
	}
	return nil
}

func computeTopoOrder(tasks []Task, depCount map[string]int, dependents map[string][]string) []string {
	n := len(tasks)
	inDegree := make(map[string]int, n)
	for _, t := range tasks {
		inDegree[t.Name] = depCount[t.Name]
	}

	var queue []string
	for _, t := range tasks {
		if inDegree[t.Name] == 0 {
			queue = append(queue, t.Name)
		}
	}

	var order []string
	for len(queue) > 0 {
		name := queue[0]
		queue = queue[1:]
		order = append(order, name)
		for _, dep := range dependents[name] {
			inDegree[dep]--
			if inDegree[dep] == 0 {
				queue = append(queue, dep)
			}
		}
	}

	return order
}
