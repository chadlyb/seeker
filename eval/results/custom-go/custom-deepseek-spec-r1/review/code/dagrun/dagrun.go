package dagrun

import (
	"context"
	"errors"
	"fmt"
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

type state struct {
	task    Task
	deps    []*state
	status  Status
	started bool
	err     error
}

type result struct {
	st  *state
	err error
}

func Execute(ctx context.Context, tasks []Task, opts Options) (*Report, error) {
	if err := validate(tasks); err != nil {
		return nil, err
	}
	r := &Report{Status: make(map[string]Status), Errors: make(map[string]error)}
	if len(tasks) == 0 {
		return r, nil
	}
	byName := make(map[string]*state, len(tasks))
	states := make([]*state, 0, len(tasks))
	for _, t := range tasks {
		st := &state{task: t}
		byName[t.Name] = st
		states = append(states, st)
	}
	for _, st := range states {
		seen := map[string]bool{}
		for _, d := range st.task.Deps {
			if !seen[d] {
				seen[d] = true
				st.deps = append(st.deps, byName[d])
			}
		}
	}
	runCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	results := make(chan result, len(tasks))
	running := 0
	stopped := false
	startAvailable := func() {
		if stopped {
			return
		}
		limit := opts.Parallelism
		if limit <= 0 {
			limit = len(tasks)
		}
		for running < limit {
			if ctx.Err() != nil {
				stopped = true
				return
			}
			var next *state
			for _, st := range states {
				if st.started {
					continue
				}
				ok := true
				for _, d := range st.deps {
					if d.status != Succeeded {
						ok = false
						break
					}
				}
				if ok && (next == nil || st.task.Name < next.task.Name) {
					next = st
				}
			}
			if next == nil {
				return
			}
			next.started = true
			r.Order = append(r.Order, next.task.Name)
			running++
			go func(st *state) {
				var err error
				func() {
					defer func() {
						if rec := recover(); rec != nil {
							err = fmt.Errorf("dagrun: task %q panicked: %v", st.task.Name, rec)
						}
					}()
					err = st.task.Run(runCtx)
				}()
				results <- result{st: st, err: err}
			}(next)
		}
	}
	for {
		startAvailable()
		if running == 0 {
			break
		}
		res := <-results
		running--
		if res.err != nil {
			res.st.status = Failed
			res.st.err = res.err
			if opts.FailFast {
				stopped = true
				cancel()
			}
		} else {
			res.st.status = Succeeded
		}
		if ctx.Err() != nil {
			stopped = true
		}
	}
	for _, st := range states {
		if st.started {
			r.Status[st.task.Name] = st.status
			if st.status == Failed {
				r.Errors[st.task.Name] = st.err
			}
		} else {
			r.Status[st.task.Name] = Canceled
		}
	}
	for changed := true; changed; {
		changed = false
		for _, st := range states {
			if st.started || r.Status[st.task.Name] == Skipped {
				continue
			}
			for _, d := range st.deps {
				if s := r.Status[d.task.Name]; s == Failed || s == Skipped {
					r.Status[st.task.Name] = Skipped
					changed = true
					break
				}
			}
		}
	}
	if len(r.Errors) > 0 {
		return r, fmt.Errorf("%w", ErrTaskFailed)
	}
	for _, s := range r.Status {
		if s == Canceled {
			return r, ctx.Err()
		}
	}
	return r, nil
}

func validate(tasks []Task) error {
	names := make(map[string]bool, len(tasks))
	for _, t := range tasks {
		if t.Name == "" {
			return fmt.Errorf("%w: empty task name", ErrInvalid)
		}
		if names[t.Name] {
			return fmt.Errorf("%w: duplicate task %q", ErrInvalid, t.Name)
		}
		names[t.Name] = true
		if t.Run == nil {
			return fmt.Errorf("%w: task %q has nil Run", ErrInvalid, t.Name)
		}
	}

	for _, t := range tasks {
		for _, dep := range t.Deps {
			if !names[dep] {
				return fmt.Errorf("%w: task %q depends on unknown task %q", ErrInvalid, t.Name, dep)
			}
		}
	}

	if cycle := findCycle(tasks); cycle != nil {
		return fmt.Errorf("%w: %s", ErrCycle, join(cycle))
	}

	return nil
}

func findCycle(tasks []Task) []string {
	adj := make(map[string][]string, len(tasks))
	for _, t := range tasks {
		seen := make(map[string]bool, len(t.Deps))
		for _, d := range t.Deps {
			if !seen[d] {
				seen[d] = true
				adj[t.Name] = append(adj[t.Name], d)
			}
		}
	}

	const (
		white = 0
		gray  = 1
		black = 2
	)
	color := make(map[string]int, len(tasks))
	var stack []string
	var cycle []string

	var dfs func(string) bool
	dfs = func(name string) bool {
		color[name] = gray
		stack = append(stack, name)
		for _, dep := range adj[name] {
			switch color[dep] {
			case white:
				if dfs(dep) {
					return true
				}
			case gray:
				idx := 0
				for i, v := range stack {
					if v == dep {
						idx = i
						break
					}
				}
				cycle = append([]string{}, stack[idx:]...)
				cycle = append(cycle, dep)
				return true
			}
		}
		stack = stack[:len(stack)-1]
		color[name] = black
		return false
	}

	for _, t := range tasks {
		if color[t.Name] == white && dfs(t.Name) {
			return cycle
		}
	}

	return nil
}

func join(names []string) string {
	if len(names) == 0 {
		return ""
	}
	s := names[0]
	for _, n := range names[1:] {
		s += " -> " + n
	}
	return s
}
