package dagrun_test

import (
	"context"
	"dagrun"
	"fmt"
	"testing"
	"time"
)

// TestWide times independent tasks at parallelism 8, to show how the scheduler scales.
func TestWide(t *testing.T) {
	for _, n := range []int{10000, 20000, 40000} {
		ts := make([]dagrun.Task, n)
		for i := range ts {
			ts[i] = dagrun.Task{Name: fmt.Sprintf("n%07d", i), Run: func(context.Context) error { return nil }}
		}
		s := time.Now()
		if _, err := dagrun.Execute(context.Background(), ts, dagrun.Options{Parallelism: 8}); err != nil {
			t.Fatal(err)
		}
		t.Logf("wide n=%d: %v", n, time.Since(s))
	}
}
