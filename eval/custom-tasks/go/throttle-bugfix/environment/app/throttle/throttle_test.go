package throttle_test

import (
	"context"
	"testing"

	"throttle/throttle"
)

func TestAllowBurst(t *testing.T) {
	l := throttle.New(2)
	if !l.Allow("k") || !l.Allow("k") {
		t.Fatal("expected two allows")
	}
	if l.Allow("k") {
		t.Fatal("expected deny")
	}
}

func TestTickRefills(t *testing.T) {
	l := throttle.New(2)
	l.Allow("k")
	l.Allow("k")
	l.Tick()
	if !l.Allow("k") {
		t.Fatal("expected allow after tick")
	}
}

func TestWaitImmediate(t *testing.T) {
	l := throttle.New(1)
	if err := l.Wait(context.Background(), "k"); err != nil {
		t.Fatal(err)
	}
	if l.Tokens("k") != 0 {
		t.Fatal("expected empty bucket")
	}
}

func TestWaitAfterClose(t *testing.T) {
	l := throttle.New(1)
	l.Close()
	if err := l.Wait(context.Background(), "k"); err != throttle.ErrClosed {
		t.Fatalf("got %v", err)
	}
}
