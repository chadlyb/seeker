package stencil_test

import (
	"testing"

	"stencil/stencil"
)

func render(t *testing.T, src string, data map[string]any) string {
	t.Helper()
	out, err := stencil.Render(src, data)
	if err != nil {
		t.Fatalf("Render(%q): %v", src, err)
	}
	return out
}

func TestOutput(t *testing.T) {
	got := render(t, "Hello {{ name }}! You are {{ age }}.", map[string]any{"name": "Ada", "age": 36})
	if got != "Hello Ada! You are 36." {
		t.Fatalf("got %q", got)
	}
}

func TestIfElse(t *testing.T) {
	src := "{% if n > 1 %}many{% else %}one{% end %}"
	if got := render(t, src, map[string]any{"n": 2}); got != "many" {
		t.Fatalf("got %q", got)
	}
	if got := render(t, src, map[string]any{"n": 1}); got != "one" {
		t.Fatalf("got %q", got)
	}
}

func TestForLoop(t *testing.T) {
	src := "{% for x in items %}{{ loop.index }}:{{ x }} {% end %}"
	got := render(t, src, map[string]any{"items": []any{"a", "b"}})
	if got != "1:a 2:b " {
		t.Fatalf("got %q", got)
	}
}

func TestFilters(t *testing.T) {
	got := render(t, `{{ name | upper }} {{ items | join(", ") }} {{ missing | default("n/a") }}`,
		map[string]any{"name": "ada", "items": []any{1, 2, 3}})
	if got != "ADA 1, 2, 3 n/a" {
		t.Fatalf("got %q", got)
	}
}

func TestTrimLeft(t *testing.T) {
	got := render(t, "a   {{- 1 }}", nil)
	if got != "a1" {
		t.Fatalf("got %q", got)
	}
}

func TestSyntaxError(t *testing.T) {
	if _, err := stencil.Parse("{{ x "); err == nil {
		t.Fatal("expected error")
	}
}
