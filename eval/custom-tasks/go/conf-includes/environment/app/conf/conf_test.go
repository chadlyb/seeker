package conf_test

import (
	"reflect"
	"strings"
	"testing"

	"conf/conf"
)

func parse(t *testing.T, src string) map[string]string {
	t.Helper()
	m, err := conf.Parse(strings.NewReader(src))
	if err != nil {
		t.Fatalf("Parse error: %v", err)
	}
	return m
}

func TestBasic(t *testing.T) {
	m := parse(t, "# comment\nname = demo\n\nport=8080\n")
	want := map[string]string{"name": "demo", "port": "8080"}
	if !reflect.DeepEqual(m, want) {
		t.Fatalf("got %v, want %v", m, want)
	}
}

func TestSections(t *testing.T) {
	m := parse(t, "top = 1\n[db]\nhost = localhost\n[web]\nhost = 0.0.0.0\n")
	want := map[string]string{"top": "1", "db.host": "localhost", "web.host": "0.0.0.0"}
	if !reflect.DeepEqual(m, want) {
		t.Fatalf("got %v, want %v", m, want)
	}
}

func TestQuoted(t *testing.T) {
	m := parse(t, `msg = "hello \"world\"\n"`)
	if m["msg"] != "hello \"world\"\n" {
		t.Fatalf("got %q", m["msg"])
	}
}

func TestDuplicateLastWins(t *testing.T) {
	m := parse(t, "a = 1\na = 2\n")
	if m["a"] != "2" {
		t.Fatalf("got %q", m["a"])
	}
}

func TestErrors(t *testing.T) {
	if _, err := conf.Parse(strings.NewReader("[a b]\n")); err == nil || err.Error() != "conf: line 1: bad section header" {
		t.Fatalf("got %v", err)
	}
	if _, err := conf.Parse(strings.NewReader("x\nnovalue\n")); err == nil || err.Error() != "conf: line 1: expected key = value" {
		t.Fatalf("got %v", err)
	}
}
