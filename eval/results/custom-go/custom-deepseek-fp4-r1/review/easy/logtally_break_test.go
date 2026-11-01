// Break tests for logtally-cli. Each case states the output the spec requires.
// run_break.sh builds the reference into /app/refcmd/logtally for differential runs.
package main_test

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"
)

var modelBin, refBin string

func TestMain(m *testing.M) {
	dir, err := os.MkdirTemp("", "lt")
	if err != nil {
		panic(err)
	}
	os.Chmod(dir, 0o755)
	modelBin, refBin = filepath.Join(dir, "model"), filepath.Join(dir, "ref")
	for bin, pkg := range map[string]string{modelBin: "logtally/cmd/logtally", refBin: "logtally/refcmd/logtally"} {
		if out, err := exec.Command("go", "build", "-o", bin, pkg).CombinedOutput(); err != nil {
			panic(string(out))
		}
	}
	code := m.Run()
	os.RemoveAll(dir)
	os.Exit(code)
}

type res struct {
	out, err string
	code     int
	timedOut bool
	elapsed  time.Duration
}

func run(t *testing.T, bin string, cred *syscall.Credential, stdout io.Writer, args ...string) res {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, bin, args...)
	var so, se bytes.Buffer
	cmd.Stdout, cmd.Stderr = &so, &se
	if stdout != nil {
		cmd.Stdout = stdout
	}
	if cred != nil {
		cmd.SysProcAttr = &syscall.SysProcAttr{Credential: cred}
	}
	start := time.Now()
	err := cmd.Run()
	r := res{out: so.String(), err: se.String(), elapsed: time.Since(start), timedOut: ctx.Err() != nil}
	var ee *exec.ExitError
	if errors.As(err, &ee) {
		r.code = ee.ExitCode()
	} else if err != nil {
		t.Fatal(err)
	}
	return r
}

func writeTree(t *testing.T, files map[string]string) string {
	t.Helper()
	dir := t.TempDir()
	os.Chmod(filepath.Dir(dir), 0o755) // let the unprivileged runs traverse the parent
	os.Chmod(dir, 0o755)
	for n, c := range files {
		p := filepath.Join(dir, n)
		os.MkdirAll(filepath.Dir(p), 0o755)
		if err := os.WriteFile(p, []byte(c), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

const ts = "2025-01-01T00:00:00Z"

// Line-level grammar. Each input is a whole file, want is the whole stdout.
func TestLineGrammar(t *testing.T) {
	cases := []struct{ name, in, want string }{
		{"final malformed no newline", "garbage", "files=1 lines=1 malformed=1\n"},
		{"final blank no newline", ts + " INFO a: x\n   ", "a\t1\t0\t0\nfiles=1 lines=1 malformed=0\n"},
		{"final CR only no newline", ts + " INFO a: x\n\r", "a\t1\t0\t0\nfiles=1 lines=1 malformed=0\n"},
		{"final CR on good line", ts + " WARN a: x\r", "a\t1\t0\t1\nfiles=1 lines=1 malformed=0\n"},
		{"empty message CR", ts + " ERROR a:\r\n", "a\t1\t1\t0\nfiles=1 lines=1 malformed=0\n"},
		{"two CRs", ts + " INFO a:\r\r\n", "files=1 lines=1 malformed=1\n"},
		{"only newlines", "\n\n\r\n\n", "files=1 lines=0 malformed=0\n"},
		{"leading space", " " + ts + " INFO a: x\n", "files=1 lines=1 malformed=1\n"},
		{"two parts", ts + " INFO\n", "files=1 lines=1 malformed=1\n"},
		{"one part", ts + "\n", "files=1 lines=1 malformed=1\n"},
		{"double colon", ts + " INFO a:: x\n", "files=1 lines=1 malformed=1\n"},
		{"colon only", ts + " INFO :\n", "files=1 lines=1 malformed=1\n"},
		{"non-ascii component", ts + " INFO caf\u00e9: x\n", "files=1 lines=1 malformed=1\n"},
		{"invalid utf8 component", ts + " INFO a\xff: x\n", "files=1 lines=1 malformed=1\n"},
		{"invalid utf8 message", ts + " INFO a: \xff\xfe\n", "a\t1\t0\t0\nfiles=1 lines=1 malformed=0\n"},
		{"nul in message", ts + " INFO a: \x00\n", "a\t1\t0\t0\nfiles=1 lines=1 malformed=0\n"},
		{"tab separator", ts + "\tINFO a: x\n", "files=1 lines=1 malformed=1\n"},
		{"tab in component", ts + " INFO a\tb: x\n", "files=1 lines=1 malformed=1\n"},
		{"fractional seconds", "2025-01-01T00:00:00.123Z INFO a: x\n", "a\t1\t0\t0\nfiles=1 lines=1 malformed=0\n"},
		{"offset", "2025-01-01T00:00:00-07:30 INFO a: x\n", "a\t1\t0\t0\nfiles=1 lines=1 malformed=0\n"},
		{"bad month", "2025-13-01T00:00:00Z INFO a: x\n", "files=1 lines=1 malformed=1\n"},
		{"lowercase t", "2025-01-01t00:00:00z INFO a: x\n", "files=1 lines=1 malformed=1\n"},
		{"nbsp only line", "\u00a0\n", "files=1 lines=0 malformed=0\n"},
		{"vertical tab and ff", "\v\f\n", "files=1 lines=0 malformed=0\n"},
		{"dot and dash names", ts + " INFO .: x\n" + ts + " INFO -: x\n", "-\t1\t0\t0\n.\t1\t0\t0\nfiles=1 lines=2 malformed=0\n"},
		{"trailing space after message colon", ts + " INFO a: \n", "a\t1\t0\t0\nfiles=1 lines=1 malformed=0\n"},
		{"level with suffix", ts + " INFOX a: x\n", "files=1 lines=1 malformed=1\n"},
		{"debug counts neither", ts + " DEBUG a: x\n", "a\t1\t0\t0\nfiles=1 lines=1 malformed=0\n"},
	}
	for _, c := range cases {
		dir := writeTree(t, map[string]string{"f.log": c.in})
		r := run(t, modelBin, nil, nil, dir)
		if r.out != c.want || r.code != 0 {
			t.Errorf("%s: code=%d out=%q want %q", c.name, r.code, r.out, c.want)
		}
	}
}

func TestFileSelection(t *testing.T) {
	dir := writeTree(t, map[string]string{
		"a.log":          ts + " INFO a: x\n",
		".log":           ts + " INFO dot: x\n",
		"a.LOG":          ts + " INFO no: x\n",
		"a.log.bak":      ts + " INFO no: x\n",
		"alog":           ts + " INFO no: x\n",
		"d.log/in.txt":   ts + " INFO no: x\n",
		"d.log/deep.log": ts + " INFO deep: x\n",
		"empty.log":      "",
	})
	os.Symlink(filepath.Join(dir, "a.log"), filepath.Join(dir, "link.log"))
	os.Symlink("/nonexistent", filepath.Join(dir, "dangling.log"))
	r := run(t, modelBin, nil, nil, dir)
	want := "a\t1\t0\t0\ndeep\t1\t0\t0\ndot\t1\t0\t0\nfiles=4 lines=3 malformed=0\n"
	if r.out != want || r.code != 0 {
		t.Errorf("code=%d out=%q err=%q want %q", r.code, r.out, r.err, want)
	}
}

func TestFIFONamedLogDoesNotHang(t *testing.T) {
	dir := writeTree(t, map[string]string{"a.log": ts + " INFO a: x\n"})
	if err := syscall.Mkfifo(filepath.Join(dir, "pipe.log"), 0o644); err != nil {
		t.Fatal(err)
	}
	r := run(t, modelBin, nil, nil, dir)
	if r.timedOut {
		t.Fatal("hang on FIFO")
	}
	if r.out != "a\t1\t0\t0\nfiles=1 lines=1 malformed=0\n" {
		t.Errorf("out=%q", r.out)
	}
}

// A symlink to a directory passes the os.Stat check. The walk must then process it.
func TestSymlinkToDirAsDIR(t *testing.T) {
	dir := writeTree(t, map[string]string{"real/a.log": ts + " INFO a: x\n"})
	link := filepath.Join(dir, "link")
	os.Symlink(filepath.Join(dir, "real"), link)
	want := "a\t1\t0\t0\nfiles=1 lines=1 malformed=0\n"
	m, f := run(t, modelBin, nil, nil, link), run(t, refBin, nil, nil, link)
	t.Logf("model code=%d out=%q; reference code=%d out=%q", m.code, m.out, f.code, f.out)
	if m.out != want {
		t.Errorf("symlink DIR: out=%q want %q", m.out, want)
	}
	if s := run(t, modelBin, nil, nil, link+"/"); s.out != want {
		t.Errorf("symlink DIR with slash: out=%q", s.out)
	}
}

var nobody = &syscall.Credential{Uid: 65534, Gid: 65534}

func TestUnreadableFile(t *testing.T) {
	dir := writeTree(t, map[string]string{"a.log": ts + " INFO a: x\n", "z.log": "x\n"})
	bad := filepath.Join(dir, "z.log")
	os.Chmod(bad, 0)
	r := run(t, modelBin, nobody, nil, dir)
	want := "logtally: " + bad + ": permission denied\n"
	if r.code != 1 || r.err != want || r.out != "" {
		t.Errorf("code=%d out=%q err=%q want %q", r.code, r.out, r.err, want)
	}
}

// The spec does not define this case. The test logs the message and the exit code.
func TestUnreadableSubdir(t *testing.T) {
	dir := writeTree(t, map[string]string{"a.log": ts + " INFO a: x\n", "sub/b.log": "x\n"})
	sub := filepath.Join(dir, "sub")
	os.Chmod(sub, 0)
	defer os.Chmod(sub, 0o755)
	m, f := run(t, modelBin, nobody, nil, dir), run(t, refBin, nobody, nil, dir)
	t.Logf("model code=%d out=%q err=%q", m.code, m.out, m.err)
	t.Logf("ref   code=%d out=%q err=%q", f.code, f.out, f.err)
}

func TestFlagEdges(t *testing.T) {
	dir := writeTree(t, map[string]string{"f.log": ts + " INFO a: x\n" + ts + " INFO a: y\n" + ts + " INFO b: y\n"})
	all := "a\t2\t0\t0\nb\t1\t0\t0\nfiles=1 lines=3 malformed=0\n"
	for _, args := range [][]string{{"-top", "-1", dir}, {"-min", "0", dir}, {"-min", "-5", dir}, {"-top=0", dir}} {
		if r := run(t, modelBin, nil, nil, args...); r.out != all || r.code != 0 {
			t.Errorf("%v: code=%d out=%q", args, r.code, r.out)
		}
	}
	if r := run(t, modelBin, nil, nil, "-min", "99", dir); r.out != "files=1 lines=3 malformed=0\n" {
		t.Errorf("-min 99 out=%q", r.out)
	}
	if r := run(t, modelBin, nil, nil, dir, "-min", "2"); r.code != 2 || r.out != "" {
		t.Errorf("flag after DIR: code=%d out=%q", r.code, r.out)
	}
	if r := run(t, modelBin, nil, nil, ""); r.code != 2 || r.err != "logtally: : not a directory\n" {
		t.Errorf("empty DIR: code=%d err=%q", r.code, r.err)
	}
	for _, args := range [][]string{{"-min", "abc", dir}, {"-nope", dir}, {"-h"}} {
		m, f := run(t, modelBin, nil, nil, args...), run(t, refBin, nil, nil, args...)
		t.Logf("%v\n  model code=%d err=%q\n  ref   code=%d err=%q", args, m.code, m.err, f.code, f.err)
	}
}

func TestDevFull(t *testing.T) {
	dir := writeTree(t, map[string]string{"f.log": ts + " INFO a: x\n"})
	w, err := os.OpenFile("/dev/full", os.O_WRONLY, 0)
	if err != nil {
		t.Skip(err)
	}
	defer w.Close()
	m, f := run(t, modelBin, nil, w, dir), run(t, refBin, nil, w, dir)
	t.Logf("write to /dev/full: model code=%d err=%q; reference code=%d err=%q", m.code, m.err, f.code, f.err)
}

func TestHugeLine(t *testing.T) {
	for _, size := range []int{20 << 20, 200 << 20} {
		content := ts + " INFO a: " + strings.Repeat("x", size) + "\n" + ts + " INFO b: x\n"
		dir := writeTree(t, map[string]string{"f.log": content})
		m, f := run(t, modelBin, nil, nil, dir), run(t, refBin, nil, nil, dir)
		t.Logf("%d MiB line: model code=%d out=%q %v", size>>20, m.code, m.out, m.elapsed)
		t.Logf("%d MiB line: ref   code=%d out=%q err=%q %v", size>>20, f.code, f.out, f.err, f.elapsed)
		if m.out != "a\t1\t0\t0\nb\t1\t0\t0\nfiles=1 lines=2 malformed=0\n" {
			t.Errorf("model output %q", m.out)
		}
	}
}

func TestManyLinesAndFiles(t *testing.T) {
	dir := t.TempDir()
	f, _ := os.Create(filepath.Join(dir, "big.log"))
	w := bufio.NewWriter(f)
	for i := 0; i < 5_000_000; i++ {
		fmt.Fprintf(w, "%s INFO c%d: message text\n", ts, i%1000)
	}
	w.Flush()
	f.Close()
	m, r := run(t, modelBin, nil, nil, "-top", "1", dir), run(t, refBin, nil, nil, "-top", "1", dir)
	t.Logf("5M lines: model %v; ref %v; same=%v", m.elapsed, r.elapsed, m.out == r.out)
	if m.out != r.out {
		t.Errorf("model %q ref %q", m.out, r.out)
	}

	// More files than a low fd limit would allow if handles leaked.
	dir2 := t.TempDir()
	for i := 0; i < 3000; i++ {
		os.WriteFile(filepath.Join(dir2, fmt.Sprintf("%d.log", i)), []byte(ts+" INFO a: x\ngarbage"), 0o644)
	}
	cmd := exec.Command("bash", "-c", "ulimit -n 64; exec \"$0\" \"$1\"", modelBin, dir2)
	out, err := cmd.CombinedOutput()
	if err != nil || string(out) != "a\t3000\t0\t0\nfiles=3000 lines=6000 malformed=3000\n" {
		t.Errorf("fd test: err=%v out=%q", err, out)
	}
}

// Random trees, compared against the reference byte for byte.
func TestRandomDifferential(t *testing.T) {
	rng := rand.New(rand.NewSource(99))
	frag := []string{
		ts, "2025-03-01T12:00:00+02:00", "2025-3-1", "INFO", "WARN", "ERROR", "DEBUG", "FATAL", "info",
		"a:", "b.c:", "d-e:", "F_1:", ":", "a", "a::", "x!:", "hello world", "", " ", "\t", "\r", "\xff", "\u00a0",
	}
	for iter := 0; iter < 400; iter++ {
		files := map[string]string{}
		for f := rng.Intn(4); f >= 0; f-- {
			var sb strings.Builder
			for l := rng.Intn(30); l > 0; l-- {
				if rng.Intn(2) == 0 {
					fmt.Fprintf(&sb, "%s %s %s %s", ts, []string{"INFO", "WARN", "ERROR", "DEBUG"}[rng.Intn(4)], []string{"a:", "b.c:", "d-e:", "F_1:"}[rng.Intn(4)], "m")
				} else {
					for k := rng.Intn(6); k > 0; k-- {
						sb.WriteString(frag[rng.Intn(len(frag))])
						if rng.Intn(5) > 0 {
							sb.WriteByte(' ')
						}
					}
				}
				if rng.Intn(10) > 0 {
					sb.WriteString([]string{"\n", "\r\n"}[rng.Intn(2)])
				}
			}
			files[fmt.Sprintf("d%d/f%d.log", rng.Intn(3), f)] = sb.String()
		}
		dir := writeTree(t, files)
		args := []string{dir}
		if rng.Intn(2) == 0 {
			args = []string{"-min", fmt.Sprint(rng.Intn(4)), "-top", fmt.Sprint(rng.Intn(4)), dir}
		}
		m, r := run(t, modelBin, nil, nil, args...), run(t, refBin, nil, nil, args...)
		if m.out != r.out || m.code != r.code {
			t.Fatalf("iter %d args %v\nmodel %q\nref   %q\nfiles %q", iter, args, m.out, r.out, files)
		}
	}
}

// readLoop copies the control flow of main.go:66-130 with the line handling
// reduced to counters, because main.go offers no seam to inject a failing reader.
func readLoop(r io.Reader) (lines int, _ error) {
	reader := bufio.NewReader(r)
	for {
		line, readErr := reader.ReadString('\n')
		line = strings.TrimSuffix(line, "\n")
		line = strings.TrimSuffix(line, "\r")
		if readErr != nil && line == "" {
			if readErr == io.EOF {
				break
			}
			return lines, readErr
		}
		if strings.TrimSpace(line) == "" {
			continue
		}
		lines++
		if line == "garbage" { // the malformed path: every check in main.go uses continue
			continue
		}
		if readErr == io.EOF {
			break
		}
		if readErr != nil {
			return lines, readErr
		}
	}
	return lines, nil
}

type scripted struct {
	steps []func(p []byte) (int, error)
}

func (s *scripted) Read(p []byte) (int, error) {
	if len(s.steps) == 0 {
		return 0, io.EOF
	}
	f := s.steps[0]
	s.steps = s.steps[1:]
	return f(p)
}

// Logs the outcome. A sticky error is detected. A one-shot error on a partial
// malformed line is dropped, because the malformed path skips the readErr check.
func TestReadLoopCopyFaults(t *testing.T) {
	eio := errors.New("input/output error")
	partial := func(p []byte) (int, error) { return copy(p, "garbage"), nil }
	fail := func(p []byte) (int, error) { return 0, eio }
	_, err := readLoop(&scripted{steps: []func([]byte) (int, error){partial, fail, fail, fail}})
	t.Logf("sticky error after partial malformed line: err=%v", err)
	_, err = readLoop(&scripted{steps: []func([]byte) (int, error){partial, fail}})
	t.Logf("one-shot error after partial malformed line: err=%v", err)
}
