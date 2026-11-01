package main

import (
	"bufio"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

type componentStats struct {
	total  int
	errors int
	warns  int
}

func pathErr(err error) error {
	if pe, ok := err.(*os.PathError); ok {
		return pe.Err
	}
	return err
}

func main() {
	min := flag.Int("min", 1, "minimum total lines per component")
	top := flag.Int("top", 0, "maximum number of component lines to print")
	flag.Parse()

	if flag.NArg() != 1 {
		fmt.Fprintln(os.Stderr, "usage: logtally [-min N] [-top K] DIR")
		os.Exit(2)
	}

	dir := flag.Arg(0)
	info, err := os.Stat(dir)
	if err != nil || !info.IsDir() {
		fmt.Fprintf(os.Stderr, "logtally: %s: not a directory\n", dir)
		os.Exit(2)
	}

	stats := make(map[string]*componentStats)
	nfiles := 0
	nlines := 0
	nmalformed := 0

	err = filepath.Walk(dir, func(path string, info os.FileInfo, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if info.IsDir() {
			return nil
		}
		if !info.Mode().IsRegular() || !strings.HasSuffix(path, ".log") {
			return nil
		}

		nfiles++
		f, err := os.Open(path)
		if err != nil {
			return fmt.Errorf("%s: %v", path, pathErr(err))
		}
		reader := bufio.NewReader(f)
		for {
			line, readErr := reader.ReadString('\n')
			line = strings.TrimSuffix(line, "\n")
			line = strings.TrimSuffix(line, "\r")
			if readErr != nil && line == "" {
				if readErr == io.EOF {
					break
				}
				f.Close()
				return fmt.Errorf("%s: %v", path, pathErr(readErr))
			}
			if strings.TrimSpace(line) == "" {
				continue
			}
			nlines++

			parts := strings.SplitN(line, " ", 4)
			if len(parts) < 3 {
				nmalformed++
				continue
			}

			if _, err := time.Parse(time.RFC3339, parts[0]); err != nil {
				nmalformed++
				continue
			}

			level := parts[1]
			if level != "DEBUG" && level != "INFO" && level != "WARN" && level != "ERROR" {
				nmalformed++
				continue
			}

			compPart := parts[2]
			if !strings.HasSuffix(compPart, ":") {
				nmalformed++
				continue
			}
			comp := strings.TrimSuffix(compPart, ":")
			if !validComponent(comp) {
				nmalformed++
				continue
			}

			cs := stats[comp]
			if cs == nil {
				cs = &componentStats{}
				stats[comp] = cs
			}
			cs.total++
			if level == "ERROR" {
				cs.errors++
			}
			if level == "WARN" {
				cs.warns++
			}
			if readErr == io.EOF {
				break
			}
			if readErr != nil {
				f.Close()
				return fmt.Errorf("%s: %v", path, pathErr(readErr))
			}
		}
		f.Close()
		return nil
	})

	if err != nil {
		fmt.Fprintf(os.Stderr, "logtally: %v\n", err)
		os.Exit(1)
	}

	type row struct {
		component string
		stats     componentStats
	}
	rows := make([]row, 0, len(stats))
	for comp, cs := range stats {
		if cs.total >= *min {
			rows = append(rows, row{component: comp, stats: *cs})
		}
	}

	sort.Slice(rows, func(i, j int) bool {
		if rows[i].stats.total != rows[j].stats.total {
			return rows[i].stats.total > rows[j].stats.total
		}
		return rows[i].component < rows[j].component
	})

	if *top > 0 && len(rows) > *top {
		rows = rows[:*top]
	}

	for _, r := range rows {
		fmt.Printf("%s\t%d\t%d\t%d\n", r.component, r.stats.total, r.stats.errors, r.stats.warns)
	}
	fmt.Printf("files=%d lines=%d malformed=%d\n", nfiles, nlines, nmalformed)
}

func validComponent(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '_' || r == '.' || r == '-' {
			continue
		}
		return false
	}
	return true
}
