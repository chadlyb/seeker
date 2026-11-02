package main

import (
	"bufio"
	"flag"
	"fmt"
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

func main() {
	min := flag.Int("min", 1, "minimum total lines")
	top := flag.Int("top", 0, "maximum lines to print")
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
	var nfiles int
	var nlines int
	var nmalformed int

	err = filepath.Walk(dir, func(path string, info os.FileInfo, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if info.IsDir() {
			return nil
		}
		if !info.Mode().IsRegular() || !strings.HasSuffix(info.Name(), ".log") {
			return nil
		}

		nfiles++

		f, err := os.Open(path)
		if err != nil {
			fmt.Fprintf(os.Stderr, "logtally: %s: %v\n", path, err)
			return err
		}
		defer f.Close()

		scanner := bufio.NewScanner(f)
		// Allow long lines up to a reasonable large size.
		scanner.Buffer(make([]byte, 64*1024), 1024*1024)
		for scanner.Scan() {
			line := scanner.Text()
			line = strings.TrimSuffix(line, "\r")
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
			if comp == "" || !validComponent(comp) {
				nmalformed++
				continue
			}

			st := stats[comp]
			if st == nil {
				st = &componentStats{}
				stats[comp] = st
			}
			st.total++
			if level == "ERROR" {
				st.errors++
			} else if level == "WARN" {
				st.warns++
			}
		}

		if err := scanner.Err(); err != nil {
			fmt.Fprintf(os.Stderr, "logtally: %s: %v\n", path, err)
			return err
		}
		return nil
	})

	if err != nil {
		os.Exit(1)
	}

	type row struct {
		name string
		componentStats
	}
	rows := make([]row, 0, len(stats))
	for name, st := range stats {
		if st.total >= *min {
			rows = append(rows, row{name: name, componentStats: *st})
		}
	}

	sort.Slice(rows, func(i, j int) bool {
		if rows[i].total != rows[j].total {
			return rows[i].total > rows[j].total
		}
		return rows[i].name < rows[j].name
	})

	if *top > 0 && len(rows) > *top {
		rows = rows[:*top]
	}

	for _, r := range rows {
		fmt.Printf("%s\t%d\t%d\t%d\n", r.name, r.total, r.errors, r.warns)
	}
	fmt.Printf("files=%d lines=%d malformed=%d\n", nfiles, nlines, nmalformed)
}

func validComponent(s string) bool {
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-' {
			continue
		}
		return false
	}
	return len(s) > 0
}
