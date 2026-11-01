package main

import (
	"encoding/csv"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"rowql"
)

func main() {
	dir := "/app/data"
	flag.StringVar(&dir, "d", dir, "data directory")
	flag.Parse()
	args := flag.Args()
	if len(args) != 1 {
		fmt.Fprintln(os.Stderr, "usage: rowql [-d DIR] QUERY")
		os.Exit(2)
	}
	tables, err := loadTables(dir)
	if err != nil {
		fmt.Fprintln(os.Stderr, "rowql:", err)
		os.Exit(1)
	}
	res, err := rowql.Run(args[0], tables)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	w := csv.NewWriter(os.Stdout)
	_ = w.Write(res.Columns)
	for _, r := range res.Rows {
		_ = w.Write(r)
	}
	w.Flush()
	if err := w.Error(); err != nil {
		fmt.Fprintln(os.Stderr, "rowql:", err)
		os.Exit(1)
	}
}

func loadTables(dir string) (map[string]*rowql.Table, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", dir, err)
	}
	tables := map[string]*rowql.Table{}
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		name := e.Name()
		if !strings.HasSuffix(name, ".csv") {
			continue
		}
		path := filepath.Join(dir, name)
		info, err := os.Stat(path)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", path, err)
		}
		if !info.Mode().IsRegular() {
			continue
		}
		f, err := os.Open(path)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", path, err)
		}
		r := csv.NewReader(f)
		records, err := r.ReadAll()
		f.Close()
		if err != nil {
			return nil, fmt.Errorf("%s: %w", path, err)
		}
		t := &rowql.Table{}
		if len(records) > 0 {
			t.Columns = records[0]
			t.Rows = records[1:]
		}
		tables[strings.TrimSuffix(name, ".csv")] = t
	}
	return tables, nil
}
