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
	dir := flag.String("d", "/app/data", "directory containing CSV files")
	flag.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: rowql [-d DIR] QUERY")
	}
	flag.Parse()
	args := flag.Args()
	if len(args) != 1 {
		fmt.Fprintln(os.Stderr, "usage: rowql [-d DIR] QUERY")
		os.Exit(2)
	}
	tables, err := loadTables(*dir)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	res, err := rowql.Run(args[0], tables)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	w := csv.NewWriter(os.Stdout)
	if err := w.Write(res.Columns); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	for _, r := range res.Rows {
		if err := w.Write(r); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
	}
	w.Flush()
	if err := w.Error(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func loadTables(dir string) (map[string]*rowql.Table, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, fmt.Errorf("rowql: %s: %w", dir, err)
	}
	tables := make(map[string]*rowql.Table)
	for _, ent := range entries {
		if ent.IsDir() || !strings.HasSuffix(ent.Name(), ".csv") {
			continue
		}
		path := filepath.Join(dir, ent.Name())
		info, err := ent.Info()
		if err != nil || !info.Mode().IsRegular() {
			continue
		}
		f, err := os.Open(path)
		if err != nil {
			return nil, fmt.Errorf("rowql: %s: %w", path, err)
		}
		r := csv.NewReader(f)
		records, err := r.ReadAll()
		f.Close()
		if err != nil {
			return nil, fmt.Errorf("rowql: %s: %w", path, err)
		}
		t := &rowql.Table{Columns: []string{}, Rows: [][]string{}}
		if len(records) > 0 {
			t.Columns = records[0]
			t.Rows = records[1:]
		}
		tables[strings.TrimSuffix(ent.Name(), ".csv")] = t
	}
	return tables, nil
}
