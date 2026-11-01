package main

import (
	"bytes"
	"encoding/csv"
	"flag"
	"fmt"
	"os"
	"path/filepath"

	"rowql"
)

func main() {
	dataDir := flag.String("d", "/app/data", "directory containing CSV files")
	flag.Parse()

	args := flag.Args()
	if len(args) != 1 {
		fmt.Fprintln(os.Stderr, "usage: rowql [-d DIR] QUERY")
		os.Exit(2)
	}

	query := args[0]

	tables, err := loadTables(*dataDir)
	if err != nil {
		fmt.Fprintf(os.Stderr, "rowql: %v\n", err)
		os.Exit(1)
	}

	result, err := rowql.Run(query, tables)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}

	w := csv.NewWriter(os.Stdout)
	if len(result.Columns) == 0 {
		w.Write([]string{})
	} else {
		w.Write(result.Columns)
		for _, row := range result.Rows {
			w.Write(row)
		}
	}
	w.Flush()
	if err := w.Error(); err != nil {
		os.Exit(1)
	}
}

func loadTables(dir string) (map[string]*rowql.Table, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", dir, err)
	}

	tables := map[string]*rowql.Table{}

	for _, entry := range entries {
		if !entry.Type().IsRegular() {
			continue
		}
		name := entry.Name()
		if filepath.Ext(name) != ".csv" {
			continue
		}
		path := filepath.Join(dir, name)
		data, err := os.ReadFile(path)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", path, err)
		}
		tbl, err := parseCSVFile(data)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", path, err)
		}
		tblName := name[:len(name)-len(".csv")]
		tables[tblName] = tbl
	}

	return tables, nil
}

func parseCSVFile(data []byte) (*rowql.Table, error) {
	r := csv.NewReader(bytes.NewReader(data))
	records, err := r.ReadAll()
	if err != nil {
		return nil, err
	}

	if len(records) == 0 {
		return &rowql.Table{Columns: []string{}, Rows: [][]string{}}, nil
	}

	columns := records[0]
	rows := make([][]string, 0, len(records)-1)
	for _, rec := range records[1:] {
		rows = append(rows, rec)
	}

	return &rowql.Table{Columns: columns, Rows: rows}, nil
}
