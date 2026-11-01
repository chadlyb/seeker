// Deep nesting probe for rowql.Run. Usage: deep N. Copied to /app/cmd/deep in a
// throwaway container. Builds a query with N nested parentheses.
package main

import (
	"fmt"
	"os"
	"strconv"
	"strings"

	"rowql"
)

func main() {
	n, err := strconv.Atoi(os.Args[1])
	if err != nil {
		fmt.Println(err)
		os.Exit(3)
	}
	q := "from t | where " + strings.Repeat("(", n) + "true" + strings.Repeat(")", n)
	res, err := rowql.Run(q, map[string]*rowql.Table{"t": {Columns: []string{"a"}, Rows: [][]string{{"1"}}}})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Println("ok rows:", len(res.Rows))
}
