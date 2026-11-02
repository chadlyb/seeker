// Prints function lengths and identifiers declared but never referenced elsewhere.
package main

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"sort"
)

func main() {
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, os.Args[1], nil, parser.ParseComments)
	if err != nil {
		panic(err)
	}
	type fl struct {
		n    string
		l, s int
	}
	var fs []fl
	uses := map[string]int{}
	ast.Inspect(f, func(n ast.Node) bool {
		if id, ok := n.(*ast.Ident); ok {
			uses[id.Name]++
		}
		return true
	})
	docs := 0
	for _, d := range f.Decls {
		if fd, ok := d.(*ast.FuncDecl); ok {
			s := fset.Position(fd.Pos()).Line
			fs = append(fs, fl{fd.Name.Name, fset.Position(fd.End()).Line - s + 1, s})
			if fd.Doc != nil {
				docs++
			}
		}
	}
	sort.Slice(fs, func(i, j int) bool { return fs[i].l > fs[j].l })
	fmt.Printf("%d funcs, %d with doc comment\n", len(fs), docs)
	for _, x := range fs[:10] {
		fmt.Printf("%4d lines  %s (line %d)\n", x.l, x.n, x.s)
	}
	fmt.Println("funcs whose name appears exactly once in the file:")
	for _, x := range fs {
		if uses[x.n] == 1 && x.n != "Run" {
			fmt.Println("  ", x.n, "line", x.s)
		}
	}
}
