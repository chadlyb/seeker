package rowql

import (
	"encoding/binary"
	"bytes"
	"fmt"
	"math"
	"sort"
	"strings"
)

func executeStages(stages []Stage, tables map[string]*Table) (*Table, error) {
	var wt *workTable

	for i, stage := range stages {
		switch s := stage.(type) {
		case *FromStage:
			if i != 0 {
				return nil, fmt.Errorf("%w: from cannot appear again", ErrSyntax)
			}
			tbl, ok := tables[s.TableName]
			if !ok {
				return nil, fmt.Errorf("%w: %q", ErrUnknownTable, s.TableName)
			}
			wt = &workTable{
				Columns: make([]string, len(tbl.Columns)),
				Rows:    make([][]Value, len(tbl.Rows)),
			}
			copy(wt.Columns, tbl.Columns)
			for r, row := range tbl.Rows {
				wr := make([]Value, len(row))
				for c, cell := range row {
					wr[c] = parseCSVCell(cell)
				}
				wt.Rows[r] = wr
			}
			if wt.Columns == nil {
				wt.Columns = []string{}
			}
			if wt.Rows == nil {
				wt.Rows = [][]Value{}
			}

		case *WhereStage:
			if err := checkExprCols(s.Expr, wt.Columns); err != nil {
				return nil, err
			}
			var newRows [][]Value
			for _, row := range wt.Rows {
				v, err := evalExpr(s.Expr, row, wt.Columns)
				if err != nil {
					return nil, err
				}
				if v.Kind != VKBool && v.Kind != VKNull {
					return nil, ErrType
				}
				if v.Kind == VKBool && v.B {
					newRows = append(newRows, row)
				}
			}
			wt.Rows = newRows
			if wt.Rows == nil {
				wt.Rows = [][]Value{}
			}

		case *KeepStage:
			for _, col := range s.Columns {
				if !hasCol(wt.Columns, col) {
					return nil, fmt.Errorf("%w: %q", ErrUnknownColumn, col)
				}
			}
			var newRows [][]Value
			for _, row := range wt.Rows {
				var nr []Value
				for _, col := range s.Columns {
					idx := findCol(wt.Columns, col)
					nr = append(nr, row[idx])
				}
				newRows = append(newRows, nr)
			}
			wt.Columns = make([]string, len(s.Columns))
			copy(wt.Columns, s.Columns)
			wt.Rows = newRows

		case *DropStage:
			dropSet := map[string]bool{}
			for _, col := range s.Columns {
				if !hasCol(wt.Columns, col) {
					return nil, fmt.Errorf("%w: %q", ErrUnknownColumn, col)
				}
				dropSet[col] = true
			}
			var newCols []string
			var keepIdx []int
			for i, col := range wt.Columns {
				if !dropSet[col] {
					newCols = append(newCols, col)
					keepIdx = append(keepIdx, i)
				}
			}
			var newRows [][]Value
			for _, row := range wt.Rows {
				var nr []Value
				for _, idx := range keepIdx {
					nr = append(nr, row[idx])
				}
				newRows = append(newRows, nr)
			}
			wt.Columns = newCols
			wt.Rows = newRows

		case *DeriveStage:
			for _, item := range s.Items {
				if err := checkExprCols(item.Expr, wt.Columns); err != nil {
					return nil, err
				}
				vals := make([]Value, len(wt.Rows))
				for i, row := range wt.Rows {
					v, err := evalExpr(item.Expr, row, wt.Columns)
					if err != nil {
						return nil, err
					}
					vals[i] = v
				}
				if idx := findCol(wt.Columns, item.Name); idx >= 0 {
					for i, row := range wt.Rows {
						row[idx] = vals[i]
					}
				} else {
					wt.Columns = append(wt.Columns, item.Name)
					for i := range wt.Rows {
						wt.Rows[i] = append(wt.Rows[i], vals[i])
					}
				}
			}

		case *SortStage:
			for _, key := range s.Keys {
				if !hasCol(wt.Columns, key.Column) {
					return nil, fmt.Errorf("%w: %q", ErrUnknownColumn, key.Column)
				}
			}
			idx := make([]int, len(wt.Rows))
			for i := range idx {
				idx[i] = i
			}
			keyIdxes := make([]int, len(s.Keys))
			for i, key := range s.Keys {
				keyIdxes[i] = findCol(wt.Columns, key.Column)
			}
			sort.SliceStable(idx, func(a, b int) bool {
				for k := range s.Keys {
					va := wt.Rows[idx[a]][keyIdxes[k]]
					vb := wt.Rows[idx[b]][keyIdxes[k]]
					cmp := compareValues(va, vb)
					if cmp == 0 {
						continue
					}
					if s.Keys[k].Desc {
						return cmp > 0
					}
					return cmp < 0
				}
				return false
			})
			newRows := make([][]Value, len(wt.Rows))
			for i, r := range idx {
				newRows[i] = wt.Rows[r]
			}
			wt.Rows = newRows

		case *TakeStage:
			if s.N < len(wt.Rows) {
				wt.Rows = wt.Rows[:s.N]
			}

		case *SkipStage:
			if s.N < len(wt.Rows) {
				wt.Rows = wt.Rows[s.N:]
			} else {
				wt.Rows = [][]Value{}
			}

		case *GroupStage:
			for _, col := range s.GroupCols {
				if !hasCol(wt.Columns, col) {
					return nil, fmt.Errorf("%w: %q", ErrUnknownColumn, col)
				}
			}
			for _, agg := range s.Aggs {
				if agg.Expr != nil {
					if err := checkExprCols(agg.Expr, wt.Columns); err != nil {
						return nil, err
					}
				}
			}
			result, err := evalGroup(s, wt)
			if err != nil {
				return nil, err
			}
			wt = result

		default:
			return nil, fmt.Errorf("%w: unknown stage type", ErrSyntax)
		}
	}

	result := &Table{
		Columns: make([]string, len(wt.Columns)),
		Rows:    make([][]string, len(wt.Rows)),
	}
	copy(result.Columns, wt.Columns)
	for r, row := range wt.Rows {
		result.Rows[r] = make([]string, len(row))
		for c, v := range row {
			result.Rows[r][c] = v.Format()
		}
	}
	if result.Columns == nil {
		result.Columns = []string{}
	}
	if result.Rows == nil {
		result.Rows = [][]string{}
	}
	return result, nil
}

func checkExprCols(expr Expr, cols []string) error {
	switch e := expr.(type) {
	case *ColRef:
		if !hasCol(cols, e.Name) {
			return fmt.Errorf("%w: %q", ErrUnknownColumn, e.Name)
		}
	case *OrExpr:
		if err := checkExprCols(e.Left, cols); err != nil {
			return err
		}
		return checkExprCols(e.Right, cols)
	case *AndExpr:
		if err := checkExprCols(e.Left, cols); err != nil {
			return err
		}
		return checkExprCols(e.Right, cols)
	case *NotExpr:
		return checkExprCols(e.Operand, cols)
	case *CompareExpr:
		if err := checkExprCols(e.Left, cols); err != nil {
			return err
		}
		return checkExprCols(e.Right, cols)
	case *ArithExpr:
		if err := checkExprCols(e.Left, cols); err != nil {
			return err
		}
		return checkExprCols(e.Right, cols)
	case *UnaryMinusExpr:
		return checkExprCols(e.Operand, cols)
	}
	return nil
}

func evalExpr(expr Expr, row []Value, cols []string) (Value, error) {
	switch e := expr.(type) {
	case *NumberLit:
		return NumVal(e.Val), nil
	case *StringLit:
		return TxtVal(e.Val), nil
	case *BoolLit:
		return BoolVal(e.Val), nil
	case *NullLit:
		return NullVal(), nil
	case *ColRef:
		idx := findCol(cols, e.Name)
		if idx < 0 {
			return NullVal(), fmt.Errorf("%w: %q", ErrUnknownColumn, e.Name)
		}
		return row[idx], nil

	case *OrExpr:
		lv, err := evalExpr(e.Left, row, cols)
		if err != nil {
			return NullVal(), err
		}
		rv, err := evalExpr(e.Right, row, cols)
		if err != nil {
			return NullVal(), err
		}
		lb, err := toBool(lv)
		if err != nil {
			return NullVal(), err
		}
		rb, err := toBool(rv)
		if err != nil {
			return NullVal(), err
		}
		return BoolVal(lb || rb), nil

	case *AndExpr:
		lv, err := evalExpr(e.Left, row, cols)
		if err != nil {
			return NullVal(), err
		}
		rv, err := evalExpr(e.Right, row, cols)
		if err != nil {
			return NullVal(), err
		}
		lb, err := toBool(lv)
		if err != nil {
			return NullVal(), err
		}
		rb, err := toBool(rv)
		if err != nil {
			return NullVal(), err
		}
		return BoolVal(lb && rb), nil

	case *NotExpr:
		v, err := evalExpr(e.Operand, row, cols)
		if err != nil {
			return NullVal(), err
		}
		b, err := toBool(v)
		if err != nil {
			return NullVal(), err
		}
		return BoolVal(!b), nil

	case *CompareExpr:
		return evalCompare(e, row, cols)

	case *ArithExpr:
		lv, err := evalExpr(e.Left, row, cols)
		if err != nil {
			return NullVal(), err
		}
		rv, err := evalExpr(e.Right, row, cols)
		if err != nil {
			return NullVal(), err
		}
		return evalArith(e.Op, lv, rv)

	case *UnaryMinusExpr:
		v, err := evalExpr(e.Operand, row, cols)
		if err != nil {
			return NullVal(), err
		}
		if v.Kind == VKNull {
			return NullVal(), nil
		}
		if v.Kind == VKNumber {
			return NumVal(-v.N), nil
		}
		return NullVal(), ErrType
	}
	return NullVal(), fmt.Errorf("%w: unknown expr type", ErrSyntax)
}

func toBool(v Value) (bool, error) {
	if v.Kind == VKNull {
		return false, nil
	}
	if v.Kind == VKBool {
		return v.B, nil
	}
	return false, ErrType
}

func evalCompare(e *CompareExpr, row []Value, cols []string) (Value, error) {
	lv, err := evalExpr(e.Left, row, cols)
	if err != nil {
		return NullVal(), err
	}
	rv, err := evalExpr(e.Right, row, cols)
	if err != nil {
		return NullVal(), err
	}

	if e.Op == "~" {
		if lv.Kind == VKNull || rv.Kind == VKNull {
			return BoolVal(false), nil
		}
		if lv.Kind == VKText && rv.Kind == VKText {
			return BoolVal(strings.Contains(lv.S, rv.S)), nil
		}
		return NullVal(), ErrType
	}

	if lv.Kind == VKNull || rv.Kind == VKNull {
		return BoolVal(false), nil
	}
	if lv.Kind != rv.Kind {
		return NullVal(), ErrType
	}

	cmp := compareValues(lv, rv)
	switch e.Op {
	case "=":
		return BoolVal(cmp == 0), nil
	case "!=":
		return BoolVal(cmp != 0), nil
	case "<":
		return BoolVal(cmp < 0), nil
	case "<=":
		return BoolVal(cmp <= 0), nil
	case ">":
		return BoolVal(cmp > 0), nil
	case ">=":
		return BoolVal(cmp >= 0), nil
	}
	return NullVal(), ErrSyntax
}

func evalArith(op string, lv, rv Value) (Value, error) {
	if lv.Kind == VKNull || rv.Kind == VKNull {
		return NullVal(), nil
	}
	if lv.Kind != VKNumber || rv.Kind != VKNumber {
		return NullVal(), ErrType
	}
	switch op {
	case "+":
		return NumVal(lv.N + rv.N), nil
	case "-":
		return NumVal(lv.N - rv.N), nil
	case "*":
		return NumVal(lv.N * rv.N), nil
	case "/":
		if rv.N == 0 {
			return NullVal(), nil
		}
		return NumVal(lv.N / rv.N), nil
	case "%":
		if rv.N == 0 {
			return NullVal(), nil
		}
		return NumVal(math.Mod(lv.N, rv.N)), nil
	}
	return NullVal(), ErrSyntax
}

func evalGroup(s *GroupStage, wt *workTable) (*workTable, error) {
	gColIdxes := make([]int, len(s.GroupCols))
	for i, col := range s.GroupCols {
		gColIdxes[i] = findCol(wt.Columns, col)
	}

	type groupData struct {
		keyValues []Value
		rows      [][]Value
	}

	var groupList []*groupData
	groupMap := map[string]int{}

	for _, row := range wt.Rows {
		var keyBuf bytes.Buffer
		var keyValues []Value
		for _, idx := range gColIdxes {
			v := row[idx]
			keyValues = append(keyValues, v)
			formatted := v.Format()
			keyBuf.WriteByte(byte(v.Kind))
			var lenBuf [8]byte
			binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(formatted)))
			keyBuf.Write(lenBuf[:])
			keyBuf.WriteString(formatted)
		}
		key := keyBuf.String()
		if idx, ok := groupMap[key]; ok {
			groupList[idx].rows = append(groupList[idx].rows, row)
		} else {
			groupMap[key] = len(groupList)
			groupList = append(groupList, &groupData{keyValues: keyValues, rows: [][]Value{row}})
		}
	}

	resultCols := make([]string, 0, len(s.GroupCols)+len(s.Aggs))
	for _, col := range s.GroupCols {
		resultCols = append(resultCols, col)
	}
	for _, agg := range s.Aggs {
		resultCols = append(resultCols, agg.Name)
	}

	resultRows := make([][]Value, 0, len(groupList))

	for _, gd := range groupList {
		row := make([]Value, 0, len(resultCols))
		for _, kv := range gd.keyValues {
			row = append(row, kv)
		}
		for _, agg := range s.Aggs {
			v, err := evalAgg(agg, gd.rows, wt.Columns)
			if err != nil {
				return nil, err
			}
			row = append(row, v)
		}
		resultRows = append(resultRows, row)
	}

	return &workTable{Columns: resultCols, Rows: resultRows}, nil
}

func evalAgg(agg AggItem, rows [][]Value, cols []string) (Value, error) {
	switch agg.Func {
	case "count":
		if agg.Expr == nil {
			return NumVal(float64(len(rows))), nil
		}
		cnt := 0
		for _, row := range rows {
			v, err := evalExpr(agg.Expr, row, cols)
			if err != nil {
				return NullVal(), err
			}
			if v.Kind != VKNull {
				cnt++
			}
		}
		return NumVal(float64(cnt)), nil

	case "sum":
		total := 0.0
		for _, row := range rows {
			v, err := evalExpr(agg.Expr, row, cols)
			if err != nil {
				return NullVal(), err
			}
			if v.Kind == VKNull {
				continue
			}
			if v.Kind != VKNumber {
				return NullVal(), ErrType
			}
			total += v.N
		}
		return NumVal(total), nil

	case "avg":
		var sum float64
		var cnt int
		for _, row := range rows {
			v, err := evalExpr(agg.Expr, row, cols)
			if err != nil {
				return NullVal(), err
			}
			if v.Kind == VKNull {
				continue
			}
			if v.Kind != VKNumber {
				return NullVal(), ErrType
			}
			sum += v.N
			cnt++
		}
		if cnt == 0 {
			return NullVal(), nil
		}
		return NumVal(sum / float64(cnt)), nil

	case "min":
		var minVal Value
		var found bool
		var prevKind ValueKind
		for _, row := range rows {
			v, err := evalExpr(agg.Expr, row, cols)
			if err != nil {
				return NullVal(), err
			}
			if v.Kind == VKNull {
				continue
			}
			if v.Kind != VKNumber && v.Kind != VKText {
				return NullVal(), ErrType
			}
			if !found {
				minVal = v
				found = true
				prevKind = v.Kind
			} else {
				if v.Kind != prevKind {
					return NullVal(), ErrType
				}
				if compareValues(v, minVal) < 0 {
					minVal = v
				}
			}
		}
		if !found {
			return NullVal(), nil
		}
		return minVal, nil

	case "max":
		var maxVal Value
		var found bool
		var prevKind ValueKind
		for _, row := range rows {
			v, err := evalExpr(agg.Expr, row, cols)
			if err != nil {
				return NullVal(), err
			}
			if v.Kind == VKNull {
				continue
			}
			if v.Kind != VKNumber && v.Kind != VKText {
				return NullVal(), ErrType
			}
			if !found {
				maxVal = v
				found = true
				prevKind = v.Kind
			} else {
				if v.Kind != prevKind {
					return NullVal(), ErrType
				}
				if compareValues(v, maxVal) > 0 {
					maxVal = v
				}
			}
		}
		if !found {
			return NullVal(), nil
		}
		return maxVal, nil
	}
	return NullVal(), fmt.Errorf("%w: unknown aggregate", ErrSyntax)
}
