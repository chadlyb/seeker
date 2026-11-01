package tinyvm

import (
	"errors"
	"fmt"
	"strconv"
	"strings"
)

const MaxSteps = 1_000_000
const MaxCallDepth = 1024

type instr struct {
	line     int
	mnemonic string
	pushVal  int64
	pickVal  int64
	label    string
	isJump   bool
	target   int
}

func Run(src string, input []int64) ([]int64, error) {
	instrs, err := assemble(src)
	if err != nil {
		return nil, err
	}
	return execute(instrs, input)
}

func assemble(src string) ([]instr, error) {
	lines := strings.Split(src, "\n")
	var instrs []instr
	labelMap := make(map[string]int)
	labelLineMap := make(map[string]int)
	type pendingLabel struct {
		name string
		line int
	}
	var pending []pendingLabel

	for i, rawLine := range lines {
		lineNum := i + 1

		if len(rawLine) > 0 && rawLine[len(rawLine)-1] == '\r' {
			rawLine = rawLine[:len(rawLine)-1]
		}

		if idx := strings.Index(rawLine, ";"); idx >= 0 {
			rawLine = rawLine[:idx]
		}

		fields := strings.Fields(rawLine)

		if len(fields) == 0 {
			continue
		}

		if strings.HasSuffix(fields[0], ":") {
			if len(fields) > 1 {
				return nil, fmt.Errorf("tinyvm: line %d: malformed line", lineNum)
			}
			name := fields[0][:len(fields[0])-1]
			if !isValidLabel(name) {
				return nil, fmt.Errorf("tinyvm: line %d: malformed line", lineNum)
			}
			if prevLine, exists := labelLineMap[name]; exists {
				return nil, fmt.Errorf("tinyvm: duplicate label %q (lines %d and %d)", name, prevLine, lineNum)
			}
			labelLineMap[name] = lineNum
			pending = append(pending, pendingLabel{name, lineNum})
			continue
		}

		if len(fields) > 2 {
			return nil, fmt.Errorf("tinyvm: line %d: malformed line", lineNum)
		}

		mnemonic := fields[0]
		if !isMnemonic(mnemonic) {
			return nil, fmt.Errorf("tinyvm: line %d: unknown instruction %q", lineNum, mnemonic)
		}

		wantsOp := needsOperand(mnemonic)
		if wantsOp && len(fields) == 1 {
			return nil, fmt.Errorf("tinyvm: line %d: expected 1 operand", lineNum)
		}
		if !wantsOp && len(fields) == 2 {
			return nil, fmt.Errorf("tinyvm: line %d: expected no operands", lineNum)
		}

		var op instr
		op.line = lineNum
		op.mnemonic = mnemonic

		if len(fields) == 2 {
			operand := fields[1]
			switch mnemonic {
			case "push":
				v, err := strconv.ParseInt(operand, 10, 64)
				if err != nil {
					return nil, fmt.Errorf("tinyvm: line %d: bad operand %q", lineNum, operand)
				}
				op.pushVal = v
			case "pick":
				v, err := strconv.ParseInt(operand, 10, 64)
				if err != nil || v < 0 {
					return nil, fmt.Errorf("tinyvm: line %d: bad operand %q", lineNum, operand)
				}
				op.pickVal = v
			case "jmp", "jz", "jnz", "call":
				op.label = operand
				op.isJump = true
			}
		}

		instrs = append(instrs, op)

		for _, pl := range pending {
			labelMap[pl.name] = len(instrs) - 1
		}
		pending = nil
	}

	endIdx := len(instrs)
	for _, pl := range pending {
		labelMap[pl.name] = endIdx
	}

	for i := range instrs {
		if instrs[i].isJump {
			addr, ok := labelMap[instrs[i].label]
			if !ok {
				return nil, fmt.Errorf("tinyvm: line %d: unknown label %q", instrs[i].line, instrs[i].label)
			}
			instrs[i].target = addr
		}
	}

	return instrs, nil
}

func isValidLabel(name string) bool {
	if len(name) == 0 {
		return false
	}
	for i, c := range name {
		if i == 0 {
			if !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_') {
				return false
			}
		} else {
			if !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_') {
				return false
			}
		}
	}
	return true
}

func isMnemonic(s string) bool {
	switch s {
	case "push", "pop", "dup", "swap", "over", "rot", "pick",
		"add", "sub", "mul", "div", "mod", "neg", "cmp",
		"read", "emit", "jmp", "jz", "jnz", "call", "ret", "halt":
		return true
	}
	return false
}

func needsOperand(s string) bool {
	switch s {
	case "push", "pick", "jmp", "jz", "jnz", "call":
		return true
	}
	return false
}

func floorDiv(a, b int64) int64 {
	q := a / b
	r := a % b
	if r != 0 && (a < 0) != (b < 0) {
		q--
	}
	return q
}

func floorMod(a, b int64) int64 {
	return a - b*floorDiv(a, b)
}

func execute(instrs []instr, input []int64) ([]int64, error) {
	stack := make([]int64, 0)
	output := make([]int64, 0)
	callStack := make([]int, 0)
	inputIdx := 0
	pc := 0
	steps := 0

	for {
		if pc >= len(instrs) {
			break
		}
		if steps >= MaxSteps {
			return output, errors.New("tinyvm: step limit exceeded")
		}

		inst := &instrs[pc]
		steps++

		switch inst.mnemonic {
		case "push":
			stack = append(stack, inst.pushVal)
			pc++
		case "pop":
			if len(stack) < 1 {
				return output, fmt.Errorf("tinyvm: line %d: stack underflow", inst.line)
			}
			stack = stack[:len(stack)-1]
			pc++
		case "dup":
			if len(stack) < 1 {
				return output, fmt.Errorf("tinyvm: line %d: stack underflow", inst.line)
			}
			stack = append(stack, stack[len(stack)-1])
			pc++
		case "swap":
			if len(stack) < 2 {
				return output, fmt.Errorf("tinyvm: line %d: stack underflow", inst.line)
			}
			stack[len(stack)-1], stack[len(stack)-2] = stack[len(stack)-2], stack[len(stack)-1]
			pc++
		case "over":
			if len(stack) < 2 {
				return output, fmt.Errorf("tinyvm: line %d: stack underflow", inst.line)
			}
			stack = append(stack, stack[len(stack)-2])
			pc++
		case "rot":
			if len(stack) < 3 {
				return output, fmt.Errorf("tinyvm: line %d: stack underflow", inst.line)
			}
			n := len(stack)
			a, b, c := stack[n-3], stack[n-2], stack[n-1]
			stack[n-3], stack[n-2], stack[n-1] = b, c, a
			pc++
		case "pick":
			if int64(len(stack)) <= inst.pickVal {
				return output, fmt.Errorf("tinyvm: line %d: pick out of range", inst.line)
			}
			stack = append(stack, stack[len(stack)-1-int(inst.pickVal)])
			pc++
		case "add", "sub", "mul", "div", "mod", "cmp":
			if len(stack) < 2 {
				return output, fmt.Errorf("tinyvm: line %d: stack underflow", inst.line)
			}
			a := stack[len(stack)-2]
			b := stack[len(stack)-1]
			stack = stack[:len(stack)-2]
			switch inst.mnemonic {
			case "add":
				stack = append(stack, a+b)
			case "sub":
				stack = append(stack, a-b)
			case "mul":
				stack = append(stack, a*b)
			case "div":
				if b == 0 {
					return output, fmt.Errorf("tinyvm: line %d: division by zero", inst.line)
				}
				stack = append(stack, floorDiv(a, b))
			case "mod":
				if b == 0 {
					return output, fmt.Errorf("tinyvm: line %d: division by zero", inst.line)
				}
				stack = append(stack, floorMod(a, b))
			case "cmp":
				if a < b {
					stack = append(stack, -1)
				} else if a == b {
					stack = append(stack, 0)
				} else {
					stack = append(stack, 1)
				}
			}
			pc++
		case "neg":
			if len(stack) < 1 {
				return output, fmt.Errorf("tinyvm: line %d: stack underflow", inst.line)
			}
			stack[len(stack)-1] = -stack[len(stack)-1]
			pc++
		case "read":
			if inputIdx >= len(input) {
				return output, fmt.Errorf("tinyvm: line %d: input exhausted", inst.line)
			}
			stack = append(stack, input[inputIdx])
			inputIdx++
			pc++
		case "emit":
			if len(stack) < 1 {
				return output, fmt.Errorf("tinyvm: line %d: stack underflow", inst.line)
			}
			output = append(output, stack[len(stack)-1])
			stack = stack[:len(stack)-1]
			pc++
		case "jmp":
			pc = inst.target
		case "jz", "jnz":
			if len(stack) < 1 {
				return output, fmt.Errorf("tinyvm: line %d: stack underflow", inst.line)
			}
			val := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			if (inst.mnemonic == "jz" && val == 0) || (inst.mnemonic == "jnz" && val != 0) {
				pc = inst.target
			} else {
				pc++
			}
		case "call":
			if len(callStack) >= MaxCallDepth {
				return output, fmt.Errorf("tinyvm: line %d: call depth exceeded", inst.line)
			}
			callStack = append(callStack, pc+1)
			pc = inst.target
		case "ret":
			if len(callStack) == 0 {
				return output, fmt.Errorf("tinyvm: line %d: return with empty call stack", inst.line)
			}
			pc = callStack[len(callStack)-1]
			callStack = callStack[:len(callStack)-1]
		case "halt":
			return output, nil
		}
	}

	return output, nil
}
