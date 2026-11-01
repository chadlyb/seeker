// m5probe measures speed and checks features of a model served by an
// OpenAI-compatible endpoint (llmster on the Mac, through the SSH tunnel).
//
// Usage:
//
//	go run . -model qwen3.8-27b-mlx -ctx 1000,8000,32000 -features tools,json,vision
//
// Speed runs stream a chat completion. Each prompt starts with a random nonce,
// so the server can't reuse a cached prefix. Prefill rate is prompt tokens
// divided by time to first token; decode rate is completion tokens divided by
// the time from first to last token.
package main

import (
	"bufio"
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"io"
	"math/rand/v2"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"
)

var (
	baseURL = flag.String("url", "http://localhost:1234/v1", "API base URL")
	model   = flag.String("model", "", "model identifier")
	ctxList = flag.String("ctx", "1000,8000", "comma-separated approximate prompt sizes in tokens; empty skips speed runs")
	maxOut  = flag.Int("max-tokens", 512, "max completion tokens for speed runs")
	feats   = flag.String("features", "", "comma-separated: tools,json,vision,fim,embed")
	conc    = flag.String("conc", "", "comma-separated request counts to run at once, e.g. 1,2,4; uses -conc-ctx")
	concCtx = flag.Int("conc-ctx", 8000, "approximate prompt size in tokens for concurrency runs")
	agentN  = flag.Int("agent", 0, "number of turns for an agent-style cached-prefix run; 0 skips it")
	agentCx = flag.Int("agent-ctx", 30000, "approximate size in tokens of the agent run's fixed context")
	nonce   = flag.Int64("nonce", 0, "session number for the agent run; 0 picks a random one")
	extra   = flag.String("extra", "", `JSON object merged into every chat request, e.g. {"draft_model":"qwen3.8-27b-mtp-4bit"}`)
)

// extraFields holds the parsed -extra object.
var extraFields map[string]any

func main() {
	flag.Parse()
	if *model == "" {
		fmt.Fprintln(os.Stderr, "-model is required")
		os.Exit(2)
	}
	if *extra != "" {
		if err := json.Unmarshal([]byte(*extra), &extraFields); err != nil {
			fmt.Fprintf(os.Stderr, "bad -extra JSON: %v\n", err)
			os.Exit(2)
		}
	}
	if *ctxList != "" {
		for _, s := range strings.Split(*ctxList, ",") {
			n, err := strconv.Atoi(strings.TrimSpace(s))
			if err != nil {
				fmt.Fprintf(os.Stderr, "bad -ctx value %q\n", s)
				os.Exit(2)
			}
			r, err := speedRun(n)
			if err != nil {
				fmt.Printf("speed  ctx~%-6d ERROR %v\n", n, err)
				continue
			}
			fmt.Printf("speed  ctx~%-6d prompt=%-6d ttft=%6.2fs prefill=%7.0f tok/s  out=%-4d (reasoning ~%d) decode=%5.1f tok/s\n",
				n, r.promptTokens, r.ttft.Seconds(), float64(r.promptTokens)/r.ttft.Seconds(),
				r.completionTokens, r.reasoningChunks, float64(r.completionTokens)/r.decode.Seconds())
		}
	}
	if *conc != "" {
		for _, s := range strings.Split(*conc, ",") {
			n, err := strconv.Atoi(strings.TrimSpace(s))
			if err != nil || n < 1 {
				fmt.Fprintf(os.Stderr, "bad -conc value %q\n", s)
				os.Exit(2)
			}
			concRun(n)
		}
	}
	if *agentN > 0 {
		n := *nonce
		if n == 0 {
			n = rand.Int64N(1_000_000)
		}
		fmt.Printf("agent  session=%d ctx~%d turns=%d\n", n, *agentCx, *agentN)
		agentRun(*agentCx, *agentN, n)
	}
	if *feats == "" {
		return
	}
	checks := map[string]func() (string, error){
		"tools": checkTools, "json": checkJSON, "vision": checkVision, "fim": checkFIM, "embed": checkEmbed,
	}
	for _, f := range strings.Split(*feats, ",") {
		check, ok := checks[f]
		if !ok {
			fmt.Printf("%-6s unknown feature\n", f)
			continue
		}
		start := time.Now()
		out, err := check()
		if err != nil {
			fmt.Printf("%-6s FAIL (%.1fs) %v\n", f, time.Since(start).Seconds(), err)
			continue
		}
		fmt.Printf("%-6s ok   (%.1fs) %s\n", f, time.Since(start).Seconds(), out)
	}
}

type speedResult struct {
	promptTokens, completionTokens, reasoningChunks int
	ttft, decode                                    time.Duration
}

// speedRun sends a prompt of roughly n tokens of Go source and asks for a summary.
func speedRun(n int) (speedResult, error) {
	prompt := fmt.Sprintf("Nonce %d. Here is some Go source code:\n\n%s\n\nIn three or four sentences, what does this code do?",
		rand.Int64(), goSource(n))
	res, _, err := streamChat([]map[string]any{{"role": "user", "content": prompt}}, *maxOut)
	return res, err
}

// streamChat streams one chat completion and times it. It returns the answer
// text (content only, without reasoning) so callers can append it to a conversation.
func streamChat(messages []map[string]any, maxTokens int) (speedResult, string, error) {
	var res speedResult
	var content strings.Builder
	body := map[string]any{
		"model":          *model,
		"messages":       messages,
		"max_tokens":     maxTokens,
		"stream":         true,
		"stream_options": map[string]any{"include_usage": true},
	}
	start := time.Now()
	resp, err := post("/chat/completions", body)
	if err != nil {
		return res, "", err
	}
	defer resp.Body.Close()

	var first, last time.Time
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	for sc.Scan() {
		line, ok := strings.CutPrefix(sc.Text(), "data: ")
		if !ok || line == "[DONE]" {
			continue
		}
		var chunk struct {
			Choices []struct {
				Delta struct {
					Content          string `json:"content"`
					ReasoningContent string `json:"reasoning_content"` // llmster
					Reasoning        string `json:"reasoning"`         // vLLM
				} `json:"delta"`
			} `json:"choices"`
			Usage *struct {
				PromptTokens     int `json:"prompt_tokens"`
				CompletionTokens int `json:"completion_tokens"`
			} `json:"usage"`
		}
		if err := json.Unmarshal([]byte(line), &chunk); err != nil {
			return res, "", fmt.Errorf("decode chunk: %w", err)
		}
		if len(chunk.Choices) > 0 {
			d := chunk.Choices[0].Delta
			content.WriteString(d.Content)
			reasoning := d.ReasoningContent + d.Reasoning
			if d.Content != "" || reasoning != "" {
				if first.IsZero() {
					first = time.Now()
				}
				last = time.Now()
				if reasoning != "" {
					res.reasoningChunks++
				}
			}
		}
		if chunk.Usage != nil {
			res.promptTokens = chunk.Usage.PromptTokens
			res.completionTokens = chunk.Usage.CompletionTokens
		}
	}
	if err := sc.Err(); err != nil {
		return res, "", err
	}
	if first.IsZero() || res.completionTokens < 2 {
		return res, "", errors.New("no tokens streamed")
	}
	res.ttft = first.Sub(start)
	// The first token arrives at ttft; the rest are spread from first to last.
	res.decode = last.Sub(first)
	res.completionTokens--
	return res, content.String(), nil
}

// agentRun imitates a coding agent: a large fixed context, then several turns,
// each resending the whole conversation plus one new question. With prefix
// caching, every turn after the first should read only the new tokens.
// The same -nonce reproduces the same conversation start, so a second run can
// show whether the cache survives a model reload.
func agentRun(ctxTokens, turns int, nonce int64) {
	questions := []string{
		"Which exported types are defined above? Name up to five, one line each.",
		"Pick one of those types and say in two sentences what it is for.",
		"Name one function above that returns an error, and say when it does.",
		"Suggest one small refactor to the code above, in two sentences.",
		"Which standard library packages does this code import? List up to five.",
		"Summarize our conversation so far in one sentence.",
	}
	system := fmt.Sprintf("Session %d. You are reviewing this Go source code. Answer briefly.\n\n%s", nonce, goSource(ctxTokens))
	messages := []map[string]any{{"role": "system", "content": system}}
	for i := range turns {
		messages = append(messages, map[string]any{"role": "user", "content": questions[i%len(questions)]})
		r, answer, err := streamChat(messages, *maxOut)
		if err != nil {
			fmt.Printf("agent  turn=%d ERROR %v\n", i+1, err)
			return
		}
		fmt.Printf("agent  turn=%d prompt=%-6d ttft=%6.2fs  effective prefill=%8.0f tok/s  out=%-4d decode=%5.1f tok/s\n",
			i+1, r.promptTokens, r.ttft.Seconds(), float64(r.promptTokens)/r.ttft.Seconds(),
			r.completionTokens, float64(r.completionTokens)/r.decode.Seconds())
		messages = append(messages, map[string]any{"role": "assistant", "content": answer})
	}
}

// concRun starts n speed runs at once, each with its own prompt, and reports
// total throughput (all completion tokens over the wall time) plus per-request means.
func concRun(n int) {
	type result struct {
		r   speedResult
		err error
	}
	results := make(chan result, n)
	start := time.Now()
	for range n {
		go func() {
			r, err := speedRun(*concCtx)
			results <- result{r, err}
		}()
	}
	var tokens, ok int
	var ttft time.Duration
	var rateSum float64
	for range n {
		res := <-results
		if res.err != nil {
			fmt.Printf("conc   n=%d ERROR %v\n", n, res.err)
			continue
		}
		ok++
		tokens += res.r.completionTokens
		ttft += res.r.ttft
		rateSum += float64(res.r.completionTokens) / res.r.decode.Seconds()
	}
	wall := time.Since(start)
	if ok == 0 {
		return
	}
	fmt.Printf("conc   n=%d ctx~%d ok=%d wall=%6.1fs total=%6.1f tok/s  mean ttft=%6.2fs  mean per-request decode=%5.1f tok/s\n",
		n, *concCtx, ok, wall.Seconds(), float64(tokens)/wall.Seconds(), (ttft / time.Duration(ok)).Seconds(), rateSum/float64(ok))
}

// goSource returns roughly n tokens of Go standard library source.
func goSource(n int) string {
	files, _ := filepath.Glob(filepath.Join(runtime.GOROOT(), "src", "net", "http", "*.go"))
	var b strings.Builder
	const charsPerToken = 3.3
	for _, f := range files {
		if strings.HasSuffix(f, "_test.go") {
			continue
		}
		data, err := os.ReadFile(f)
		if err != nil {
			continue
		}
		b.Write(data)
		if float64(b.Len()) >= float64(n)*charsPerToken {
			break
		}
	}
	s := b.String()
	if limit := int(float64(n) * charsPerToken); len(s) > limit {
		s = s[:limit]
	}
	return s
}

func checkTools() (string, error) {
	body := map[string]any{
		"model":    *model,
		"messages": []map[string]any{{"role": "user", "content": "What's the weather in Lisbon right now? Use the tool."}},
		"tools": []map[string]any{{
			"type": "function",
			"function": map[string]any{
				"name":        "get_weather",
				"description": "Get the current weather for a city",
				"parameters": map[string]any{
					"type":       "object",
					"properties": map[string]any{"city": map[string]any{"type": "string"}},
					"required":   []string{"city"},
				},
			},
		}},
		"max_tokens": 2048,
	}
	var out chatResponse
	if err := postJSON("/chat/completions", body, &out); err != nil {
		return "", err
	}
	m, err := out.message()
	if err != nil {
		return "", err
	}
	if len(m.ToolCalls) == 0 {
		return "", fmt.Errorf("no tool call; content: %.120q", m.Content)
	}
	tc := m.ToolCalls[0].Function
	var args struct{ City string }
	if err := json.Unmarshal([]byte(tc.Arguments), &args); err != nil {
		return "", fmt.Errorf("arguments not JSON: %q", tc.Arguments)
	}
	return fmt.Sprintf("%s(%s)", tc.Name, tc.Arguments), nil
}

func checkJSON() (string, error) {
	schema := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"language": map[string]any{"type": "string"},
			"year":     map[string]any{"type": "integer"},
			"creators": map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
		},
		"required": []string{"language", "year", "creators"},
	}
	body := map[string]any{
		"model":    *model,
		"messages": []map[string]any{{"role": "user", "content": "Give the facts about the Go programming language: name, first public release year, creators."}},
		"response_format": map[string]any{
			"type":        "json_schema",
			"json_schema": map[string]any{"name": "lang", "strict": true, "schema": schema},
		},
		"max_tokens": 2048,
	}
	var out chatResponse
	if err := postJSON("/chat/completions", body, &out); err != nil {
		return "", err
	}
	m, err := out.message()
	if err != nil {
		return "", err
	}
	var v struct {
		Language string
		Year     int
		Creators []string
	}
	if err := json.Unmarshal([]byte(m.Content), &v); err != nil {
		return "", fmt.Errorf("not valid JSON: %.120q", m.Content)
	}
	return strings.Join(strings.Fields(m.Content), " "), nil
}

// checkVision sends a 64x64 image: left half red, right half blue.
func checkVision() (string, error) {
	img := image.NewRGBA(image.Rect(0, 0, 64, 64))
	for y := 0; y < 64; y++ {
		for x := 0; x < 64; x++ {
			c := color.RGBA{220, 20, 20, 255}
			if x >= 32 {
				c = color.RGBA{20, 40, 220, 255}
			}
			img.Set(x, y, c)
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		return "", err
	}
	body := map[string]any{
		"model": *model,
		"messages": []map[string]any{{
			"role": "user",
			"content": []map[string]any{
				{"type": "text", "text": "What two colors are in this image, and which side is each on? Answer in one short sentence."},
				{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64," + base64.StdEncoding.EncodeToString(buf.Bytes())}},
			},
		}},
		"max_tokens": 2048,
	}
	var out chatResponse
	if err := postJSON("/chat/completions", body, &out); err != nil {
		return "", err
	}
	m, err := out.message()
	if err != nil {
		return "", err
	}
	return fmt.Sprintf("%.160q", strings.TrimSpace(m.Content)), nil
}

// checkFIM uses Qwen2.5-Coder's fill-in-the-middle tokens on the raw completions endpoint.
func checkFIM() (string, error) {
	prefix := "func isPrime(n int) bool {\n\tif n < 2 {\n\t\treturn false\n\t}\n"
	suffix := "\treturn true\n}\n"
	body := map[string]any{
		"model":       *model,
		"prompt":      "<|fim_prefix|>" + prefix + "<|fim_suffix|>" + suffix + "<|fim_middle|>",
		"max_tokens":  64,
		"temperature": 0,
	}
	var out struct {
		Choices []struct{ Text string } `json:"choices"`
	}
	start := time.Now()
	if err := postJSON("/completions", body, &out); err != nil {
		return "", err
	}
	if len(out.Choices) == 0 {
		return "", errors.New("no choices")
	}
	return fmt.Sprintf("%.0fms %q", float64(time.Since(start).Milliseconds()), out.Choices[0].Text), nil
}

func checkEmbed() (string, error) {
	body := map[string]any{"model": *model, "input": []string{"func main() {}", "the quick brown fox"}}
	var out struct {
		Data []struct{ Embedding []float64 } `json:"data"`
	}
	if err := postJSON("/embeddings", body, &out); err != nil {
		return "", err
	}
	if len(out.Data) != 2 {
		return "", fmt.Errorf("got %d embeddings", len(out.Data))
	}
	return fmt.Sprintf("2 vectors, %d dims", len(out.Data[0].Embedding)), nil
}

type chatMessage struct {
	Content   string `json:"content"`
	ToolCalls []struct {
		Function struct {
			Name      string `json:"name"`
			Arguments string `json:"arguments"`
		} `json:"function"`
	} `json:"tool_calls"`
}

type chatResponse struct {
	Choices []struct {
		Message chatMessage `json:"message"`
	} `json:"choices"`
}

func (r chatResponse) message() (chatMessage, error) {
	if len(r.Choices) == 0 {
		return chatMessage{}, errors.New("no choices")
	}
	return r.Choices[0].Message, nil
}

func post(path string, body map[string]any) (*http.Response, error) {
	if path == "/chat/completions" {
		for k, v := range extraFields {
			body[k] = v
		}
	}
	data, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}
	resp, err := http.Post(*baseURL+path, "application/json", bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		defer resp.Body.Close()
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 400))
		return nil, fmt.Errorf("%s: %s", resp.Status, bytes.TrimSpace(msg))
	}
	return resp, nil
}

func postJSON(path string, body map[string]any, out any) error {
	resp, err := post(path, body)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	return json.NewDecoder(resp.Body).Decode(out)
}
