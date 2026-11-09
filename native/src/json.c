#include "json.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define JSON_MAX_DEPTH 64

typedef struct {
    const char *s, *end;
    char *err;
    size_t errlen;
} parser;

static int fail(parser *p, const char *fmt, ...) {
    if (p->err && p->errlen) {
        va_list ap;
        va_start(ap, fmt);
        int n = vsnprintf(p->err, p->errlen, fmt, ap);
        va_end(ap);
        if (n >= 0 && (size_t)n < p->errlen)
            snprintf(p->err + n, p->errlen - n, " at byte %ld", (long)(p->end - p->s));
    }
    return -1;
}

static void skip_ws(parser *p) {
    while (p->s < p->end && (*p->s == ' ' || *p->s == '\t' || *p->s == '\n' || *p->s == '\r')) p->s++;
}

static int hex4(parser *p, unsigned *out) {
    if (p->end - p->s < 4) return fail(p, "short \\u escape");
    unsigned v = 0;
    for (int i = 0; i < 4; i++) {
        char c = p->s[i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (unsigned)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (unsigned)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (unsigned)(c - 'A' + 10);
        else return fail(p, "bad \\u escape");
    }
    p->s += 4;
    *out = v;
    return 0;
}

static size_t put_utf8(char *o, unsigned cp) {
    if (cp < 0x80) { o[0] = (char)cp; return 1; }
    if (cp < 0x800) { o[0] = (char)(0xC0 | cp >> 6); o[1] = (char)(0x80 | (cp & 0x3F)); return 2; }
    if (cp < 0x10000) {
        o[0] = (char)(0xE0 | cp >> 12); o[1] = (char)(0x80 | (cp >> 6 & 0x3F)); o[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    }
    o[0] = (char)(0xF0 | cp >> 18); o[1] = (char)(0x80 | (cp >> 12 & 0x3F));
    o[2] = (char)(0x80 | (cp >> 6 & 0x3F)); o[3] = (char)(0x80 | (cp & 0x3F));
    return 4;
}

static int parse_string(parser *p, char **out) {
    p->s++;  // opening quote
    const char *start = p->s;
    while (p->s < p->end && *p->s != '"') {
        if (*p->s == '\\') p->s++;
        p->s++;
    }
    if (p->s >= p->end) return fail(p, "unterminated string");
    // escapes never grow the text: \uXXXX is 6 bytes in, at most 4 out
    char *o = malloc((size_t)(p->s - start) + 1);
    if (!o) return fail(p, "out of memory");
    size_t n = 0;
    for (const char *c = start; c < p->s;) {
        if (*c != '\\') {
            if ((unsigned char)*c < 0x20) { free(o); return fail(p, "control character in string"); }
            o[n++] = *c++;
            continue;
        }
        c++;
        switch (*c) {
        case '"': o[n++] = '"'; c++; break;
        case '\\': o[n++] = '\\'; c++; break;
        case '/': o[n++] = '/'; c++; break;
        case 'b': o[n++] = '\b'; c++; break;
        case 'f': o[n++] = '\f'; c++; break;
        case 'n': o[n++] = '\n'; c++; break;
        case 'r': o[n++] = '\r'; c++; break;
        case 't': o[n++] = '\t'; c++; break;
        case 'u': {
            parser q = *p;
            q.s = c + 1;
            unsigned cp;
            if (hex4(&q, &cp)) { free(o); return -1; }
            c = q.s;
            if (cp >= 0xD800 && cp < 0xDC00 && p->s - c >= 6 && c[0] == '\\' && c[1] == 'u') {
                q.s = c + 2;
                unsigned lo;
                if (hex4(&q, &lo)) { free(o); return -1; }
                if (lo >= 0xDC00 && lo < 0xE000) {
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    c = q.s;
                }
            }
            n += put_utf8(o + n, cp);
            break;
        }
        default:
            free(o);
            return fail(p, "bad escape");
        }
    }
    o[n] = 0;
    p->s++;  // closing quote
    *out = o;
    return 0;
}

static int parse_value(parser *p, json_value *v, int depth);

static int grow(void **items, size_t size, size_t *cap, size_t need) {
    if (need <= *cap) return 0;
    size_t c = *cap ? *cap * 2 : 8;
    while (c < need) c *= 2;
    void *n = realloc(*items, c * size);
    if (!n) return -1;
    *items = n;
    *cap = c;
    return 0;
}

static int parse_container(parser *p, json_value *v, int depth, int object) {
    if (depth >= JSON_MAX_DEPTH) return fail(p, "nesting too deep");
    char close = object ? '}' : ']';
    v->type = object ? JSON_OBJECT : JSON_ARRAY;
    p->s++;
    size_t cap = 0, kcap = 0;
    skip_ws(p);
    if (p->s < p->end && *p->s == close) { p->s++; return 0; }
    for (;;) {
        skip_ws(p);
        if (grow((void **)&v->items, sizeof *v->items, &cap, v->len + 1)) return fail(p, "out of memory");
        memset(&v->items[v->len], 0, sizeof *v->items);
        if (object) {
            if (grow((void **)&v->keys, sizeof *v->keys, &kcap, v->len + 1)) return fail(p, "out of memory");
            v->keys[v->len] = NULL;
            if (p->s >= p->end || *p->s != '"') return fail(p, "expected a key");
            if (parse_string(p, &v->keys[v->len])) return -1;
            skip_ws(p);
            if (p->s >= p->end || *p->s != ':') { v->len++; return fail(p, "expected ':'"); }
            p->s++;
        }
        int rc = parse_value(p, &v->items[v->len], depth + 1);
        v->len++;
        if (rc) return -1;
        skip_ws(p);
        if (p->s < p->end && *p->s == ',') { p->s++; continue; }
        if (p->s < p->end && *p->s == close) { p->s++; return 0; }
        return fail(p, object ? "expected ',' or '}'" : "expected ',' or ']'");
    }
}

static int parse_value(parser *p, json_value *v, int depth) {
    skip_ws(p);
    if (p->s >= p->end) return fail(p, "unexpected end");
    char c = *p->s;
    if (c == '{') return parse_container(p, v, depth, 1);
    if (c == '[') return parse_container(p, v, depth, 0);
    if (c == '"') { v->type = JSON_STRING; return parse_string(p, &v->string); }
    if (p->end - p->s >= 4 && !memcmp(p->s, "true", 4)) { v->type = JSON_BOOL; v->boolean = 1; p->s += 4; return 0; }
    if (p->end - p->s >= 5 && !memcmp(p->s, "false", 5)) { v->type = JSON_BOOL; p->s += 5; return 0; }
    if (p->end - p->s >= 4 && !memcmp(p->s, "null", 4)) { v->type = JSON_NULL; p->s += 4; return 0; }
    if (c == '-' || (c >= '0' && c <= '9')) {
        char buf[64];
        size_t n = 0;
        while (p->s + n < p->end && n < sizeof buf - 1 && strchr("+-0123456789.eE", p->s[n])) n++;
        memcpy(buf, p->s, n);
        buf[n] = 0;
        char *e;
        v->number = strtod(buf, &e);
        if (e != buf + n || !isfinite(v->number)) return fail(p, "bad number");
        v->type = JSON_NUMBER;
        p->s += n;
        return 0;
    }
    return fail(p, "unexpected character '%c'", c);
}

int json_parse(const char *s, size_t len, json_value *out, char *err, size_t errlen) {
    parser p = {s, s + len, err, errlen};
    memset(out, 0, sizeof *out);
    if (parse_value(&p, out, 0)) {
        json_free(out);
        return -1;
    }
    skip_ws(&p);
    if (p.s != p.end) {
        fail(&p, "trailing text");
        json_free(out);
        return -1;
    }
    return 0;
}

void json_free(json_value *v) {
    if (!v) return;
    for (size_t i = 0; i < v->len; i++) {
        json_free(&v->items[i]);
        if (v->keys) free(v->keys[i]);
    }
    free(v->items);
    free(v->keys);
    free(v->string);
    memset(v, 0, sizeof *v);
}

const json_value *json_get(const json_value *obj, const char *key) {
    if (!obj || obj->type != JSON_OBJECT) return NULL;
    for (size_t i = 0; i < obj->len; i++)
        if (obj->keys[i] && !strcmp(obj->keys[i], key)) return &obj->items[i];
    return NULL;
}

int json_get_double(const json_value *obj, const char *key, double *out) {
    const json_value *v = json_get(obj, key);
    if (!v || v->type != JSON_NUMBER) return -1;
    *out = v->number;
    return 0;
}

int json_get_int(const json_value *obj, const char *key, int64_t *out) {
    double d;
    if (json_get_double(obj, key, &d) || d != floor(d) || fabs(d) > 9007199254740992.0) return -1;
    *out = (int64_t)d;
    return 0;
}

const char *json_get_string(const json_value *obj, const char *key) {
    const json_value *v = json_get(obj, key);
    return v && v->type == JSON_STRING ? v->string : NULL;
}

int json_get_int_array(const json_value *obj, const char *key, int64_t *out, int max) {
    const json_value *v = json_get(obj, key);
    if (!v || v->type != JSON_ARRAY || v->len > (size_t)max) return -1;
    for (size_t i = 0; i < v->len; i++) {
        double d = v->items[i].number;
        if (v->items[i].type != JSON_NUMBER || d != floor(d)) return -1;
        out[i] = (int64_t)d;
    }
    return (int)v->len;
}
