// A small JSON reader for safetensors headers and the build's config files. It parses a whole
// document into a tree. Numbers are doubles, which hold every offset in our files exactly.

#ifndef DSN_JSON_H
#define DSN_JSON_H

#include <stddef.h>
#include <stdint.h>

typedef enum { JSON_NULL, JSON_BOOL, JSON_NUMBER, JSON_STRING, JSON_ARRAY, JSON_OBJECT } json_type;

typedef struct json_value {
    json_type type;
    int boolean;
    double number;
    char *string;               // JSON_STRING: NUL-terminated UTF-8
    size_t len;                 // JSON_ARRAY / JSON_OBJECT: number of items
    struct json_value *items;   // JSON_ARRAY / JSON_OBJECT: the values
    char **keys;                // JSON_OBJECT: the keys, parallel to items
} json_value;

// Parses len bytes of s into *out. Returns 0, or -1 with a message in err.
int json_parse(const char *s, size_t len, json_value *out, char *err, size_t errlen);
void json_free(json_value *v);

// The value for key in an object, or NULL.
const json_value *json_get(const json_value *obj, const char *key);

// Typed reads of an object's member. Each returns 0, or -1 when the key is missing or the type
// doesn't match.
int json_get_int(const json_value *obj, const char *key, int64_t *out);
int json_get_double(const json_value *obj, const char *key, double *out);
const char *json_get_string(const json_value *obj, const char *key);

// An array of integers into out, up to max entries. Returns the count, or -1.
int json_get_int_array(const json_value *obj, const char *key, int64_t *out, int max);

#endif
