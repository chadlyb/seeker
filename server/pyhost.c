// Runs Python from a main program built on this machine, against the current macOS SDK.
//
// macOS decides some of Metal's behavior by the SDK the process's main program was linked
// against. The venv's python (a standalone CPython build, SDK 15.5) made the same engine code
// prefill at 83 tok/s where a program built here reached 133; see
// native/logs/serving-host-20261111.txt. This host loads the same libpython, so everything else
// is unchanged. DSN_PYTHON names the venv's python, whose folder holds pyvenv.cfg, so the venv's
// packages are found as if it had been started. run-server.sh builds and uses it.

#include <Python.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    PyConfig config;
    PyConfig_InitPythonConfig(&config);
    const char *exe = getenv("DSN_PYTHON");
    PyStatus st = exe ? PyConfig_SetBytesString(&config, &config.executable, exe) : PyStatus_Ok();
    if (!PyStatus_Exception(st)) st = PyConfig_SetBytesArgv(&config, argc, argv);
    if (!PyStatus_Exception(st)) st = Py_InitializeFromConfig(&config);
    PyConfig_Clear(&config);
    if (PyStatus_Exception(st)) Py_ExitStatusException(st);
    return Py_RunMain();
}
