#!/usr/bin/env python3
"""check_gpu_test_loader_env.py - fail fast when a kernel-launching GPU test would
load a ROCm library from outside the ROCm the build linked.

WHY THIS EXISTS
The gfx906 GPU tests once failed at the first kernel launch with
"Cannot find CO in the bundle for ISA gfx906".  The binaries and their code
objects were fine: the engine serves the same bytes.  The tests were registered
with no loader environment, so they inherited the shell, and an interactive
.bashrc on this box puts /opt/rocm/lib (ROCm 7.15) on LD_LIBRARY_PATH.  That
tree's libhsa-runtime64 1.21.0 under the build's 6.1/6.4 HIP stack rejects the
bare-gfx906 code objects.  CMakeLists.txt now gives every such test

    ENVIRONMENT_MODIFICATION "LD_LIBRARY_PATH=path_list_prepend:<build rocm lib>"

This guard is the fail-fast half of that fix.  It is cheap and CPU-only, it runs
before the GPU tests as a ctest fixture, and it refuses when
  (a) a test whose binary loads libamdhip64 is MISSING that property (drift), or
  (b) any ROCm library the binary needs resolves OUTSIDE the build's ROCm prefix, or
  (c) a test sets its own HIP_VISIBLE_DEVICES/CUDA_VISIBLE_DEVICES in ENVIRONMENT and
      is ALSO given one through ENVIRONMENT_MODIFICATION.  CMake applies the
      modification after ENVIRONMENT, so the "set:" op silently replaces the test's
      own value: a CPU-only test that asks for CUDA_VISIBLE_DEVICES=-1 would be handed
      real devices.  Nothing else in the build reports that, so it is checked here.

It derives both facts from ctest itself, so the registration list in
CMakeLists.txt cannot drift away from reality without this failing.

SHELL PROVENANCE (G4)
The defect only reproduces from a shell that resolves ROCm 7.15.  A ctest run
from a non-interactive shell resolves the coherent stack and could pass for the
wrong reason.  So the guard records, every run, whether it was launched
interactively, the effective LD_LIBRARY_PATH, and the resolved
libhsa-runtime64 path and sha256 - the same provenance every arm of a GPU
confirm has to state before its result counts.  The record is printed and
written next to the build as gpu_test_loader_env_provenance.json.

USAGE
  check_gpu_test_loader_env.py BUILD_DIR [--prefix DIR] [--quiet]

EXIT
  0   every kernel-launching test is registered correctly and resolves inside
      the build's ROCm prefix (or is a documented exception, reported as such)
  1   drift or a foreign resolution: the GPU tests must not run
  77  nothing to check (no ROCm/HIP build here; a CUDA build resolves its own
      runtime) - ctest SKIP_RETURN_CODE
"""
import json
import os
import subprocess
import sys

# Libraries that make a test kernel-launching, and whose resolution decides the
# mixed-stack defect.  libamdhip64 is the direct link; hsa-runtime64 is the one
# that actually differed between the coherent and the mixed stack.
HIP_LIBS = ("libamdhip64", "libhsa-runtime64")
# Every library name that belongs to a ROCm installation.  A ROCm library outside
# the build's prefix is the defect this guard exists for.
ROCM_MARKERS = ("libamdhip64", "libhsa-runtime64", "libamd_comgr", "librocblas",
                "libhipblas", "libhipblaslt", "librocprofiler", "librocm_sysdeps",
                "libhsa-amd", "librocsolver", "librocfft", "libhipfft", "librccl")

# Binaries that resolve a ROCm library outside the prefix for a reason that is
# NOT this defect, each with its measured cause.  They are reported loudly and
# do not fail the guard; anything else does.  Keep this list empty unless a
# finding is understood and parked - an entry here is a debt, not a waiver.
KNOWN_OUTSIDE = {
    "fusions_parity": (
        "links libamdhip64.so.7 from the system ROCm 7 package, not the build's "
        "6.1: clang --hip-link injects -lamdhip64 and -L/usr/lib/x86_64-linux-gnu "
        "precedes ROCm's -L, so the distro libamdhip64.so symlink wins. Built "
        "2026-12-06, predates the P2a registration fix, and is not in the P2a "
        "confirm set. Cured by a link-flag change, not by test registration."),
    "route_resident_parity": (
        "same cause as fusions_parity: --hip-link picks the distro "
        "libamdhip64.so.7 over the build's 6.1 library."),
}


def fail(msg):
    print("FAIL: " + msg)
    return 1


def run(cmd, env=None):
    return subprocess.run(cmd, capture_output=True, text=True, env=env)


def ctest_json(build):
    """The tests as ctest sees them, with their commands and properties."""
    r = run(["ctest", "--test-dir", build, "--show-only=json-v1"])
    if r.returncode != 0:
        raise SystemExit("FAIL: ctest --show-only=json-v1 failed in %s\n%s"
                         % (build, r.stderr.strip()))
    return json.loads(r.stdout)


def prop(test, name):
    for p in test.get("properties", []):
        if p["name"] == name:
            return p.get("value")
    return None

# The two variables a test can use to filter devices.  A test that sets one itself in
# ENVIRONMENT owns that decision; a "set:" op in ENVIRONMENT_MODIFICATION would replace
# it, because CMake applies the modification after ENVIRONMENT.
VISIBILITY_VARS = ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")

def own_visibility(test):
    """{var: value} for every visibility var the test sets in its own ENVIRONMENT."""
    env = prop(test, "ENVIRONMENT")
    own = {}
    for entry in (env or []):
        for var in VISIBILITY_VARS:
            if str(entry).startswith(var + "="):
                own[var] = str(entry).split("=", 1)[1]
    return own

def modified_visibility(test):
    """{var: op} for every visibility var ENVIRONMENT_MODIFICATION touches."""
    mods = prop(test, "ENVIRONMENT_MODIFICATION")
    touched = {}
    for entry in (mods or []):
        text = str(entry)
        for var in VISIBILITY_VARS:
            if text.startswith(var + "="):
                touched[var] = text.split("=", 1)[1].split(":", 1)[0]
    return touched


def dt_needed(path):
    """Direct DT_NEEDED entries. readelf is env-independent, so this is the same
    answer whatever the shell carries."""
    r = run(["readelf", "-d", path])
    out = []
    for line in r.stdout.splitlines():
        if "NEEDED" in line and "[" in line:
            out.append(line.split("[", 1)[1].rstrip("]"))
    return out


def ldd_resolution(path, env):
    """library name -> resolved path ('' when the loader cannot find it)."""
    r = run(["ldd", path], env=env)
    res = {}
    for line in r.stdout.splitlines():
        if "=>" in line:
            lib, _, rest = line.partition("=>")
            lib = lib.strip()
            target = rest.strip().split(" (")[0].strip()
            res[lib] = "" if target.startswith("not found") else target
    return res


def sha256_of(path):
    import hashlib
    h = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    except OSError:
        return ""
    return h.hexdigest()


def shell_provenance(env, probe_binary):
    """G4: which shell launched this, and what ROCm does IT resolve?

    The hsa runtime is the library that actually differed between the coherent
    6.1/6.4 stack and the mixed 7.15 one, so its resolved path and sha256 are the
    fact a GPU confirm has to state before a leg counts.  It is resolved through
    a real kernel-launching test binary, under that binary's own effective env.
    """
    interactive = os.isatty(0)
    parent = ""
    try:
        with open("/proc/%d/cmdline" % os.getppid(), "rb") as fh:
            parent = fh.read().replace(b"\0", b" ").decode("utf-8", "replace").strip()
    except OSError:
        pass
    hsa_path, hsa_sha = "", ""
    if probe_binary:
        for line in run(["ldd", probe_binary], env=env).stdout.splitlines():
            if "libhsa-runtime64.so.1" in line and "=>" in line:
                cand = line.split("=>", 1)[1].split(" (")[0].strip()
                if cand and not cand.startswith("not found"):
                    hsa_path = os.path.realpath(cand)
    if hsa_path:
        hsa_sha = sha256_of(hsa_path)
    return {
        "interactive_shell": interactive,
        "parent_cmdline": parent,
        "ld_library_path": env.get("LD_LIBRARY_PATH", ""),
        "libhsa_runtime64_path": hsa_path,
        "libhsa_runtime64_sha256": hsa_sha,
    }


def main(argv):
    args = [a for a in argv[1:] if not a.startswith("--")]
    quiet = "--quiet" in argv
    prefix = ""
    if "--prefix" in argv:
        prefix = argv[argv.index("--prefix") + 1]
    if not args:
        print("usage: check_gpu_test_loader_env.py BUILD_DIR [--prefix DIR] [--quiet]")
        return 2
    build = args[0]

    data = ctest_json(build)

    # The prefix the tests prepend, taken from ctest's own view of the property,
    # so the guard checks what will really run - not what CMake intended.
    prefix_dirs = {}
    for t in data["tests"]:
        em = prop(t, "ENVIRONMENT_MODIFICATION")
        for v in (em or []):
            if "LD_LIBRARY_PATH=path_list_prepend:" in str(v):
                prefix_dirs[t["name"]] = str(v).split("path_list_prepend:", 1)[1]

    # Effective env per test = the property's prepend + this process's LD_LIBRARY_PATH,
    # which is exactly what ctest will hand the test.
    def env_for(name):
        env = dict(os.environ)
        d = prefix_dirs.get(name, prefix)
        if d:
            cur = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = d + (":" + cur if cur else "")
        return env

    # Which tests launch kernels?  Direct DT_NEEDED catches the link; the loader
    # closure catches a HIP library pulled in through another dependency.
    kernel_tests = []
    for t in data["tests"]:
        cmd = t.get("command") or []
        if not cmd:
            continue
        exe = cmd[0]
        if not os.path.exists(exe):
            continue
        needed = dt_needed(exe)
        direct = any(any(h in n for h in HIP_LIBS) for n in needed)
        closure = False
        if not direct:
            res = ldd_resolution(exe, env_for(t["name"]))
            closure = any(any(h in lib for h in HIP_LIBS) for lib in res)
        if direct or closure:
            kernel_tests.append(t["name"])

    if not kernel_tests:
        print("SKIP: no test binary in %s loads libamdhip64 - this is not a ROCm "
              "build (a CUDA build resolves its own runtime)" % build)
        return 77

    # The prefix every kernel-launching test should resolve inside.
    prefixes = sorted({prefix_dirs.get(n, prefix) for n in kernel_tests} - {""})
    if not prefixes:
        return fail("no kernel-launching test carries an LD_LIBRARY_PATH prepend; "
                    "the P2a registration is missing (see CMakeLists.txt)")
    if len(prefixes) > 1:
        return fail("kernel-launching tests prepend more than one ROCm directory: %s"
                    % ", ".join(prefixes))
    rocm_prefix = os.path.realpath(prefixes[0]).rstrip("/") + "/"

    # Resolve the hsa runtime through a real kernel-launching test binary, under
    # that binary's own effective environment - the same thing the test will see.
    probe_test = sorted(kernel_tests)[0]
    probe_exe = data["tests"][[t["name"] for t in data["tests"]].index(probe_test)]["command"][0]
    prov = shell_provenance(env_for(probe_test), probe_exe)
    if not quiet:
        print("== shell provenance (G4) ==")
        print("  interactive shell      : %s" % ("yes" if prov["interactive_shell"] else "NO"))
        print("  parent command         : %s" % (prov["parent_cmdline"] or "(unknown)"))
        print("  LD_LIBRARY_PATH        : %s" % (prov["ld_library_path"] or "(empty)"))
        print("  libhsa-runtime64       : %s" % (prov["libhsa_runtime64_path"] or "(unresolved)"))
        print("  libhsa-runtime64 sha256: %s" % (prov["libhsa_runtime64_sha256"] or "(unknown)"))
        print("  build ROCm prefix      : %s" % rocm_prefix)
        print("  kernel-launching tests : %d" % len(kernel_tests))
        print("")

    # (a) drift: every kernel-launching test must carry the property
    missing = [n for n in kernel_tests if n not in prefix_dirs]

    # (c) conflict: a test that filters devices itself must not also be given a filter.
    # Checked over every test ctest knows about, not just the ones detected above: a
    # CPU-only test with wrapped device calls may not link libamdhip64 at all, and that
    # is exactly the shape that would lose its guard rail unnoticed.
    conflicts = {}
    for t in data["tests"]:
        own = own_visibility(t)
        touched = modified_visibility(t)
        both = {v: (own[v], touched[v]) for v in own if v in touched}
        if both:
            conflicts[t["name"]] = both

    # (b) resolution: every ROCm library inside the prefix
    outside, exceptions, unresolved = {}, {}, {}
    for name in kernel_tests:
        cmd = data["tests"][[t["name"] for t in data["tests"]].index(name)]["command"]
        exe = cmd[0]
        res = ldd_resolution(exe, env_for(name))
        for lib, path in sorted(res.items()):
            if not any(m in lib for m in ROCM_MARKERS):
                continue
            if not path:
                unresolved.setdefault(name, []).append(lib)
            elif not os.path.realpath(path).startswith(rocm_prefix):
                if name in KNOWN_OUTSIDE:
                    exceptions.setdefault(name, []).append((lib, path))
                else:
                    outside.setdefault(name, []).append((lib, path))

    record = {
        "build": os.path.abspath(build),
        "rocm_prefix": rocm_prefix,
        "shell": prov,
        "kernel_launching_tests": len(kernel_tests),
        "missing_property": missing,
        "visibility_conflicts": {k: {var: {"environment": pair[0],
                                           "modification": pair[1]}
                                     for var, pair in v.items()}
                                 for k, v in conflicts.items()},
        "outside_prefix": {k: v for k, v in outside.items()},
        "known_exceptions": {k: v for k, v in exceptions.items()},
        "unresolved": unresolved,
        "passed": not missing and not conflicts and not outside and not unresolved,
    }
    out_path = os.path.join(build, "gpu_test_loader_env_provenance.json")
    try:
        with open(out_path, "w") as fh:
            json.dump(record, fh, indent=2, sort_keys=True)
            fh.write("\n")
    except OSError:
        out_path = ""

    rc = 0
    if missing:
        rc = fail("%d kernel-launching test(s) carry no LD_LIBRARY_PATH prepend "
                  "property - the GPU tests would inherit the shell again:\n  %s"
                  % (len(missing), "\n  ".join(sorted(missing))))
    if conflicts:
        rc = fail("%d test(s) set their own device visibility AND are given one through "
                  "ENVIRONMENT_MODIFICATION - CMake applies the modification after "
                  "ENVIRONMENT, so the test's own value is silently replaced:\n%s"
                  % (len(conflicts),
                     "\n".join("  %s: ENVIRONMENT %s=%s vs modification %s=set:..."
                                % (name, var, pair[0], var)
                                for name, items in sorted(conflicts.items())
                                for var, pair in items.items())))
    if outside:
        rc = fail("%d test binary/binaries load a ROCm library from outside %s:\n%s"
                  % (len(outside), rocm_prefix,
                     "\n".join("  %s: %s -> %s" % (n, lib, path)
                               for n, items in sorted(outside.items())
                               for lib, path in items)))
    if unresolved:
        rc = fail("a ROCm library does not resolve at all:\n%s"
                  % "\n".join("  %s: %s" % (n, ", ".join(libs))
                              for n, libs in sorted(unresolved.items())))

    if exceptions and not quiet:
        print("")
        print("KNOWN EXCEPTIONS (documented, not this defect; the GPU tests still run):")
        for name in sorted(exceptions):
            print("  %s:" % name)
            print("    " + KNOWN_OUTSIDE[name])
            for lib, path in exceptions[name]:
                print("    %s -> %s" % (lib, path))

    if rc == 0 and not quiet:
        print("")
        print("PASS: %d kernel-launching tests, all registered, every ROCm library "
              "resolves inside %s" % (len(kernel_tests), rocm_prefix))
        if out_path:
            print("      provenance recorded in %s" % out_path)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv))