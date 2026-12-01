"""
hw_info.py - record the exact machine and software configuration of a benchmark run.

Everything here is READ from the machine; nothing is guessed. Items that cannot be
read are reported as "unavailable" (never invented).

Usage:  python src/python/hw_info.py --laptop-id hp_i5
"""
import argparse
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys

OPENMP_VERSIONS = {200505: "2.5", 200805: "3.0", 201107: "3.1", 201307: "4.0",
                   201511: "4.5", 201811: "5.0", 202011: "5.1", 202111: "5.2"}


def _run(cmd, timeout=15):
    """Run a command and return its output. Some tools (e.g. newer Open MPI) print their
    version on stderr, so stdout and stderr are both used."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return ((r.stdout or "").strip() or (r.stderr or "").strip())
    except Exception:
        return ""


def cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unavailable"


def physical_cores(logical):
    """Distinct (core, socket) pairs as reported by the OS. Under WSL2 this is what the
    virtual machine reports, which can differ from the CPU's marketing specification."""
    out = _run(["lscpu", "-p=CORE,SOCKET"])
    pairs = {tuple(l.split(",")) for l in out.splitlines() if l and not l.startswith("#")}
    return len(pairs) if pairs else logical


def ram_gb():
    """RAM visible to Linux. Under WSL2 this is the memory ASSIGNED to WSL (by default half
    of the physical RAM), not the laptop's total RAM."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    return round(int(line.split()[1]) / 1024 / 1024, 1)
    except OSError:
        pass
    return None


def os_description():
    name = "Linux"
    try:
        with open("/etc/os-release") as f:
            for line in f:
                if line.startswith("PRETTY_NAME="):
                    name = line.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    wsl = "microsoft" in platform.release().lower()
    return "%s (%s)%s" % (name, platform.release(), " [WSL2]" if wsl else "")


def compiler_version():
    gcc = shutil.which("gcc")
    return _run([gcc, "--version"]).splitlines()[0] if gcc else "unavailable"


def mpi_version():
    mpirun = shutil.which("mpirun")
    if not mpirun:
        return "not installed"
    for cmd in ([mpirun, "--version"], ["ompi_info", "--version"]):
        for line in _run(cmd).splitlines():
            if line.strip():
                return line.strip()
    return "installed, version could not be read"


def openmp_support():
    gcc = shutil.which("gcc")
    if not gcc:
        return "unavailable"
    out = _run([gcc, "-fopenmp", "-dM", "-E", "-x", "c", "/dev/null"])
    m = re.search(r"#define _OPENMP (\d+)", out)
    if not m:
        return "not supported"
    return "OpenMP %s (_OPENMP=%s)" % (OPENMP_VERSIONS.get(int(m.group(1)), "?"), m.group(1))


def cpu_governor():
    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") as f:
            return f.read().strip()
    except OSError:
        return "unavailable"


def collect(laptop_id=None, power_note="", ram_override=None):
    logical = os.cpu_count() or 1
    try:
        import numpy, pandas, sklearn
        py_libs = "numpy %s, pandas %s, scikit-learn %s" % (numpy.__version__, pandas.__version__,
                                                             sklearn.__version__)
    except Exception:
        py_libs = "unavailable"
    return {
        "laptop_id": laptop_id or socket.gethostname(),
        "cpu_model": cpu_model(),
        "physical_cores": physical_cores(logical),
        "logical_processors": logical,
        "ram_gb": ram_override if ram_override is not None else ram_gb(),
        "operating_system": os_description(),
        "compiler_version": compiler_version(),
        "openmp_support": openmp_support(),
        "mpi_version": mpi_version(),
        "python_version": platform.python_version(),
        "python_libraries": py_libs,
        "cpu_governor": cpu_governor(),
        "power_and_execution_notes": power_note or "not recorded",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--laptop-id")
    ap.add_argument("--power-note", default="")
    ap.add_argument("--ram-gb", type=float)
    a = ap.parse_args()
    print(json.dumps(collect(a.laptop_id, a.power_note, a.ram_gb), indent=2))


if __name__ == "__main__":
    sys.exit(main())
