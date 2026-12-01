# Build the C implementations. Run `make` from the project root.
CC      ?= gcc
MPICC   ?= mpicc
CFLAGS  ?= -O2 -Wall -Wextra -std=gnu11
LDLIBS  = -lm
BIN     = bin
CORE    = src/c/common/mi_core.h

# the MPI program is built only if Open MPI (mpicc) is installed
HAVE_MPI := $(shell command -v $(MPICC) 2>/dev/null)
ifeq ($(HAVE_MPI),)
  $(warning mpicc not found: skipping bin/mi_mpi. Install with: sudo apt install -y openmpi-bin libopenmpi-dev)
  MPI_TARGET =
else
  MPI_TARGET = $(BIN)/mi_mpi
endif

all: $(BIN)/mi_seq $(BIN)/mi_omp $(MPI_TARGET)

$(BIN)/mi_seq: src/c/sequential/mi_seq.c $(CORE) | $(BIN)
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

$(BIN)/mi_omp: src/c/openmp/mi_omp.c $(CORE) | $(BIN)
	$(CC) $(CFLAGS) -fopenmp $< -o $@ $(LDLIBS)

$(BIN)/mi_mpi: src/c/mpi/mi_mpi.c $(CORE) | $(BIN)
	$(MPICC) $(CFLAGS) $< -o $@ $(LDLIBS)

$(BIN):
	mkdir -p $(BIN)

clean:
	rm -rf $(BIN)

.PHONY: all clean
