# Build the C implementations. Run `make` from the project root.
CC      ?= gcc
MPICC   ?= mpicc
CFLAGS  ?= -O2 -Wall -Wextra -std=gnu11
LDLIBS  = -lm
BIN     = bin
CORE    = src/c/common/mi_core.h
MRMR_CORE = src/c/common/mrmr_core.h $(CORE)

# the MPI programs are built only if Open MPI (mpicc) is installed
HAVE_MPI := $(shell command -v $(MPICC) 2>/dev/null)
ifeq ($(HAVE_MPI),)
  $(warning mpicc not found: skipping bin/mi_mpi and bin/mrmr_mpi. Install with: sudo apt install -y openmpi-bin libopenmpi-dev)
  MPI_TARGET =
  MRMR_MPI_TARGET =
else
  MPI_TARGET = $(BIN)/mi_mpi
  MRMR_MPI_TARGET = $(BIN)/mrmr_mpi
endif

all: $(BIN)/mi_seq $(BIN)/mi_omp $(MPI_TARGET) \
     $(BIN)/mrmr_seq $(BIN)/mrmr_omp $(MRMR_MPI_TARGET)

$(BIN)/mi_seq: src/c/sequential/mi_seq.c $(CORE) | $(BIN)
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

$(BIN)/mi_omp: src/c/openmp/mi_omp.c $(CORE) | $(BIN)
	$(CC) $(CFLAGS) -fopenmp $< -o $@ $(LDLIBS)

$(BIN)/mi_mpi: src/c/mpi/mi_mpi.c $(CORE) | $(BIN)
	$(MPICC) $(CFLAGS) $< -o $@ $(LDLIBS)

# mRMR (redundancy-aware selection): sequential, OpenMP, and MPI (hybrid MPI+OpenMP via --threads)
$(BIN)/mrmr_seq: src/c/sequential/mrmr_seq.c $(MRMR_CORE) | $(BIN)
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

$(BIN)/mrmr_omp: src/c/openmp/mrmr_omp.c $(MRMR_CORE) | $(BIN)
	$(CC) $(CFLAGS) -fopenmp $< -o $@ $(LDLIBS)

$(BIN)/mrmr_mpi: src/c/mpi/mrmr_mpi.c $(MRMR_CORE) | $(BIN)
	$(MPICC) $(CFLAGS) -fopenmp $< -o $@ $(LDLIBS)

$(BIN):
	mkdir -p $(BIN)

clean:
	rm -rf $(BIN)

.PHONY: all clean
