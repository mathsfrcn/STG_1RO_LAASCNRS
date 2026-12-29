# =====================================================================================
# Makefile for Robust Lot-Sizing (Adversarial Benders & Knowledge Compilation)
# Usage:
#   make                                  # Optimized release build (-O3)
#   make CPLEX_DIR=/path/to/CPLEX         # Override IBM CPLEX installation path
#   make debug                            # Debug build (-g -O0)
#   make clean                            # Remove object files
#   make distclean                        # Remove object files and executable
# =====================================================================================

SYSTEM     ?= x86-64_linux
LIBFORMAT  ?= static_pic
CPLEX_DIR  ?= /opt/ibm/ILOG/CPLEX_Studio222

CXX        ?= g++
COMMON_FLAGS = -std=c++17 -m64 -fPIC -fno-strict-aliasing -fexceptions -DIL_STD -Wall
RELEASE_FLAGS = -O3 -DNDEBUG
DEBUG_FLAGS   = -g -O0
CXXFLAGS   ?= $(COMMON_FLAGS) $(RELEASE_FLAGS)

INCLUDES    = -I$(CPLEX_DIR)/cplex/include -I$(CPLEX_DIR)/concert/include
LIBDIRS     = -L$(CPLEX_DIR)/cplex/lib/$(SYSTEM)/$(LIBFORMAT) \
              -L$(CPLEX_DIR)/concert/lib/$(SYSTEM)/$(LIBFORMAT)
LIBS        = -lconcert -lilocplex -lcplex -lm -lpthread -ldl

SRCS        = $(wildcard *.cpp)
OBJS        = $(SRCS:.cpp=.o)
EXEC        = benders_kc

.PHONY: all debug clean distclean

all: $(EXEC)

debug: CXXFLAGS = $(COMMON_FLAGS) $(DEBUG_FLAGS)
debug: clean $(EXEC)

$(EXEC): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $(EXEC) $(OBJS) $(LIBDIRS) $(LIBS)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

clean:
	rm -f *.o

distclean: clean
	rm -f $(EXEC)