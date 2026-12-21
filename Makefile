CXX      = /usr/bin/clang++
CXXFLAGS = -std=c++23 -O3 -Wall -Wextra -DACCELERATE_NEW_LAPACK -MMD -MP
LDLIBS   = -framework Accelerate

TARGET = patchbot

all: $(TARGET)

$(TARGET): main.o
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDLIBS)

main.o: main.cpp

-include main.d

.PHONY: all clean
clean:
	rm -f *.o $(TARGET)