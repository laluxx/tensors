CC = gcc
CFLAGS = -Wall -Wextra
LDFLAGS = -lm
TARGET = tensors

all: $(TARGET)

$(TARGET): main.c tensors.h
	$(CC) $(CFLAGS) main.c $(LDFLAGS) -o $(TARGET)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET)

.PHONY: all run clean
