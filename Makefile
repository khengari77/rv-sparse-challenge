CC = riscv64-unknown-linux-gnu-gcc
CFLAGS = -O3 -static
LDLIBS = -lm

.PHONY: challenge benchmark clean

challenge:
	gcc -O3 -o challenge challenge.c -lm

benchmark:
	$(CC) $(CFLAGS) -o benchmark benchmark.c $(LDLIBS)

clean:
	rm -f challenge benchmark
