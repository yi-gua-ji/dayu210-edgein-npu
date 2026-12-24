#!/bin/bash
set -e
cd ~/edgein
X=$HOME/edgein/xtool
export GCC_EXEC_PREFIX=$X/usr/lib/gcc-cross/
export LD_LIBRARY_PATH=$X/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
$X/usr/bin/aarch64-linux-gnu-g++-11 \
    -B $X/usr/aarch64-linux-gnu/bin/ \
    -B $X/usr/aarch64-linux-gnu/lib/ \
    -B $X/usr/lib/gcc-cross/aarch64-linux-gnu/11/ \
    -isystem $X/usr/aarch64-linux-gnu/include \
    -isystem $X/usr/include/c++/11 \
    -isystem $X/usr/include/aarch64-linux-gnu/c++/11 \
    -isystem $X/usr/lib/gcc-cross/aarch64-linux-gnu/11/include \
    -O2 -std=c++14 src/e5_lmhead_bench.c \
    -I inc -L lib -L $X/usr/aarch64-linux-gnu/lib \
    -lrknnrt -lm -lpthread -o out/e5_lmhead_bench
$X/usr/bin/aarch64-linux-gnu-g++-11 \
    -B $X/usr/aarch64-linux-gnu/bin/ \
    -B $X/usr/aarch64-linux-gnu/lib/ \
    -B $X/usr/lib/gcc-cross/aarch64-linux-gnu/11/ \
    -isystem $X/usr/aarch64-linux-gnu/include \
    -isystem $X/usr/include/c++/11 \
    -isystem $X/usr/include/aarch64-linux-gnu/c++/11 \
    -isystem $X/usr/lib/gcc-cross/aarch64-linux-gnu/11/include \
    -O2 -std=c++14 src/e5_lmhead_split_bench.c \
    -I inc -L lib -L $X/usr/aarch64-linux-gnu/lib \
    -lrknnrt -lm -lpthread -o out/e5_lmhead_split_bench
echo E5-LMHEAD-BUILD-OK
