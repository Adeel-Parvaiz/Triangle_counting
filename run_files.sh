#!/bin/bash

# Set compiler flags
CXX=g++
CXXFLAGS="-O3 -fopenmp -mavx2"

# List of source files
sources=("23i-0739-A-TASK1-V1.cpp" "23i-0739-A-TASK1-V2.cpp" \
         "23i-0739-A-TASK1-V3.cpp" "23i-0739-A-TASK1-V4.cpp" \
         "23i-0739-A-TASK1-V5.cpp")

# Compile & run each
for src in "${sources[@]}"
do
    exe=$(basename "$src" .cpp)
    echo "Compiling $src..."
    $CXX $CXXFLAGS "$src" -o "$exe"
    echo "Running $exe..."
    ./"$exe"
    echo "-------------------------------------"
done
