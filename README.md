# MinHash and Locality Sensitive Hashing for Approximate Similarity Search

Efficient large-scale similarity search using MinHash signatures and
Locality Sensitive Hashing (LSH).

## Overview

This project implements MinHash-based Jaccard similarity estimation
combined with Locality Sensitive Hashing (LSH) for scalable approximate
similarity search.

The goal is to efficiently identify highly similar user pairs in large
sparse interaction datasets while reducing computational cost compared
to exact similarity computation.

## Problem

Exact pairwise Jaccard similarity requires O(n²) comparisons, which
becomes infeasible for large datasets.

MinHash reduces dimensionality by approximating Jaccard similarity using
compact signatures. LSH further reduces search complexity by hashing
similar signatures into the same buckets.

## Methodology

1.  Shingling / Set Representation
    -   Convert each user into a set of interacted items
2.  MinHash Signature Construction
    -   Generate multiple hash functions\
    -   Compute minimum hash value per function\
    -   Produce fixed-length signature vectors
3.  Locality Sensitive Hashing (LSH)
    -   Divide signature into bands\
    -   Hash each band to buckets\
    -   Candidate pairs generated from shared buckets
4.  Exact Similarity Verification
    -   Compute true Jaccard similarity for candidate pairs

## Complexity

Exact similarity: O(n²)

MinHash + LSH:

-   Signature generation: O(nk)
-   Candidate generation: O(n)
-   Verification: O(\|C\|)

Where: n = number of users\
k = number of hash functions\
\|C\| = number of candidate pairs (much smaller than n²)

## Experimental Evaluation

Evaluation metrics:

-   Number of candidate pairs
-   True positive rate
-   False positive rate
-   Runtime comparison

Findings:

-   LSH significantly reduces candidate space
-   Approximation quality improves with more hash functions
-   Trade-off between recall and computational cost controlled via band
    parameters

## Key Insights

-   MinHash provides strong Jaccard approximation
-   LSH dramatically reduces search space
-   Parameter tuning (bands × rows) controls precision--recall balance
-   Effective for sparse high-dimensional data

## Repository Structure

minhash_lsh_similarity_search.py \# Core implementation
lsh_similarity_search_report.pdf \# Experimental analysis

## Run

pip install numpy

python minhash_lsh_similarity_search.py

Adjust hash function count and band configuration inside the script.

## Technologies

Python\
NumPy

## Author

Dongjie Chen\
MSc Computer Science (Data Science), Leiden University
