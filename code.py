from scipy.sparse import csr_matrix
from scipy.sparse import coo_matrix
import numpy as np


# Load data
file_path = "user_movie_rating.npy"
data = np.load(file_path)

# Data format (user_id, movie_id, rating)
users, movies, ratings = data[:, 0], data[:, 1], data[:, 2]

# Convert to sparse matrix
num_users = int(users.max()) + 1 
num_movies = int(movies.max()) + 1
umr_sparse_matrix = coo_matrix((ratings, (users, movies)), shape=(num_users, num_movies))


# Check sparse_matrix
print("Shape of sparse matrix:", umr_sparse_matrix.shape)
print("Number of non-zero elements:", umr_sparse_matrix.nnz)
print("Data density:", umr_sparse_matrix.nnz / (umr_sparse_matrix.shape[0] * umr_sparse_matrix.shape[1]))

# Analyze data distribution
user_activity = umr_sparse_matrix.getnnz(axis=1)
print("Average movies per user:", user_activity.mean())
print("Max movies per user:", user_activity.max())
print("Min movies per user:", user_activity.min())

movie_popularity = umr_sparse_matrix.getnnz(axis=0)
print("Average users per movie:", movie_popularity.mean())
print("Max users per movie:", movie_popularity.max())
print("Min users per movie:", movie_popularity.min())


from scipy.sparse import csr_matrix, csc_matrix

# Convert to CSR and CSC matrices
csr_umr_sparse_matrix = umr_sparse_matrix.tocsr()  # For user-based comparison
csc_umr_sparse_matrix = umr_sparse_matrix.tocsc()  # For movie-based comparison

# Output verification
print("CSR matrix shape:", csr_umr_sparse_matrix.shape)
print("CSC matrix shape:", csc_umr_sparse_matrix.shape)


# Generate MinHash
import numpy as np
from scipy.sparse import csr_matrix
from joblib import Parallel, delayed
import time

def generate_random_permutations(num_hashes, num_movies, random_seed=42):
    """
    Generate random permutation matrices, each row is a random permutation.
    """
    np.random.seed(random_seed)
    permutations = [np.random.permutation(num_movies) for _ in range(num_hashes)]
    return np.array(permutations)

def generate_minhash_signatures_parallel(sparse_matrix, num_hashes, block_size=1000, random_seed=42):
    """
    Generate MinHash signatures in parallel by blocks.
    """
    num_users, num_movies = sparse_matrix.shape
    permutations = generate_random_permutations(num_hashes, num_movies, random_seed)

    # Initialize MinHash matrix, use max int value instead of np.inf
    signatures = np.full((num_hashes, num_users), np.iinfo(np.int64).max, dtype=np.int64)

    def process_block(start, end):
        """
        Process a block for MinHash signatures.
        """
        block_signatures = np.full((num_hashes, end - start), np.iinfo(np.int64).max, dtype=np.int64)
        sub_matrix = sparse_matrix[start:end]

        for i in range(num_hashes):
            permuted_indices = permutations[i]
            for user in range(sub_matrix.shape[0]):
                rated_movies = sub_matrix[user].indices
                if rated_movies.size > 0:
                    block_signatures[i, user] = np.min(permuted_indices[rated_movies])

        return block_signatures

    # Process each block in parallel
    results = Parallel(n_jobs=4)(
        delayed(process_block)(start, min(start + block_size, num_users))
        for start in range(0, num_users, block_size)
    )

    # Combine results
    for idx, block in enumerate(results):
        start = idx * block_size
        end = min(start + block_size, num_users)
        signatures[:, start:end] = block

    return signatures


# Banding Technique
from collections import defaultdict
import itertools


def banding_and_candidate_pairs(minhash_signatures, b, r, max_bucket_size=1000):
    """
    Use Banding Technique to find candidate pairs and handle large buckets.
    """
    num_hashes, num_users = minhash_signatures.shape

    # Adjust effective rows if b * r != num_hashes
    effective_num_hashes = min(b * r, num_hashes)
    adjusted_signatures = minhash_signatures[:effective_num_hashes, :]

    candidate_pairs = set()  # Store candidate pairs
    large_buckets = []  # Store users in large buckets

    for band_idx in range(b):
        # Current band's start and end rows
        start_row = band_idx * r
        end_row = min(start_row + r, effective_num_hashes)

        if start_row >= effective_num_hashes:
            break

        # Hash buckets
        buckets = defaultdict(list)

        for user_id in range(num_users):
            band_signature = tuple(adjusted_signatures[start_row:end_row, user_id])
            buckets[hash(band_signature)].append(user_id)

        # Process users in each bucket
        for bucket_users in buckets.values():
            if len(bucket_users) > max_bucket_size:
                large_buckets.append(bucket_users)
            else:
                for pair in itertools.combinations(bucket_users, 2):
                    candidate_pairs.add(tuple(sorted(pair)))

    print(f"Number of large buckets ignored: {len(large_buckets)}")
    return candidate_pairs


# Jaccard Similarity Calculation
def calculate_jaccard_similarity(user1_movies, user2_movies):
    """
    Calculate Jaccard similarity between two users.
    """
    intersection = len(user1_movies.intersection(user2_movies))
    union = len(user1_movies.union(user2_movies))
    return intersection / union if union != 0 else 0


def filter_similar_pairs(candidate_pairs, user_movie_dict, threshold=0.5):
    """
    Filter candidate pairs, retain those with Jaccard similarity above the threshold.
    """
    similar_pairs = []

    for user1, user2 in candidate_pairs:
        similarity = calculate_jaccard_similarity(
            user_movie_dict[user1], user_movie_dict[user2]
        )
        if similarity > threshold:
            similar_pairs.append((user1, user2))

    return similar_pairs


# Verify candidate pairs
def verify_candidate_pairs(candidate_pairs, user_movie_dict):
    """
    Verify candidate pairs by calculating their similarity.
    """
    verified_pairs = []

    for u1, u2 in candidate_pairs:
        if u1 in user_movie_dict and u2 in user_movie_dict:
            similarity = calculate_jaccard_similarity(user_movie_dict[u1], user_movie_dict[u2])
            verified_pairs.append((u1, u2, similarity))
            print(f"Pair ({u1}, {u2}): Similarity = {similarity:.4f}")
        else:
            print(f"Skipping pair ({u1}, {u2}) due to missing data.")
    
    return verified_pairs

# Output results
def output_similar_pairs(similar_pairs, output_file="result.txt"):
    """
    Write similar pairs to a file.
    """
    with open(output_file, "w") as f:
        for u1, u2 in similar_pairs:
            f.write(f"{u1},{u2}\n")


if __name__ == "__main__":
    import time

    total_start_time = time.time()

    input_seeds = input("Please enter random seeds (comma-separated): ")
    try:
        random_seeds = list(map(int, input_seeds.split(",")))
    except ValueError:
        print("Invalid input. Please provide comma-separated integers.")
        exit(1)

    print(f"Random seeds provided: {random_seeds}")

    b = 11
    r = 8
    num_hashes = 88

    for seed in random_seeds:
        print(f"\nTesting with random seed: {seed}")

        start_time = time.time()
        minhash_signatures = generate_minhash_signatures_parallel(
            csr_umr_sparse_matrix, num_hashes=num_hashes, block_size=1000, random_seed=seed
        )
        print(f"MinHash generation completed in {time.time() - start_time:.2f} seconds.")

        start_time = time.time()
        candidate_pairs = banding_and_candidate_pairs(minhash_signatures, b, r)
        print(f"Candidate pairs found: {len(candidate_pairs)}")
        print(f"Banding completed in {time.time() - start_time:.2f} seconds.")

        user_movie_dict = {
            user: set(csr_umr_sparse_matrix[user].indices) for user in range(csr_umr_sparse_matrix.shape[0])
        }

        start_time = time.time()
        similar_pairs = filter_similar_pairs(candidate_pairs, user_movie_dict, threshold=0.5)
        print(f"Similar pairs found: {len(similar_pairs)}")
        print(f"Filtering completed in {time.time() - start_time:.2f} seconds.")

        output_file = f"result_seed_{seed}.txt"
        output_similar_pairs(similar_pairs, output_file=output_file)
        print(f"Results written to {output_file}")

        verified_pairs = verify_candidate_pairs(similar_pairs, user_movie_dict)

    total_end_time = time.time()
    print(f"\nTotal execution time: {total_end_time - total_start_time:.2f} seconds.")
