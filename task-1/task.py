import torch
import cupy as cp
import triton
import numpy as np
import time
import json
from test import testdata_kmeans, testdata_knn, testdata_ann
# ------------------------------------------------------------------------------------------------
# Your Task 1.1 code here
# ------------------------------------------------------------------------------------------------

# You can create any kernel here
# def distance_kernel(X, Y, D):
#     pass

distance_kernels = cp.RawModule(code=r'''
extern "C" __global__
void cosine_distance(const float* X, const float* Y, float* result, int D) {
    int tid = threadIdx.x;
    __shared__ float dot_cache[1024];
    __shared__ float normX_cache[1024];
    __shared__ float normY_cache[1024];

    float dot = 0.0;
    float normX = 0.0;
    float normY = 0.0;

    for (int i = tid; i < D; i += blockDim.x) {
        dot += X[i] * Y[i];
        normX += X[i] * X[i];
        normY += Y[i] * Y[i];
    }

    dot_cache[tid] = dot;
    normX_cache[tid] = normX;
    normY_cache[tid] = normY;
    __syncthreads();

    if (tid == 0) {
        float sum_dot = 0.0;
        float sum_normX = 0.0;
        float sum_normY = 0.0;
        for (int i = 0; i < blockDim.x; i++) {
            sum_dot += dot_cache[i];
            sum_normX += normX_cache[i];
            sum_normY += normY_cache[i];
        }
        *result = 1 - sum_dot / (sqrt(sum_normX) * sqrt(sum_normY));
    }
}

extern "C" __global__
void l2_distance(const float* X, const float* Y, float* result, int D) {
    int tid = threadIdx.x;
    __shared__ float cache[1024];
    
    float temp = 0.0;
    for (int i = tid; i < D; i += blockDim.x) {
        float diff = X[i] - Y[i];
        temp += diff * diff;
    }

    cache[tid] = temp;
    __syncthreads();

    if (tid == 0) {
        float sum = 0.0;
        for (int i = 0; i < blockDim.x; i++) {
            sum += cache[i];
        }
        *result = sqrt(sum);
    }
}

extern "C" __global__
void dot_product(const float* X, const float* Y, float* result, int D) {
    int tid = threadIdx.x;
    __shared__ float cache[1024];

    float temp = 0.0;
    for (int i = tid; i < D; i += blockDim.x) {
        temp += X[i] * Y[i];
    }

    cache[tid] = temp;
    __syncthreads();

    if (tid == 0) {
        float sum = 0.0;
        for (int i = 0; i < blockDim.x; i++) {
            sum += cache[i];
        }
        *result = sum;
    }
}

extern "C" __global__
void manhattan_distance(const float* X, const float* Y, float* result, int D) {
    int tid = threadIdx.x;
    __shared__ float cache[1024];

    float temp = 0.0;
    for (int i = tid; i < D; i += blockDim.x) {
        temp += fabsf(X[i] - Y[i]);
    }

    cache[tid] = temp;
    __syncthreads();

    if (tid == 0) {
        float sum = 0.0;
        for (int i = 0; i < blockDim.x; i++) {
            sum += cache[i];
        }
        *result = sum;
    }
}
''')

# Load kernel functions
cosine_distance_kernel = distance_kernels.get_function("cosine_distance")
l2_distance_kernel = distance_kernels.get_function("l2_distance")
dot_product_kernel = distance_kernels.get_function("dot_product")
manhattan_distance_kernel = distance_kernels.get_function("manhattan_distance")

# Optimised distance functions

distance_kernels_optimized = cp.RawModule(code=r'''
extern "C" __global__
void cosine_distance(const float* X, const float* Y, float* result, int D) {
    int tid = threadIdx.x;
    float dot = 0.0, normX = 0.0, normY = 0.0;

    for (int i = tid; i < D; i += blockDim.x) {
        dot += X[i] * Y[i];
        normX += X[i] * X[i];
        normY += Y[i] * Y[i];
    }

    // Parallel reduction using warp-level shuffle
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        dot += __shfl_down_sync(0xffffffff, dot, offset);
        normX += __shfl_down_sync(0xffffffff, normX, offset);
        normY += __shfl_down_sync(0xffffffff, normY, offset);
    }

    if (tid == 0) {
        *result = 1 - dot / (sqrt(normX) * sqrt(normY));
    }
}

extern "C" __global__
void l2_distance(const float* X, const float* Y, float* result, int D) {
    int tid = threadIdx.x;
    float sum = 0.0;

    for (int i = tid; i < D; i += blockDim.x) {
        float diff = X[i] - Y[i];
        sum += diff * diff;
    }

    // Warp reduction
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }

    if (tid == 0) {
        *result = sqrt(sum);
    }
}

extern "C" __global__
void dot_product(const float* X, const float* Y, float* result, int D) {
    int tid = threadIdx.x;
    float dot = 0.0;

    for (int i = tid; i < D; i += blockDim.x) {
        dot += X[i] * Y[i];
    }

    // Warp reduction
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        dot += __shfl_down_sync(0xffffffff, dot, offset);
    }

    if (tid == 0) {
        *result = dot;
    }
}

extern "C" __global__
void manhattan_distance(const float* X, const float* Y, float* result, int D) {
    int tid = threadIdx.x;
    float sum = 0.0;

    for (int i = tid; i < D; i += blockDim.x) {
        sum += fabsf(X[i] - Y[i]);
    }

    // Warp reduction
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }

    if (tid == 0) {
        *result = sum;
    }
}
''')

# Load optimized kernels
cosine_distance_kernel_opt = distance_kernels_optimized.get_function("cosine_distance")
l2_distance_kernel_opt = distance_kernels_optimized.get_function("l2_distance")
dot_product_kernel_opt = distance_kernels_optimized.get_function("dot_product")
manhattan_distance_kernel_opt = distance_kernels_optimized.get_function("manhattan_distance")

device = cp.cuda.Device(0)

def distance_cosine(X, Y):
    D = X.shape[0]
    result = cp.zeros(1, dtype=cp.float32)
    threads_per_block = min(1024, D)

    stream = cp.cuda.Stream()
    with stream:
        cosine_distance_kernel_opt((1,), (threads_per_block,), (X, Y, result, D))
    stream.synchronize()

    return result.item()

def distance_l2(X, Y):
    D = X.shape[0]
    result = cp.zeros(1, dtype=cp.float32)
    threads_per_block = min(1024, D)

    stream = cp.cuda.Stream()
    with stream:
        l2_distance_kernel_opt((1,), (threads_per_block,), (X, Y, result, D))
    stream.synchronize()

    return result.item()

def distance_dot(X, Y):
    D = X.shape[0]
    result = cp.zeros(1, dtype=cp.float32)
    threads_per_block = min(1024, D)

    stream = cp.cuda.Stream()
    with stream:
        dot_product_kernel_opt((1,), (threads_per_block,), (X, Y, result, D))
    stream.synchronize()

    return result.item()

def distance_manhattan(X, Y):
    D = X.shape[0]
    result = cp.zeros(1, dtype=cp.float32)
    threads_per_block = min(1024, D)

    stream = cp.cuda.Stream()
    with stream:
        manhattan_distance_kernel_opt((1,), (threads_per_block,), (X, Y, result, D))
    stream.synchronize()

    return result.item()


######################################################################################
# Distance functions CPU implementation
######################################################################################
def distance_cosine_cpu(X, Y):
    return 1 - ((np.dot(X, Y)) / (np.linalg.norm(X) * np.linalg.norm(Y)))

def distance_l2_cpu(X, Y):
    return np.sqrt(np.sum((X - Y)**2))

def distance_dot_cpu(X, Y):
    return np.dot(X, Y)

def distance_manhattan_cpu(X, Y):
    return np.sum(np.abs(X - Y))

# ------------------------------------------------------------------------------------------------
# Your Task 1.2 code here
# ------------------------------------------------------------------------------------------------

# Define CUDA kernel for L2 distance computation (single query)
distance_knn_kernel = cp.RawKernel(r'''
extern "C" __global__
void l2_distance_knn(const float* A, const float* X, float* distances, int N, int D) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;  // Dataset index (N)

    if (j < N) {
        float dist = 0.0;
        for (int d = 0; d < D; d++) {
            float diff = A[j * D + d] - X[d];  // Compute difference
            dist += diff * diff;
        }
        distances[j] = sqrtf(dist);  // Store L2 distance
    }
}
''', 'l2_distance_knn')

distance_knn_kernel_optimized = cp.RawKernel(r'''
extern "C" __global__
void l2_distance_knn_optimized(const float* A, const float* X, float* distances,
                               int N, int D)
{
    // j identifies which dataset vector we are computing distance for
    int j = blockIdx.x;
    // tid is the thread index within this block
    int tid = threadIdx.x;

    float sum = 0.0f;
    // Grid-stride loop over dimension (in this case, blockDim.x = the stride)
    // Each thread accumulates partial distance across the dimension
    for (int d = tid; d < D; d += blockDim.x) {
        float diff = A[j * D + d] - X[d];
        sum += diff * diff;
    }

    // Warp-level shuffle reduction
    // If blockDim.x > 32, you'd do additional steps or a shared-memory reduction,
    // but this example focuses on warp-size or smaller for demonstration.
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }

    // The first thread in each block writes the final distance
    if (tid == 0) {
        distances[j] = sqrtf(sum);
    }
}
''', 'l2_distance_knn_optimized')


cosine_distance_knn_kernel = cp.RawKernel(r'''
extern "C" __global__
void cosine_distance_knn(const float* A, const float* X, float* distances, int N, int D) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;  // Dataset index (N)

    if (j < N) {
        float dot_product = 0.0;
        float norm_A = 0.0;
        float norm_X = 0.0;

        for (int d = 0; d < D; d++) {
            float a = A[j * D + d];
            float x = X[d];

            dot_product += a * x;
            norm_A += a * a;
            norm_X += x * x;
        }

        norm_A = sqrtf(norm_A);
        norm_X = sqrtf(norm_X);

        if (norm_A > 0.0f && norm_X > 0.0f) {
            distances[j] = 1.0f - (dot_product / (norm_A * norm_X));  // Cosine distance
        } else {
            distances[j] = 1.0f;  // If zero norm, set max distance
        }
    }
}
''', 'cosine_distance_knn')


# def our_knn(N, D, A, X, K, batch_size=1024):
#     """
#     Compute k-NN using L2 distance with optimized GPU batching.

#     Args:
#         N (int): Number of dataset vectors.
#         D (int): Feature dimension.
#         A (numpy array): Dataset vectors of shape [N, D].
#         X (numpy array): Query vectors of shape [M, D].
#         K (int): Number of nearest neighbors.
#         batch_size (int): Number of queries processed per batch.

#     Returns:
#         np.array: Indices of the K nearest neighbors for each query.
#     """
#     A_gpu = cp.asarray(A, dtype=cp.float32)  # Dataset vectors (N x D)
#     X_gpu = cp.asarray(X, dtype=cp.float32)  # Query vectors (M x D)
#     M = X_gpu.shape[0]  # Number of queries

#     # Allocate memory for distance matrix (M x N)
#     distances_gpu = cp.zeros((M, N), dtype=cp.float32)

#     # Define CUDA grid/block dimensions
#     threads_per_block = (16, 16)
#     grid_size = ((M + threads_per_block[0] - 1) // threads_per_block[0],
#                  (N + threads_per_block[1] - 1) // threads_per_block[1])

#     # Launch the CUDA kernel
#     distance_knn_kernel(grid_size, threads_per_block, (A_gpu, X_gpu, distances_gpu, N, D, M))

#     # 🛠️ Fix: `distances_gpu` is a 2D array, apply `argsort` on **axis=1**
#     knn_indices = cp.argpartition(distances_gpu, K, axis=1)[:, :K]
#     knn_indices = knn_indices[cp.argsort(distances_gpu[cp.arange(M)[:, None], knn_indices], axis=1)]
#     return cp.asnumpy(knn_indices)  # Convert back to NumPy

def our_knn(N, D, A, X, K):
    """
    Compute k-NN using L2 distance on GPU for a single query.

    Args:
        N (int): Number of dataset vectors.
        D (int): Feature dimension.
        A (numpy array): Dataset vectors of shape (N, D).
        X (numpy array): Single query vector of shape (D,).
        K (int): Number of nearest neighbors to return.

    Returns:
        numpy array: Indices of the K nearest vectors in A, shape (K,).
    """
    A_gpu = cp.asarray(A, dtype=cp.float32)  # Dataset (N x D)
    X_gpu = cp.asarray(X, dtype=cp.float32)  # Single query vector (D,)

    distances_gpu = cp.zeros(N, dtype=cp.float32)  # Store distances (N,)

    # Define CUDA grid/block dimensions
    threads_per_block = min(1024, D)
    # grid_size = (N + threads_per_block - 1) // threads_per_block
    grid_size = N

    # Launch the CUDA kernel
    distance_knn_kernel_optimized((grid_size,), (threads_per_block,), (A_gpu, X_gpu, distances_gpu, N, D))

    # Get the indices of the K smallest distances
    knn_indices = cp.argpartition(distances_gpu, K)[:K]
    knn_indices = knn_indices[cp.argsort(distances_gpu[knn_indices])]  # Sort K neighbors

    return cp.asnumpy(knn_indices)  # Return only the indices

def our_knn_cosine(N, D, A, X, K):
    """
    Compute k-NN using cosine distance on GPU for a single query.

    Args:
        N (int): Number of dataset vectors.
        D (int): Feature dimension.
        A (numpy array): Dataset vectors of shape (N, D).
        X (numpy array): Single query vector of shape (D,).
        K (int): Number of nearest neighbors to return.

    Returns:
        numpy array: Indices of the K nearest vectors in A, shape (K,).
    """
    A_gpu = cp.asarray(A, dtype=cp.float32)  # Dataset (N x D)
    X_gpu = cp.asarray(X, dtype=cp.float32)  # Single query vector (D,)

    distances_gpu = cp.zeros(N, dtype=cp.float32)  # Store distances (N,)

    # Define CUDA grid/block dimensions
    threads_per_block = 256
    grid_size = (N + threads_per_block - 1) // threads_per_block

    # Launch the CUDA kernel for cosine distance
    cosine_distance_knn_kernel((grid_size,), (threads_per_block,), (A_gpu, X_gpu, distances_gpu, N, D))

    # Get the indices of the K smallest distances
    knn_indices = cp.argpartition(distances_gpu, K)[:K]
    knn_indices = knn_indices[cp.argsort(distances_gpu[knn_indices])]  # Sort K neighbors

    return cp.asnumpy(knn_indices)  # Return only the indices

def knn(N, D, A, X, K):
    # Compute Euclidean distance
    distances = np.linalg.norm(A - X, axis=1)
    
    # Get indices of K nearest neighbors
    knn_indices = np.argsort(distances)[:K]
    
    # Return K nearest neighbors (indices and vectors)
    return knn_indices, A[knn_indices]


######################################################################################
# Top-K function CPU implementation
######################################################################################
def knn_cpu(N, D, A, X, K, metric='l2'):
    """
    CPU k-NN for a single query vector (like our_knn on GPU).

    Args:
        N (int): Number of dataset vectors.
        D (int): Dimension of each vector.
        A (numpy array): Shape (N, D) dataset.
        X (numpy array): Shape (D,) single query.
        K (int): Number of nearest neighbors.
        metric (str): One of {'l2', 'cosine', 'dot', 'manhattan'}.

    Returns:
        numpy array of shape (K,): indices of the top-K nearest vectors in A.
    """

    # -------------------------------
    # 1) Compute distances to all N vectors
    # -------------------------------
    if metric == 'l2':
        distances = np.sqrt(np.sum((A - X) ** 2, axis=1))  
    elif metric == 'cosine':
        # Cosine distance = 1 - cos_sim
        # cos_sim = (X·Y) / (||X|| ||Y||)
        normX = np.linalg.norm(X)
        # Precompute norms of A if you like, but let's keep it simple:
        norms = np.linalg.norm(A, axis=1)
        dot_prods = np.dot(A, X)  # shape (N,)
        cos_sims = dot_prods / (normX * norms)
        distances = 1 - cos_sims
    elif metric == 'dot':
        # Dot product: larger = more similar, so distance = -dot for sorting ascending
        # Or we can store 'distances' as negative dot product
        dot_prods = np.dot(A, X)  # shape (N,)
        distances = -dot_prods  # so smaller is actually bigger dot
    elif metric == 'manhattan':
        distances = np.sum(np.abs(A - X), axis=1)
    else:
        raise ValueError("Unsupported metric. Choose from 'l2', 'cosine', 'dot', 'manhattan'.")

    # -------------------------------
    # 2) Get the K smallest "distances"
    #    (or largest if it were a raw dot product, but we already
    #     negated for 'dot', so we still do K smallest)
    # -------------------------------
    # 'argpartition' is more efficient than fully sorting
    K = min(K, N)  # If N < K, only N neighbors possible
    partial_indices = np.argpartition(distances, K)[:K]  # shape (K,) unsorted
    # Now sort just those K
    sorted_indices = partial_indices[np.argsort(distances[partial_indices])]

    # This matches GPU flow: result is shape (K,)
    return sorted_indices


# ------------------------------------------------------------------------------------------------
# Your Task 2.1 code here
# ------------------------------------------------------------------------------------------------
def kmeans_cpu(N, D, A, K, max_iter=100):
    """
    Basic CPU K-Means clustering using L2 distance.

    Args:
        N (int): Number of data points.
        D (int): Dimension of each data point.
        A (np.ndarray): Dataset of shape (N, D).
        K (int): Number of clusters.
        max_iter (int): Number of iterations.

    Returns:
        np.ndarray: Cluster labels of shape (N,).
    """
    # Randomly select K points as initial centroids
    centroids = A[np.random.choice(N, K, replace=False)]

    for _ in range(max_iter):
        # Compute distance from each point to each centroid
        distances = np.linalg.norm(A[:, np.newaxis, :] - centroids[np.newaxis, :, :], axis=2)

        # Assign each point to the closest centroid
        labels = np.argmin(distances, axis=1)

        # Update centroids
        for k in range(K):
            members = A[labels == k]
            if len(members) > 0:
                centroids[k] = members.mean(axis=0)

    return labels

# KMeans Function
def kmeans_gpu(N, D, A, K, n_iters):
    """
    Perform KMeans clustering on GPU.

    Args:
        N (int): Number of vectors (data points).å
        D (int): Dimensionality of each vector.
        A (cp.ndarray): Input data matrix of shape (N, D).
        K (int): Number of clusters.
        n_iters (int): Number of iterations for the KMeans algorithm.

    Returns:
        cp.ndarray: Cluster labels for each data point (Result[N]).
        cp.ndarray: Final centroids (K x D).
    """

    centroids = A[cp.random.choice(N, K, replace=False)].copy()  # Initial centroids
    labels = cp.zeros(N, dtype=cp.int32)  # Cluster labels

    # --- CUDA Kernel: Assign points to nearest centroid ---
    kmeans_assign_kernel = cp.RawKernel(r'''
    extern "C" __global__
    void assign_clusters(const float* __restrict__ data,
                         const float* __restrict__ centroids,
                         int* __restrict__ labels,
                         const int n, const int k, const int d) {
        extern __shared__ float shared_centroids[];
        int tid = threadIdx.x;
        int gid = blockIdx.x * blockDim.x + tid;

        // Load centroids into shared memory
        for (int i = tid; i < k * d; i += blockDim.x) {
            shared_centroids[i] = centroids[i];
        }
        __syncthreads();

        if (gid >= n) return;

        float min_dist = 1e20;
        int best_cluster = 0;

        for (int c = 0; c < k; ++c) {
            float dist = 0.0;
            for (int j = 0; j < d; ++j) {
                float diff = data[gid * d + j] - shared_centroids[c * d + j];
                dist += diff * diff;
            }
            if (dist < min_dist) {
                min_dist = dist;
                best_cluster = c;
            }
        }

        labels[gid] = best_cluster;
    }
    ''', 'assign_clusters')

    # --- CUDA Kernel: Accumulate sums for centroid update ---
    accumulate_kernel = cp.RawKernel(r'''
    extern "C" __global__
    void accumulate(const float* __restrict__ data,
                    const int* __restrict__ labels,
                    float* __restrict__ centroids,
                    int* __restrict__ counts,
                    int n, int k, int d) {
        int gid = blockDim.x * blockIdx.x + threadIdx.x;
        if (gid >= n) return;

        int label = labels[gid];
        atomicAdd(&counts[label], 1);

        for (int j = 0; j < d; ++j) {
            atomicAdd(&centroids[label * d + j], data[gid * d + j]);
        }
    }
    ''', 'accumulate')

    # --- KMeans Loop ---
    threads_per_block = 256
    blocks_per_grid = (N + threads_per_block - 1) // threads_per_block
    shared_mem_bytes = K * D * 4  # float32 = 4 bytes

    for _ in range(n_iters):
        # Assign clusters to data points
        kmeans_assign_kernel(
            (blocks_per_grid,), (threads_per_block,),
            (A.ravel(), centroids.ravel(), labels, N, K, D),
            shared_mem=shared_mem_bytes
        )

        # Create buffers for new centroids and counts
        new_centroids = cp.zeros_like(centroids)
        counts = cp.zeros(K, dtype=cp.int32)

        # Accumulate sums for each cluster (updating centroids)
        accumulate_kernel(
            (blocks_per_grid,), (threads_per_block,),
            (A.ravel(), labels, new_centroids.ravel(), counts, N, K, D)
        )

        # Avoid divide-by-zero by setting counts to 1 where they are 0
        counts = cp.where(counts == 0, 1, counts)
        new_centroids /= counts[:, None]

        # Update centroids
        centroids = new_centroids

    # Move results back to CPU
    final_labels = labels.get()  # Cluster labels for each data point (Result[N])

    return final_labels, centroids

def kmeans_cpu(N, D, A, K, max_iter=100, tol=1e-4):
    """
    K-Means algorithm for clustering.
    
    Args:
    - N: Number of data points
    - D: Dimension of each data point
    - A: Dataset (NumPy array of shape (N, D))
    - K: Number of clusters
    - max_iter: Maximum number of iterations (default 100)
    - tol: Convergence tolerance (default 1e-4)

    Returns:
    - Result: A 1D array of length N, with the cluster ID for each data point
    """
    # Step 1: Initialize centroids by randomly selecting K points from A
    centroids = A[np.random.choice(N, K, replace=False)]
    
    # To store the cluster assignment of each point
    cluster_id = np.zeros(N, dtype=int)
    
    for iteration in range(max_iter):
        # Step 2a: Assignment step - assign each point to the closest centroid
        distances = np.zeros((N, K))
        
        for i in range(K):
            # Compute squared Euclidean distance from each point to centroid i
            distances[:, i] = np.linalg.norm(A - centroids[i], axis=1)
        
        # Assign each point to the closest centroid
        new_cluster_id = np.argmin(distances, axis=1)
        
        # Step 2b: Update step - compute the new centroids
        new_centroids = np.array([A[new_cluster_id == i].mean(axis=0) for i in range(K)])
        
        # Check for convergence: If centroids have not changed significantly, stop
        if np.all(np.abs(new_centroids - centroids) < tol):
            print(f'Converged after {iteration + 1} iterations')
            break
        
        # Update centroids and cluster assignments
        centroids = new_centroids
        cluster_id = new_cluster_id
    
    return cluster_id



# You can create any kernel here


# ------------------------------------------------------------------------------------------------
# Your Task 2.2 code here
# ------------------------------------------------------------------------------------------------

# Define the CUDA kernel for approximate nearest neighbor (ANN) distance computation.
# This kernel computes the L2 distance between a single query vector X (of dimension D)
# and each dataset vector in A (N x D) only for a subset of indices (using a sampling strategy).
# For indices that are not selected by the sampling (i.e. idx % sample_rate != 0), we set the distance to a large value.

def our_ann_cpu(N, D, A, X, K_final, cluster_K=50, K1=5, K2=10):
    """
    Approximate Nearest Neighbor (ANN) search.
    
    This function clusters the dataset A (of shape [N, D]) into 'cluster_K' clusters using K-means.
    For the query vector X (shape [D,]), it finds the nearest K1 clusters (using L2 distance between X and cluster centroids),
    then uses our_knn to find the nearest K2 neighbors within each selected cluster.
    Finally, it merges all candidates (K1*K2 in total, if available) and returns the top K_final nearest neighbors.
    
    Args:
        N (int): Number of dataset vectors.
        D (int): Feature dimension.
        A (numpy array): Dataset vectors of shape (N, D).
        X (numpy array): Query vector of shape (D,).
        K_final (int): Number of nearest neighbors to return.
        cluster_K (int): Number of clusters for K-means.
        K1 (int): Number of nearest clusters to consider.
        K2 (int): Number of neighbors to select from each chosen cluster.
        
    Returns:
        numpy array: Indices of the K_final nearest vectors in A.
    """
    # -------------------------------
    # Step 1: Cluster the data using K-means
    # -------------------------------
    # our_kmeans returns the cluster labels for each point (on GPU).
    labels_gpu = kmeans_cpu(N, D, A, cluster_K)
    labels_cpu = cp.asnumpy(labels_gpu)
    A = np.array(A)  # Ensure A is a NumPy array for CPU operations

    # Compute centroids from the clustering results
    centroids = np.zeros((cluster_K, D), dtype=np.float32)
    for k in range(cluster_K):
        indices = np.where(labels_cpu == k)[0]
        if indices.size > 0:
            centroids[k] = np.mean(A[indices], axis=0)
        else:
            centroids[k] = np.zeros(D, dtype=np.float32)

    # -------------------------------
    # Step 2: For the query, select the K1 nearest cluster centroids
    # -------------------------------
    # Compute L2 distance from the query X to each centroid (using CPU implementation)
    centroid_distances = np.array([distance_l2_cpu(X, centroids[k]) for k in range(cluster_K)])
    nearest_cluster_ids = np.argsort(centroid_distances)[:K1]

    # -------------------------------
    # Step 3: Within each selected cluster, find the nearest K2 vectors
    # -------------------------------
    print(f"nearest cluster ids: {nearest_cluster_ids}")
    candidate_indices = []
    for cid in nearest_cluster_ids:
        # Get the indices of all points in A belonging to this cluster
        print(f"cid: {cid} labels cpu {labels_cpu}")
        cluster_member_indices = np.where(labels_cpu == cid)[0]
        print(f"cluster member indices: {cluster_member_indices}")
        if cluster_member_indices.size == 0:
            continue
        cluster_data = A[cluster_member_indices]
        # Run our_knn on the subset (note: our_knn returns indices relative to cluster_data)
        num_members = len(cluster_member_indices)
        if num_members == 0:
            continue

        K2_eff = min(K2, num_members)  # Avoid ValueError
        knn_indices_in_cluster = our_knn(num_members, D, cluster_data, X, K2_eff)
        
        # knn_indices_in_cluster = our_knn(len(cluster_member_indices), D, cluster_data, X, K2)
        # Map the indices back to the original dataset indices
        candidate_indices.extend(cluster_member_indices[knn_indices_in_cluster].tolist())

    candidate_indices = np.array(candidate_indices)
    print(f"cand {candidate_indices}")
    if candidate_indices.size == 0:
        return np.array([])

    # -------------------------------
    # Step 4: Merge candidates and select the top K_final neighbors
    # -------------------------------
    
    candidate_vectors = A[candidate_indices]
    candidate_distances = np.array(
        [distance_l2_cpu(X, candidate_vectors[i]) for i in range(candidate_vectors.shape[0])]
    )
    top_candidate_order = np.argsort(candidate_distances)[:K_final]
    final_indices = candidate_indices[top_candidate_order]

    return final_indices


# ---------------------------------------
# Distance Kernel (L2 for single query)
# ---------------------------------------
distance_kernel_batched = cp.RawModule(code=r'''
extern "C" __global__
void l2_distance_batched(
    const float* X,      // Query vector (size D)
    const float* Y,      // Batch of vectors (size current_N * D)
    float* distances,    // Output distances (size current_N)
    int D                // Dimension of vectors
) {
    extern __shared__ float shared_sum[];
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    const float* y = Y + bid * D;
    float sum = 0.0f;

    for (int i = tid; i < D; i += blockDim.x) {
        if (i < D) {
            float diff = X[i] - y[i];
            sum += diff * diff;
        }
    }

    shared_sum[tid] = sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_sum[tid] += shared_sum[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        distances[bid] = sqrtf(shared_sum[0]);
    }
}
''')

# ---------------------------------------
# Batched KNN (single-query version)
# ---------------------------------------
def our_knn_gpu_batched(A, X, K, metric="l2"):
    """
    Compute K nearest neighbors for each query in X from dataset A using batched L2 distance.

    Args:
        A (cp.ndarray): Dataset of shape (N, D)
        X (cp.ndarray): Queries of shape (Q, D)
        K (int): Number of nearest neighbors
        metric (str): Distance metric ("l2" supported)

    Returns:
        cp.ndarray: Indices of nearest neighbors of shape (Q, K)
    """
    A = cp.asarray(A, dtype=cp.float32)  # (N, D)
    X = cp.asarray(X, dtype=cp.float32)  # (Q, D)
    if X.ndim == 1:
        X = X.reshape(1, -1)

    assert A.shape[1] == X.shape[1], "Feature dimensions must match"
    if metric == "l2":
        dists = cp.linalg.norm(A[None, :, :] - X[:, None, :], axis=2)  # (Q, N)
    else:
        raise ValueError("Only 'l2' distance is supported in this version.")

    return cp.argpartition(dists, K, axis=1)[:, :K]  # (Q, K)

# ---------------------------------------
# KMeans Kernel-based Implementation
# ---------------------------------------
def compile_kernels():
    assign_kernel = cp.RawKernel(r'''
    extern "C" __global__
    void assign_clusters(const float* __restrict__ data,
                         const float* __restrict__ centroids,
                         int* __restrict__ labels,
                         const int n, const int k, const int d) {
        int tid = blockDim.x * blockIdx.x + threadIdx.x;
        if (tid >= n) return;

        float min_dist = 1e20f;
        int best_cluster = 0;

        for (int c = 0; c < k; ++c) {
            float dist = 0.0f;
            for (int j = 0; j < d; ++j) {
                float diff = data[tid * d + j] - centroids[c * d + j];
                dist += diff * diff;
            }
            if (dist < min_dist) {
                min_dist = dist;
                best_cluster = c;
            }
        }

        labels[tid] = best_cluster;
    }
    ''', 'assign_clusters')

    accumulate_kernel = cp.RawKernel(r'''
    extern "C" __global__
    void accumulate(const float* __restrict__ data,
                    const int* __restrict__ labels,
                    float* __restrict__ centroids,
                    int* __restrict__ counts,
                    int n, int k, int d) {
        int tid = blockDim.x * blockIdx.x + threadIdx.x;
        if (tid >= n) return;

        int label = labels[tid];
        atomicAdd(&counts[label], 1);

        for (int j = 0; j < d; ++j) {
            atomicAdd(&centroids[label * d + j], data[tid * d + j]);
        }
    }
    ''', 'accumulate')

    return assign_kernel, accumulate_kernel

def kmeans_gpu_kernel(A, K, n_iters=100, tol=1e-4, batch_size=1024, verbose=True):
    N, D = A.shape
    A = cp.asarray(A, dtype=cp.float32)
    centroids = A[cp.random.choice(N, K, replace=False)].copy()
    labels = cp.empty(batch_size, dtype=cp.int32)

    assign_kernel, accumulate_kernel = compile_kernels()
    threads_per_block = 256
    blocks = (batch_size + threads_per_block - 1) // threads_per_block

    for i in tqdm(range(n_iters), desc='MiniBatch GPU KMeans', disable=not verbose):
        idx = cp.random.choice(N, batch_size, replace=False)
        A_batch = A[idx]
        prev_centroids = centroids.copy()

        assign_kernel((blocks,), (threads_per_block,),
                      (A_batch.ravel(), centroids.ravel(), labels, batch_size, K, D))

        new_centroids = cp.zeros((K, D), dtype=cp.float32)
        counts = cp.zeros(K, dtype=cp.int32)

        accumulate_kernel((blocks,), (threads_per_block,),
                          (A_batch.ravel(), labels, new_centroids.ravel(), counts, batch_size, K, D))

        cp.cuda.Device().synchronize()
        counts = cp.where(counts == 0, 1, counts)
        new_centroids /= counts[:, None]

        alpha = 1.0 / (i + 1)
        centroids = (1 - alpha) * centroids + alpha * new_centroids

        shift = cp.linalg.norm(new_centroids - prev_centroids)
        if shift < tol:
            if verbose:
                print(f'Converged at iteration {i+1} with shift={shift.item():.6f}')
            break

    return labels, centroids

# ---------------------------------------
# ANN Class
# ---------------------------------------
class GPU_ANN:
    def __init__(self, n_clusters=1024, n_probes=8, batch_size=4096, metric="l2"):
        self.n_clusters = n_clusters
        self.n_probes = n_probes
        self.batch_size = batch_size
        self.metric = metric
        self.cluster_centers = None
        self.data_gpu = None
        self.cluster_to_indices = None

    def index(self, data_gpu):
        self.data_gpu = data_gpu
        N, D = data_gpu.shape
        _, self.cluster_centers = kmeans_gpu_kernel(data_gpu, self.n_clusters, n_iters=20, tol=1e-4)

        cluster_ids = cp.zeros(N, dtype=cp.int32)
        for i in range(N):
            cluster_ids[i] = our_knn_gpu_batched(self.cluster_centers, data_gpu[i], 1)[0]

        self.cluster_to_indices = []
        for i in range(self.n_clusters):
            self.cluster_to_indices.append(cp.where(cluster_ids == i)[0])

    def query(self, queries_gpu, k=10):
        N_queries, D = queries_gpu.shape
        all_indices = []

        # 1. Get top-n_probes clusters for all queries (batched)
        probe_clusters = our_knn_gpu_batched(self.cluster_centers, queries_gpu, self.n_probes)  # (Q, n_probes)

        for i in range(0, N_queries, self.batch_size):
            batch_start = i
            batch_end = min(i + self.batch_size, N_queries)
            current_batch = queries_gpu[batch_start:batch_end]

            batch_candidates = []
            for j in range(batch_start, batch_end):
                clusters = probe_clusters[j]
                candidates = cp.concatenate([self.cluster_to_indices[int(c)] for c in clusters])
                batch_candidates.append(candidates)

            batch_results = []
            for j, candidates in enumerate(batch_candidates):
                if len(candidates) == 0:
                    batch_results.append(cp.array([], dtype=cp.int32))
                    continue
                idx = our_knn_gpu_batched(self.data_gpu[candidates], current_batch[j - batch_start], min(k, len(candidates)))
                batch_results.append(candidates[idx])

            all_indices.extend(batch_results)

        return cp.vstack(all_indices)
    


# ---------------------------------------
# 
# ---------------------------------------
from collections import defaultdict

class GPULSH:
    def __init__(self, input_dim, num_tables=5, hash_size=10):
        self.input_dim = input_dim
        self.L = num_tables         # Number of hash tables
        self.k = hash_size          # Number of hyperplanes per table

        # Random hyperplanes: shape (L, k, d)
        self.planes = cp.random.randn(self.L, self.k, self.input_dim)

        # CPU-side hash tables for mapping signatures to vector indices
        self.hash_tables = [defaultdict(list) for _ in range(self.L)]

        # Store data vectors for querying
        self.data_vectors = None

    def _compute_signatures(self, vectors):
        N = vectors.shape[0]
        signatures = []

        for l in range(self.L):
            projection = cp.dot(vectors, self.planes[l].T)  # Shape: (N, k)
            binary = (projection >= 0).astype(cp.uint8)
            signatures.append(binary.get())  # Move to CPU for hashing
        return signatures

    def index(self, data_np):
        self.data_vectors = cp.asarray(data_np)
        signatures = self._compute_signatures(self.data_vectors)

        for i, vec in enumerate(data_np):
            for l in range(self.L):
                key = tuple(signatures[l][i])
                self.hash_tables[l][key].append(i)

    def query(self, query_np, top_k=5):
        query_vec = cp.asarray(query_np).reshape(1, -1)
        signatures = self._compute_signatures(query_vec)

        candidate_set = set()
        for l in range(self.L):
            key = tuple(signatures[l][0])
            candidate_set.update(self.hash_tables[l].get(key, []))

        if not candidate_set:
            return np.array([]), np.array([])

        candidates = self.data_vectors[list(candidate_set)]
        dot = cp.dot(query_vec, candidates.T)
        norms = cp.linalg.norm(query_vec) * cp.linalg.norm(candidates, axis=1)
        similarity = (dot / norms).flatten()

        topk_idx = cp.asnumpy(cp.argsort(-similarity))[:top_k]
        topk_indices = np.array(list(candidate_set))[topk_idx]

        return topk_indices, cp.asnumpy(similarity[topk_idx])
    
    # Example usage
    np.random.seed(0)
    cp.random.seed(0)

    # Generate 1000 random 128-dimensional vectors
    data = np.random.randn(100000, 128)

    # Initialize and index with LSH
    lsh = GPULSH(input_dim=128, num_tables=10, hash_size=10)
    lsh.index(data)

    # Query with a new random vector
    query = np.random.randn(128)
    indices, sims = lsh.query(query, top_k=10)

    # Display results
    print("Top-5 indices:", indices)
    print("Similarities:", sims)


code = """
#include <cub/cub.cuh>
#include <climits>
#include <stdio.h>
#include <stdlib.h>

template <int BLOCK_THREADS, int ITEMS_PER_THREAD, typename T>
__global__ void top_k_kernel(const T *input, T *output, int K, int current_input_size) {
    typedef cub::BlockRadixSort<T, BLOCK_THREADS, ITEMS_PER_THREAD> BlockRadixSort;
    __shared__ typename BlockRadixSort::TempStorage temp_storage;

    const int tid = threadIdx.x;
    const int block_id = blockIdx.x;
    const int chunk_size = BLOCK_THREADS * ITEMS_PER_THREAD;
    const int block_start = block_id * chunk_size;

    T items[ITEMS_PER_THREAD];
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        const int idx = block_start + tid + i * BLOCK_THREADS;
        items[i] = (idx < current_input_size) ? input[idx] : T(INT_MIN);
    }

    BlockRadixSort(temp_storage).SortDescending(items);

    __shared__ T shared_sorted[BLOCK_THREADS * ITEMS_PER_THREAD];
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        const int pos = tid + i * BLOCK_THREADS;
        if (pos < chunk_size) shared_sorted[pos] = items[i];
    }
    __syncthreads();

    for (int i = tid; i < K; i += BLOCK_THREADS) {
        if (i < K) output[block_id * K + i] = shared_sorted[i];
    }
}

template <typename T>
void launch_top_k(const T *d_input, T *d_output, int n, int K, cudaStream_t stream = 0) {
    const int BLOCK_THREADS = 256;
    const int ITEMS_PER_THREAD = 4;
    const int CHUNK_SIZE = BLOCK_THREADS * ITEMS_PER_THREAD;

    if (K > CHUNK_SIZE) {
        fprintf(stderr, "Error: K must be <= %d\\n", CHUNK_SIZE);
        exit(1);
    }

    T *d_current_input, *d_current_output;
    cudaMalloc(&d_current_input, n * sizeof(T));
    cudaMalloc(&d_current_output, n * sizeof(T));
    cudaMemcpyAsync(d_current_input, d_input, n * sizeof(T), cudaMemcpyDeviceToDevice, stream);

    int current_size = n;
    while (current_size > K) {
        const int num_blocks = (current_size + CHUNK_SIZE - 1) / CHUNK_SIZE;
        top_k_kernel<BLOCK_THREADS, ITEMS_PER_THREAD, T><<<num_blocks, BLOCK_THREADS, 0, stream>>>(
            d_current_input, d_current_output, K, current_size);
        std::swap(d_current_input, d_current_output);
        current_size = num_blocks * K;
    }

    cudaMemcpyAsync(d_output, d_current_input, K * sizeof(T), cudaMemcpyDeviceToDevice, stream);
    cudaFree(d_current_input);
    cudaFree(d_current_output);
}

int main() {
    const int n = 1000000;
    const int K = 10;
    int *h_input = new int[n];
    int *h_output = new int[K];

    // Initialize input
    for (int i = 0; i < n; ++i) h_input[i] = rand() % 1000000;

    int *d_input, *d_output;
    cudaMalloc(&d_input, n * sizeof(int));
    cudaMalloc(&d_output, K * sizeof(int));
    cudaMemcpy(d_input, h_input, n * sizeof(int), cudaMemcpyHostToDevice);

    launch_top_k(d_input, d_output, n, K);

    // Synchronize to ensure computation finishes
    cudaDeviceSynchronize();

    cudaMemcpy(h_output, d_output, K * sizeof(int), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();

    // Print output
    for (int i = 0; i < K; ++i) {
        printf("%d\\n", h_output[i]);
    }

    // Force output flush
    fflush(stdout);

    // Cleanup
    cudaFree(d_input);
    cudaFree(d_output);
    delete[] h_input;
    delete[] h_output;

    return 0;
}
}
"""

with open("top_k.cu", "w") as f:
    f.write(code)
    
# ------------------------------------------------------------------------------------------------
# Test your code here
# ------------------------------------------------------------------------------------------------

# Example
def test_kmeans():
    N, D, A, K = testdata_kmeans("")
    kmeans_result = our_kmeans(N, D, A, K)
    print(kmeans_result)

def test_knn():
    N, D, A, X, K = testdata_knn("")
    # knn_result = our_knn(N, D, A, X, K)
    knn_result = our_knn(N, D, A, X, K)

    print("Shape of kNN indices:", knn_result.shape)  # Expected: (M, K)
    print("First query's nearest neighbors:", knn_result[0])
    # print(knn_result)
    
def test_ann():
    N, D, A, X, K = testdata_ann("")
    ann_result = our_ann(N, D, A, X, K)
    print(ann_result)
    
def recall_rate(list1, list2):
    """
    Calculate the recall rate of two lists
    list1[K]: The top K nearest vectors ID
    list2[K]: The top K nearest vectors ID
    """
    return len(set(list1) & set(list2)) / len(list1)

def test_compare_knn_ann():
    N, D, A, X, K = testdata_ann("")
    ann_result = ann_torch(N, D, A, X, K)
    print("^^^^^")
    print(ann_result)
    # N, D, A, X, K = testdata_knn("")
    print("****")
    knn_result = knn_torch(N, D, A, X, K)
    print(knn_result)
    print(recall_rate(knn_result, ann_result))

if __name__ == "__main__":
    print("here")
    # test_compare_knn_ann()

