import faiss
import numpy as np
import time
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors

def read_fvecs(file_path):
    """Read .fvecs file format"""
    with open(file_path, 'rb') as f:
        data = np.fromfile(f, dtype=np.float32)
        d = data.view(np.int32)[0]
        return data.reshape(-1, d + 1)[:, 1:]

def compute_exact_neighbors(train_vectors, test_vectors, k=1):
    """Compute exact nearest neighbors for recall calculation"""
    print("Computing exact nearest neighbors...")
    nn = NearestNeighbors(n_neighbors=k, algorithm='brute', n_jobs=-1)
    nn.fit(train_vectors)
    _, exact_indices = nn.kneighbors(test_vectors)
    return exact_indices

def evaluate_hnsw(train_vectors, test_vectors, M=32, efSearch_values=[10, 50, 100, 200], exact_indices=None):
    results = []
    
    # Compute exact neighbors once if not provided
    if exact_indices is None:
        exact_indices = compute_exact_neighbors(train_vectors, test_vectors, k=1)
    
    for efSearch in efSearch_values:
        print(f"Evaluating HNSW with M={M}, efSearch={efSearch}")
        
        # Create index
        d = train_vectors.shape[1]
        index = faiss.IndexHNSWFlat(d, M)
        index.hnsw.efConstruction = 200
        index.hnsw.efSearch = efSearch
        
        # Add vectors
        print(f"  Building index...")
        index.add(train_vectors)
        
        # Query - warm up
        _ = index.search(test_vectors[:10], 1)
        
        # Actual query timing
        start_time = time.time()
        distances, indices = index.search(test_vectors, 1)
        query_time = time.time() - start_time
        
        # Calculate metrics
        qps = len(test_vectors) / query_time
        
        # Calculate recall
        recall = np.mean(indices[:, 0] == exact_indices[:, 0])
        
        results.append((recall, qps, efSearch))
        print(f"  Recall: {recall:.4f}, QPS: {qps:.2f}")
    
    return results

def evaluate_lsh(train_vectors, test_vectors, nbits_values=[32, 64, 512, 768], exact_indices=None):
    results = []
    
    # Compute exact neighbors once if not provided
    if exact_indices is None:
        exact_indices = compute_exact_neighbors(train_vectors, test_vectors, k=1)
    
    for nbits in nbits_values:
        print(f"Evaluating LSH with nbits={nbits}")
        
        # Create index
        d = train_vectors.shape[1]
        index = faiss.IndexLSH(d, nbits)
        
        # Train and add vectors
        print(f"  Building index...")
        index.train(train_vectors)
        index.add(train_vectors)
        
        # Query - warm up
        _ = index.search(test_vectors[:10], 1)
        
        # Actual query timing
        start_time = time.time()
        distances, indices = index.search(test_vectors, 1)
        query_time = time.time() - start_time
        
        # Calculate metrics
        qps = len(test_vectors) / query_time
        
        # Calculate recall
        recall = np.mean(indices[:, 0] == exact_indices[:, 0])
        
        results.append((recall, qps, nbits))
        print(f"  Recall: {recall:.4f}, QPS: {qps:.2f}")
    
    return results

def plot_results(hnsw_results, lsh_results):
    # Set style to match the reference plot
    plt.rcParams.update({
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 14,
        "legend.fontsize": 10,
        "figure.dpi": 100,
    })
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Convert to 1 - recall for the x-axis
    hnsw_recalls, hnsw_qps, hnsw_params = zip(*hnsw_results)
    lsh_recalls, lsh_qps, lsh_params = zip(*lsh_results)
    hnsw_x = [1.0 - r for r in hnsw_recalls]
    lsh_x = [1.0 - r for r in lsh_recalls]

    # Plot HNSW with blue circles
    ax.plot(hnsw_x, hnsw_qps, 'o-', color='#1f77b4', label='HNSW (M=32)', 
            linewidth=2, markersize=8, markeredgewidth=1.5)
    
    # Annotate HNSW points
    for (x, qps, p) in zip(hnsw_x, hnsw_qps, hnsw_params):
        ax.annotate(f'efSearch={p}', (x, qps), 
                   xytext=(8, 8), textcoords='offset points', 
                   fontsize=9, ha='left',
                   bbox=dict(boxstyle="round,pad=0.3", fc="white", 
                            ec="gray", alpha=0.8, linewidth=0.5))

    # Plot LSH with orange squares
    ax.plot(lsh_x, lsh_qps, 's-', color='#ff7f0e', label='LSH', 
            linewidth=2, markersize=8, markeredgewidth=1.5)
    
    # Annotate LSH points
    for (x, qps, p) in zip(lsh_x, lsh_qps, lsh_params):
        ax.annotate(f'nbits={p}', (x, qps), 
                   xytext=(8, 8), textcoords='offset points', 
                   fontsize=9, ha='left',
                   bbox=dict(boxstyle="round,pad=0.3", fc="white", 
                            ec="gray", alpha=0.8, linewidth=0.5))

    ax.set_xlabel('1-Recall@1', fontsize=13)
    ax.set_ylabel('Queries Per Second (QPS)', fontsize=13)
    ax.set_title('HNSW vs LSH: QPS vs 1-Recall@1', fontsize=15, pad=15)
    
    # Add grid
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    
    # Format y-axis to show values in thousands if needed
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x):,}' if x >= 1000 else f'{int(x)}'))
    
    # Set axis limits with some padding
    ax.set_xlim(left=-0.02, right=max(max(hnsw_x), max(lsh_x)) * 1.05)
    ax.set_ylim(bottom=0, top=max(max(hnsw_qps), max(lsh_qps)) * 1.1)
    
    # Place legend in top-right
    ax.legend(loc='upper right', frameon=True, fancybox=True, shadow=True)
    
    plt.tight_layout()
    plt.savefig('part1_hnsw_vs_lsh.png', dpi=300, bbox_inches='tight')
    print(f"\nPlot saved as 'part1_hnsw_vs_lsh.png'")
    plt.close()

def main():
    # Load dataset
    print("Loading SIFT dataset...")
    train_vectors = read_fvecs('sift/sift_base.fvecs')
    test_vectors = read_fvecs('sift/sift_query.fvecs')
    
    # Use full dataset for accurate results
    # If computation is too slow, you can uncomment the lines below to use subsets
    # train_vectors = train_vectors[:100000]  # 100K vectors
    # test_vectors = test_vectors[:1000]      # 1K queries
    
    print(f"Using {len(train_vectors)} training vectors and {len(test_vectors)} test vectors")
    
    # Compute exact neighbors once (used by both HNSW and LSH)
    print("\nComputing exact nearest neighbors (this may take a while)...")
    exact_indices = compute_exact_neighbors(train_vectors, test_vectors, k=1)
    
    print("\nEvaluating HNSW...")
    hnsw_results = evaluate_hnsw(train_vectors, test_vectors, M=32, 
                                  efSearch_values=[10, 50, 100, 200], 
                                  exact_indices=exact_indices)
    
    print("\nEvaluating LSH...")
    lsh_results = evaluate_lsh(train_vectors, test_vectors, 
                                nbits_values=[32, 64, 512, 768],
                                exact_indices=exact_indices)
    
    print("\nPlotting results...")
    plot_results(hnsw_results, lsh_results)
    
    print("\nPart 1 Complete! Check 'part1_hnsw_vs_lsh.png' for the plot.")

if __name__ == "__main__":
    main()