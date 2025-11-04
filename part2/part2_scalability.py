import h5py
import numpy as np
import time
import matplotlib.pyplot as plt
import faiss
import os
from tqdm import tqdm
import pickle 
import argparse

def save_results(results, filename='hnsw_benchmark_results.pkl'):
    """Save benchmark results to a file for later use"""
    with open(filename, 'wb') as f:
        pickle.dump(results, f)
    print(f"Results saved to {filename}")

def load_results(filename='hnsw_benchmark_results.pkl'):
    """Load benchmark results from a file"""
    with open(filename, 'rb') as f:
        results = pickle.load(f)
    print(f"Results loaded from {filename}")
    return results

def load_dataset(file_path):
    """Load dataset from HDF5 file with flexible key detection"""
    with h5py.File(file_path, 'r') as f:
        print(f"Available keys in {file_path}: {list(f.keys())}")
        
        # Load training/database vectors
        train = None
        possible_train_keys = ['train', 'database', 'base', 'vectors', 'train_data']
        for key in possible_train_keys:
            if key in f:
                train = np.array(f[key][:]).astype('float32')
                print(f"Found training data under key: '{key}'")
                break
        
        if train is None:
            print(f"Could not find training data in {file_path}")
            return None, None, None
        
        # Load query vectors
        query = None
        possible_query_keys = ['query', 'test', 'queries', 'query_data']
        for key in possible_query_keys:
            if key in f:
                query = np.array(f[key][:]).astype('float32')
                print(f"Found query data under key: '{key}'")
                break
        
        if query is None:
            print(f"Could not find query data in {file_path}")
            return None, None, None
        
        # Load ground truth (optional)
        ground_truth = None
        possible_gt_keys = ['neighbors', 'ground_truth', 'gt']
        for key in possible_gt_keys:
            if key in f:
                ground_truth = np.array(f[key][:])
                print(f"Found ground truth data under key: '{key}'")
                break
        
        return train, query, ground_truth

def compute_ground_truth(train_data, query_data, k=1):
    """Compute exact nearest neighbors using brute force search"""
    print("Computing ground truth with brute force search...")
    d = train_data.shape[1]
    index = faiss.IndexFlatL2(d)
    index.add(train_data)
    _, ground_truth = index.search(query_data, k)
    return ground_truth

def evaluate_hnsw(train_data, query_data, ground_truth, M, ef_construction=200, ef_search=200):
    """Evaluate HNSW performance with given parameters"""
    
    # Create HNSW index
    d = train_data.shape[1]
    index = faiss.IndexHNSWFlat(d, M)
    index.hnsw.efConstruction = ef_construction
    index.hnsw.efSearch = ef_search
    
    print(f"Building HNSW index (M={M}, efConstruction={ef_construction})...")
    
    # Measure index build time
    start_time = time.time()
    index.add(train_data)
    build_time = time.time() - start_time
    
    print(f"Index built in {build_time:.2f} seconds")
    
    # Measure query time and calculate QPS
    print(f"Querying index (efSearch={ef_search})...")
    start_time = time.time()
    _, predicted_indices = index.search(query_data, 1)
    query_time = time.time() - start_time
    qps = len(query_data) / query_time
    
    # Calculate Recall@1
    correct_predictions = 0
    for i in range(len(query_data)):
        if predicted_indices[i, 0] == ground_truth[i, 0]:
            correct_predictions += 1
    
    recall = correct_predictions / len(query_data)
    
    print(f"QPS: {qps:.2f}, Recall@1: {recall:.4f}, Build Time: {build_time:.2f}s")
    
    return {
        'build_time': build_time,
        'qps': qps,
        'recall': recall
    }

def benchmark_hnsw_datasets():
    """Main benchmarking function for Part 2"""
    
    # Dataset files to test (update paths as needed)
    dataset_files = [
        "../dataset/coco-i2i-512-angular.hdf5",         # 113k points
        "../dataset/fashion-mnist-784-euclidean.hdf5",  # 60k points
        "../dataset/glove-25-angular.hdf5",             # 1.1M points  
        "../dataset/lastfm-64-dot.hdf5",                 # 292k points
        # "sift-128-euclidean.hdf5"
    ]
    
    # M values to test as required by assignment
    M_values = [4, 8, 12, 24, 48]
    
    # HNSW parameters (tune these for your datasets)
    ef_construction = 200
    ef_search = 200
    
    # Store results
    results = {}
    
    for file_path in dataset_files:
        if not os.path.exists(file_path):
            print(f"Dataset {file_path} not found, skipping...")
            continue
            
        dataset_name = os.path.basename(file_path).split('.')[0]
        print(f"\n{'='*50}")
        print(f"Processing dataset: {dataset_name}")
        print(f"{'='*50}")
        
        # Load dataset
        train_data, query_data, ground_truth = load_dataset(file_path)
        
        if train_data is None or query_data is None:
            print(f"Failed to load dataset {dataset_name}, skipping...")
            continue
        
        print(f"Dataset size: {train_data.shape[0]} training vectors, {query_data.shape[0]} query vectors")
        print(f"Vector dimension: {train_data.shape[1]}")
        
        # Compute ground truth if not provided
        if ground_truth is None:
            ground_truth = compute_ground_truth(train_data, query_data)
        
        # Initialize results for this dataset
        results[dataset_name] = {
            'size': len(train_data),
            'dimension': train_data.shape[1],
            'performance': {}
        }
        
        # Test each M value
        print(f"\nTesting M values: {M_values}")
        for M in tqdm(M_values, desc=f"Testing {dataset_name}"):
            print(f"\n--- Testing M={M} ---")
            
            try:
                perf = evaluate_hnsw(train_data, query_data, ground_truth, 
                                   M, ef_construction, ef_search)
                results[dataset_name]['performance'][M] = perf
                
            except Exception as e:
                print(f"Error testing M={M}: {e}")
                results[dataset_name]['performance'][M] = {
                    'build_time': float('inf'),
                    'qps': 0,
                    'recall': 0
                }
    
    return results

def plot_results(results):
    """Create plots for Part 2 deliverables matching Part 1 style"""
    
    # Dataset configuration matching images exactly - only 4 datasets
    dataset_config = {
        'coco-i2i-512-angular': {'color': '#1f77b4', 'marker': 'o', 'label': 'coco-i2i-512-angular (size: 113,287)'},
        'fashion-mnist-784-euclidean': {'color': '#d62728', 'marker': 's', 'label': 'fashion-mnist-784-euclidean (size: 60,000)'},
        'glove-25-angular': {'color': '#2ca02c', 'marker': '^', 'label': 'glove-25-angular (size: 1,183,514)'},
        'lastfm-64-dot': {'color': '#ff7f0e', 'marker': 'D', 'label': 'lastfm-64-dot (size: 292,385)'}
    }
    
    plt.rcParams.update({
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 14,
        "legend.fontsize": 10,
    })
    
    # Only process the 4 datasets we want
    datasets_to_plot = ['coco-i2i-512-angular', 'fashion-mnist-784-euclidean', 
                       'glove-25-angular', 'lastfm-64-dot']
    
    # ===== Plot 1: QPS vs 1-Recall@1 =====
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    
    for dataset_name in datasets_to_plot:
        if dataset_name not in results or not results[dataset_name]['performance']:
            continue
        
        config = dataset_config[dataset_name]
        data = results[dataset_name]
        
        # Sort M values in descending order (48, 24, 12, 8, 4) to match image
        M_values = sorted(data['performance'].keys(), reverse=True)
        recalls = [data['performance'][M]['recall'] for M in M_values]
        one_minus_recalls = [1 - recall for recall in recalls]
        qps_values = [data['performance'][M]['qps'] for M in M_values]
        
        label = config['label']
        
        # Plot QPS vs 1-Recall@1
        ax1.plot(one_minus_recalls, qps_values, marker=config['marker'], color=config['color'],
                label=label, linewidth=2, markersize=8, markeredgewidth=1.5)
        
        # Annotate with M values
        for i, (x, y, m) in enumerate(zip(one_minus_recalls, qps_values, M_values)):
            # Smart offset to avoid overlaps
            if dataset_name == 'fashion-mnist-784-euclidean':
                offset_y = -15 if i < 2 else 10
            elif dataset_name == 'lastfm-64-dot':
                offset_y = 15 if i < 2 else -10
            elif dataset_name == 'coco-i2i-512-angular':
                offset_y = 10 if i < 3 else -15
            else:  # glove-25-angular
                offset_y = -15 if i < 2 else 10
            
            ax1.annotate(f'M={m}', (x, y),
                        xytext=(8, offset_y), textcoords='offset points',
                        fontsize=9, ha='left', va='center',
                        bbox=dict(boxstyle="round,pad=0.3", fc="white",
                                 ec="gray", alpha=0.8, linewidth=0.5))
    
    ax1.set_title('QPS vs 1-Recall@1 for Different Dataset Sizes', fontsize=15, pad=15)
    ax1.set_xlabel('1-Recall@1', fontsize=13)
    ax1.set_ylabel('Queries Per Second (QPS)', fontsize=13)
    ax1.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    
    # Set exact axis limits to match image style
    ax1.set_xlim(left=0.0, right=0.40)
    ax1.set_ylim(bottom=10000, top=80000)
    
    # Set x-axis ticks (every 0.05)
    ax1.set_xticks([0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40])
    ax1.tick_params(axis='x', labelsize=11)
    
    # Set y-axis ticks (every 10,000)
    ax1.set_yticks([10000, 20000, 30000, 40000, 50000, 60000, 70000, 80000])
    ax1.tick_params(axis='y', labelsize=11)
    
    # Format y-axis
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x):,}'))
    
    ax1.legend(loc='best', frameon=True, fancybox=True, shadow=True)
    
    plt.tight_layout()
    plt.savefig('part2_scalability_qps.png', dpi=300, bbox_inches='tight')
    print("Saved 'part2_scalability_qps.png'")
    plt.close()
    
    # ===== Plot 2: Build Time vs 1-Recall@1 =====
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    
    for dataset_name in datasets_to_plot:
        if dataset_name not in results or not results[dataset_name]['performance']:
            continue
        
        config = dataset_config[dataset_name]
        data = results[dataset_name]
        
        # Sort M values in descending order
        M_values = sorted(data['performance'].keys(), reverse=True)
        recalls = [data['performance'][M]['recall'] for M in M_values]
        one_minus_recalls = [1 - recall for recall in recalls]
        build_times = [data['performance'][M]['build_time'] for M in M_values]
        
        label = config['label']
        
        # Plot Build Time vs 1-Recall@1
        ax2.plot(one_minus_recalls, build_times, marker=config['marker'], color=config['color'],
                label=label, linewidth=2, markersize=8, markeredgewidth=1.5)
        
        # Annotate with M values
        for i, (x, y, m) in enumerate(zip(one_minus_recalls, build_times, M_values)):
            # Smart offset to avoid overlaps
            if dataset_name == 'glove-25-angular':
                offset_y = 10 if i < 2 else -15
            elif dataset_name == 'coco-i2i-512-angular':
                offset_y = 10 if i < 3 else -15
            elif dataset_name == 'fashion-mnist-784-euclidean':
                offset_y = -15 if i < 2 else 10
            elif dataset_name == 'lastfm-64-dot':
                offset_y = 15 if i < 2 else -10
            else:
                offset_y = 10
            
            ax2.annotate(f'M={m}', (x, y),
                        xytext=(8, offset_y), textcoords='offset points',
                        fontsize=9, ha='left', va='center',
                        bbox=dict(boxstyle="round,pad=0.3", fc="white",
                                 ec="gray", alpha=0.8, linewidth=0.5))
    
    ax2.set_title('Index Build Time vs 1-Recall@1 for Different Dataset Sizes', fontsize=15, pad=15)
    ax2.set_xlabel('1-Recall@1', fontsize=13)
    ax2.set_ylabel('Index Build Time (seconds)', fontsize=13)
    ax2.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    
    # Set exact axis limits to match image style
    ax2.set_xlim(left=0.0, right=0.45)
    ax2.set_ylim(bottom=0, top=65)
    
    # Set x-axis ticks (major ticks every 0.1)
    ax2.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax2.tick_params(axis='x', labelsize=11)
    
    # Set y-axis ticks (every 10 seconds up to 65)
    ax2.set_yticks([0, 10, 20, 30, 40, 50, 60])
    ax2.tick_params(axis='y', labelsize=11)
    
    ax2.legend(loc='best', frameon=True, fancybox=True, shadow=True)
    
    plt.tight_layout()
    plt.savefig('part2_scalability_buildtime.png', dpi=300, bbox_inches='tight')
    print("Saved 'part2_scalability_buildtime.png'")
    plt.close()
    
    # Print summary statistics
    print("\n" + "="*60)
    print("BENCHMARK SUMMARY")
    print("="*60)
    for dataset_name in datasets_to_plot:
        if dataset_name not in results:
            continue
        data = results[dataset_name]
        print(f"\n{dataset_name}:")
        print(f"  Dataset size: {data['size']:,} vectors")
        print(f"  Dimension: {data['dimension']}")
        
        if data['performance']:
            best_recall = max(data['performance'][M]['recall'] for M in data['performance'])
            best_qps = max(data['performance'][M]['qps'] for M in data['performance'])
            fastest_build = min(data['performance'][M]['build_time'] for M in data['performance'])
            
            print(f"  Best Recall@1: {best_recall:.4f}")
            print(f"  Best QPS: {best_qps:.0f}")
            print(f"  Fastest Build Time: {fastest_build:.2f}s")

def main():
    """Main function with command line argument support"""
    parser = argparse.ArgumentParser(description='HNSW Part 2: Dataset Scalability Benchmarking')
    parser.add_argument('--plot-only', action='store_true', 
                        help='Skip benchmarking and plot from saved results')
    args = parser.parse_args()
    
    print("HNSW Part 2: Benchmarking with Different Dataset Sizes")
    print("="*60)
    
    if args.plot_only:
        print("Loading results from file...")
        results = load_results()
    else:
        print("Running benchmarks...")
        results = benchmark_hnsw_datasets()
        save_results(results)
    
    # Create plots
    if results:
        plot_results(results)
        print("\nPart 2 benchmarking complete!")
    else:
        print("No results to plot.")

if __name__ == "__main__":
    main()
