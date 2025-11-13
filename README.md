# Graph Coloring with Hyperheuristics and GNN

This project implements two complementary approaches to solve the **NP-hard graph coloring problem**:

1. **GNN-Based Approach** (`gnn_coloring_implementation.ipynb`) - Uses PyTorch Graph Neural Networks for supervised learning on vertex ordering
2. **Hyperheuristic Approach** (`HyperHeuristique.ipynb`) - Uses a genetic algorithm to evolve custom coloring heuristics

## Project Overview

### The Graph Coloring Problem

Given an undirected graph G = (V, E), the goal is to assign a color to each vertex in V such that:
- No two adjacent vertices have the same color
- The total number of colors used is minimized

The minimum number of colors needed is called the **chromatic number** χ(G). This is an NP-hard problem with no known polynomial-time solution for arbitrary graphs.

### Two Solution Approaches

#### 1. Graph Neural Network (GNN) Approach
The GNN approach uses **supervised learning** to predict the optimal vertex ordering for coloring:
- Learns edge classification to determine optimal vertex ordering
- Uses PyTorch Geometric with graph convolutional layers (GCN/SAGE)
- Applies genetic algorithms to further refine the learned model
- Includes both sequential and parallel coloring implementations

**Key Components:**
- Graph I/O functions (Matrix Market, DIMACS formats)
- GNN architecture for edge classification
- Genetic algorithm optimization
- Performance visualization and analysis

#### 2. Hyperheuristic Approach
The hyperheuristic framework evolves a population of **custom coloring heuristics**:
- Each heuristic combines greedy coloring with tabu search
- Parameterized by weights for degree, saturation, and conflict metrics
- Uses a genetic algorithm to evolve heuristic parameters across generations
- Maintains an elite population of best heuristics

**Key Components:**
- `ColoringHeuristic` class with configurable parameters
- Tabu search for local optimization
- Genetic algorithm for hyper-parameter evolution
- Support for DIMACS graph format

## Requirements

### Dependencies
- Python 3.7+
- PyTorch
- PyTorch Geometric
- NetworkX
- NumPy
- SciPy
- Matplotlib
- Pandas
- Scikit-learn
- tqdm

### Installation

Install the required packages:

```bash
pip install torch torch-geometric networkx numpy scipy matplotlib pandas scikit-learn tqdm
```

For GPU acceleration (optional):
```bash
pip install torch-cuda  # or appropriate CUDA version for your system
```

## How to Run

### Running the Notebooks

Both notebooks are Jupyter Notebook files (.ipynb) that can be run in several ways:

#### Option 1: VS Code
1. Open the notebook file in VS Code
2. Click **"Run All"** button or run cells individually

#### Option 2: Jupyter Lab/Notebook
```bash
# Start Jupyter
jupyter lab
# or
jupyter notebook

# Then navigate to the notebook files and open them
```

#### Option 3: Command Line
```bash
# Run a specific notebook
jupyter nbconvert --to notebook --execute gnn_coloring_implementation.ipynb
jupyter nbconvert --to notebook --execute HyperHeuristique.ipynb
```

### Version 1: GNN-Based Graph Coloring

**File:** `gnn_coloring_implementation.ipynb`

**What it does:**
1. Loads graph data from various formats (MTX, adjacency, .gr files)
2. Constructs a PyTorch Geometric graph representation
3. Trains a GNN to learn optimal vertex ordering for coloring
4. Evaluates coloring quality using different algorithms (First-Fit, Largest Degree First, etc.)
5. Visualizes results and performance metrics
6. Optionally applies genetic algorithm for further optimization

**Key Outputs:**
- Trained GNN model
- Coloring statistics (number of colors, validity, execution time)
- Performance comparisons across different algorithms
- Visualization plots

**Configuration:**
Modify these sections in the notebook as needed:
- Graph file paths and formats
- GNN architecture parameters
- Training hyperparameters (learning rate, epochs, batch size)
- Genetic algorithm settings

### Version 2: Hyperheuristic Optimization

**File:** `HyperHeuristique.ipynb`

**What it does:**
1. Initializes a population of random coloring heuristics
2. Each heuristic has parameters for:
   - Degree weight
   - Saturation weight
   - Conflict weight
   - Tabu tenure
   - Local search probability
   - Perturbation rate
3. Evolves the population using genetic operators:
   - Tournament selection
   - Crossover (combines parent parameters)
   - Mutation (random parameter adjustments)
   - Elitism (preserves top 10%)
4. Evaluates on DIMACS benchmark graphs
5. Reports the best heuristic found

**Key Outputs:**
- Best evolved heuristic parameters
- Coloring quality metrics
- Evolution history
- Benchmark comparison results

**Configuration:**
Modify these sections in the notebook:
- Population size and generations
- Mutation rates and ranges
- Graph dataset paths (DIMACS format)
- Selection and breeding strategies

## File Format Support

### Graph Formats Supported:

1. **Matrix Market (.mtx)**
   - Sparse matrix format
   - Automatically converts to undirected graphs
   - Example: edge list with coordinates

2. **DIMACS (.gr, .col)**
   - Standard format for graph coloring benchmarks
   - Header: `p edge V E`
   - Edges: `e u v`
   - Used in HyperHeuristique notebook

3. **Adjacency Format**
   - Edge list representation
   - One edge per line

4. **NetworkX Compatible**
   - GML, GraphML, Gexf formats

## Performance Tips

### For GNN Approach:
- Use GPU if available (automatically detected)
- Adjust batch size based on available memory
- Larger graphs benefit from more GNN layers
- Use pre-trained models to speed up training

### For Hyperheuristic Approach:
- Increase population size for better exploration
- Run more generations for convergence
- Test on diverse graph types (random, scale-free, grid)
- Adjust tabu tenure based on graph size

## Benchmark Datasets

Both notebooks can work with standard benchmark graphs:
- DIMACS graph coloring benchmarks
- Random graphs (Erdős–Rényi)
- Scale-free networks
- Grid and geometric graphs

Example datasets are available from:
- [DIMACS Benchmark Archive](http://www.cs.du.edu/~drpepper/graphs/)

## Output and Results

Both notebooks generate:
- **Console output** with statistics and metrics
- **Visualization plots** (matplotlib figures)
- **Timing information** for performance analysis
- **Coloring validity checks** to ensure correctness

## Comparison and Selection

### Choose GNN approach if:
- You have labeled training data
- You want end-to-end learning
- Graph structure is stable across instances
- You need reproducibility

### Choose Hyperheuristic approach if:
- You want parameter-free optimization
- Each graph requires different strategies
- You want interpretable parameters
- You have limited training data

## References

- Graph Neural Networks for Combinatorial Optimization
- Genetic Algorithms for Parameter Optimization
- Tabu Search methodology
- Graph Coloring Benchmarks (DIMACS)

## Project Structure

```
graph_coloring_hyperheuristics/
├── gnn_coloring_implementation.ipynb    # GNN-based approach
├── HyperHeuristique.ipynb              # Hyperheuristic approach
├── Article.pdf                          # Research paper/reference
└── README.md                            # This file
```

## Troubleshooting

### GPU Not Detected
The notebooks automatically fallback to CPU. To use GPU:
```bash
pip install torch-cuda  # Replace with your CUDA version
```

### Out of Memory Errors
- Reduce batch size
- Use smaller graphs for testing
- Reduce number of GNN layers

### Slow Execution
- Enable GPU acceleration
- Reduce graph size
- Decrease number of generations/epochs

## Contributing

To improve these notebooks:
1. Test on different graph types
2. Optimize performance bottlenecks
3. Add new heuristics or GNN architectures
4. Implement parallel processing

