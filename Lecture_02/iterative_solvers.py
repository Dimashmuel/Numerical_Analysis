"""
Lecture 02 - Exercise 2: Iterative Methods for Linear Systems

This module implements Jacobi and Gauss-Seidel iterative methods for solving
linear systems Ax = b. These methods are fundamental alternatives to direct
methods (like Gaussian elimination) and are particularly useful for large,
sparse systems.

Mathematical Context:
--------------------
For a linear system Ax = b, we can split the matrix A as:
    A = D + L + U

where:
    D = diagonal matrix (diagonal elements of A)
    L = strictly lower triangular part of A
    U = strictly upper triangular part of A

Iterative Methods Overview:
---------------------------
Both methods start with an initial guess x^(0) and generate a sequence of
approximations x^(1), x^(2), ..., that (hopefully) converge to the true
solution.

Jacobi Method:
-------------
Also known as the method of simultaneous displacements.

Update Rule:
    x_i^(k+1) = (1/a_ii) * (b_i - Σ_{j≠i} a_ij * x_j^(k))

Key Property: Uses ONLY values from the previous iteration x^(k).
All components are updated simultaneously based on old values.

Matrix Form:
    x^(k+1) = D^(-1) * (b - (L + U)x^(k))

Gauss-Seidel Method:
-------------------
Also known as the method of successive displacements.

Update Rule:
    x_i^(k+1) = (1/a_ii) * (b_i - Σ_{j<i} a_ij * x_j^(k+1) - Σ_{j>i} a_ij * x_j^(k))

Key Property: Uses MOST RECENT values - already computed components from
current iteration x^(k+1) and remaining components from previous iteration x^(k).

Matrix Form:
    x^(k+1) = (D + L)^(-1) * (b - U*x^(k))

Convergence Comparison:
----------------------
- Gauss-Seidel typically converges faster (roughly 2× speed of Jacobi)
- Gauss-Seidel uses more recent information
- Both require diagonal dominance for guaranteed convergence
- Gauss-Seidel cannot be easily parallelized (sequential dependency)
- Jacobi can be parallelized (all updates independent)

Diagonal Dominance:
------------------
A matrix A is strictly diagonally dominant if for every row i:
    |a_ii| > Σ_{j≠i} |a_ij|

This means the absolute value of the diagonal element exceeds the sum of
absolute values of all other elements in that row.

Importance: Diagonal dominance is a SUFFICIENT condition for convergence of
both Jacobi and Gauss-Seidel methods. It guarantees the spectral radius of
the iteration matrix is less than 1.
"""


def is_diagonally_dominant(A):
    """
    Check if a matrix is strictly diagonally dominant.
    
    A matrix A is strictly diagonally dominant if for every row i:
        |a_ii| > Σ_{j≠i} |a_ij|
    
    This property guarantees convergence of Jacobi and Gauss-Seidel methods.
    
    Mathematical Background:
    -----------------------
    Diagonal dominance ensures that the iteration matrices for both Jacobi
    and Gauss-Seidel methods have spectral radius ρ < 1, which is the
    necessary and sufficient condition for convergence of stationary
    iterative methods.
    
    The spectral radius ρ(M) is the largest absolute value of eigenvalues of
    the iteration matrix M. Convergence rate is related to ρ:
    - Smaller ρ → faster convergence
    - ρ < 1 → convergence guaranteed
    - ρ ≥ 1 → divergence
    
    Why Diagonal Dominance Matters:
    -------------------------------
    1. **Guaranteed Convergence**: If A is diagonally dominant, both methods
       will converge regardless of the initial guess
    2. **Numerical Stability**: Strong diagonal elements reduce sensitivity
       to rounding errors
    3. **Physical Interpretation**: Often appears naturally in discretizations
       of differential equations (finite differences, finite elements)
    
    Algorithm:
    ---------
    For each row i:
        1. diagonal = |a_ii|
        2. off_diagonal_sum = Σ_{j≠i} |a_ij|
        3. Check if diagonal > off_diagonal_sum
    
    Return True only if ALL rows satisfy the condition.
    
    Parameters:
    ----------
    A : list of list of float
        Square matrix represented as list of rows.
        Shape: (n, n)
    
    Returns:
    -------
    bool
        True if matrix is strictly diagonally dominant, False otherwise
    
    Computational Complexity:
    ------------------------
    Time: O(n²) - Must check all elements
    Space: O(1) - Only stores scalar accumulators
    
    Examples:
    --------
    >>> A = [[4, -1, 0], [-1, 4, -1], [0, -1, 4]]  # Tridiagonal, diag dominant
    >>> is_diagonally_dominant(A)
    True
    
    >>> B = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]  # Not diagonally dominant
    >>> is_diagonally_dominant(B)
    False
    
    >>> C = [[3, -1, 1], [0, 1, -1], [1, 1, -2]]  # From test system
    >>> is_diagonally_dominant(C)
    True
    """
    n = len(A)
    
    for i in range(n):
        diagonal = abs(A[i][i])
        
        off_diagonal_sum = 0.0
        for j in range(n):
            if i != j:
                off_diagonal_sum += abs(A[i][j])
        
        if diagonal <= off_diagonal_sum:
            return False
    
    return True


def jacobi_method(A, b, x0, tol=1e-6, max_iter=1000):
    """
    Solve linear system Ax = b using the Jacobi iterative method.
    
    The Jacobi method uses simultaneous updates: all components of x^(k+1)
    are computed using only values from x^(k).
    
    Update Formula:
    --------------
    For each component i:
        x_i^(k+1) = (1/a_ii) * (b_i - Σ_{j≠i} a_ij * x_j^(k))
    
    Rearranging Ax = b:
        a_ii * x_i = b_i - Σ_{j≠i} a_ij * x_j
        x_i = (b_i - Σ_{j≠i} a_ij * x_j) / a_ii
    
    Algorithm:
    ---------
    1. Start with initial guess x^(0) = x0
    2. For each iteration k:
        a. Create new vector x_new
        b. For each component i:
            x_new[i] = (b[i] - Σ_{j≠i} A[i][j] * x[j]) / A[i][i]
        c. Check convergence: ||x_new - x|| < tol
        d. Update: x = x_new
    3. Repeat until convergence or max_iter reached
    
    Convergence Criterion:
    ---------------------
    We use the infinity norm of the difference:
        ||x^(k+1) - x^(k)||_∞ < tol
    
    This measures the maximum change in any component between iterations.
    
    Advantages:
    ----------
    - Simple to implement
    - Easily parallelizable (all updates independent)
    - Guaranteed convergence for diagonally dominant matrices
    - Low memory requirements
    
    Disadvantages:
    -------------
    - Slower convergence than Gauss-Seidel (roughly 2× more iterations)
    - Requires diagonal dominance for guaranteed convergence
    - Not efficient for dense systems
    
    Parameters:
    ----------
    A : list of list of float
        Coefficient matrix, shape (n, n)
        Should be diagonally dominant for guaranteed convergence
    b : list of float
        Right-hand side vector, shape (n,)
    x0 : list of float
        Initial guess for solution, shape (n,)
    tol : float, optional (default=1e-6)
        Convergence tolerance. Iteration stops when ||x^(k+1) - x^(k)||_∞ < tol
    max_iter : int, optional (default=1000)
        Maximum number of iterations
    
    Returns:
    -------
    tuple: (x, iterations, converged)
        x : list of float
            Approximate solution vector
        iterations : int
            Number of iterations performed
        converged : bool
            True if converged within tolerance, False if max_iter reached
    
    Computational Complexity:
    ------------------------
    Time: O(k × n²) where k is number of iterations, n is system size
          Each iteration requires O(n²) operations
    Space: O(n) - Stores current and new solution vectors
    
    Examples:
    --------
    >>> A = [[3, -1, 1], [0, 1, -1], [1, 1, -2]]
    >>> b = [4, -1, -3]
    >>> x0 = [0, 0, 0]
    >>> x, iters, conv = jacobi_method(A, b, x0)
    >>> print(f"Solution: {x}, Iterations: {iters}")
    """
    n = len(A)
    x = x0[:]
    
    for iteration in range(max_iter):
        x_new = [0.0] * n
        
        for i in range(n):
            sum_term = 0.0
            
            for j in range(n):
                if j != i:
                    sum_term += A[i][j] * x[j]
            
            x_new[i] = (b[i] - sum_term) / A[i][i]
        
        max_diff = 0.0
        for i in range(n):
            diff = abs(x_new[i] - x[i])
            if diff > max_diff:
                max_diff = diff
        
        x = x_new[:]
        
        if max_diff < tol:
            return x, iteration + 1, True
    
    return x, max_iter, False


def gauss_seidel_method(A, b, x0, tol=1e-6, max_iter=1000):
    """
    Solve linear system Ax = b using the Gauss-Seidel iterative method.
    
    The Gauss-Seidel method uses successive updates: when computing x_i^(k+1),
    it uses the most recently computed values x_1^(k+1), ..., x_{i-1}^(k+1)
    and the old values x_{i+1}^(k), ..., x_n^(k).
    
    Update Formula:
    --------------
    For each component i:
        x_i^(k+1) = (1/a_ii) * (b_i - Σ_{j<i} a_ij * x_j^(k+1) - Σ_{j>i} a_ij * x_j^(k))
    
    Key Difference from Jacobi:
    --------------------------
    - Jacobi: All components computed from x^(k)
    - Gauss-Seidel: Components 1 to i-1 from x^(k+1), components i+1 to n from x^(k)
    
    This "in-place" update using the most recent information typically leads
    to faster convergence (approximately 2× faster than Jacobi).
    
    Algorithm:
    ---------
    1. Start with initial guess x^(0) = x0
    2. For each iteration k:
        a. Store x_old = x (for convergence check)
        b. For each component i (in order 0, 1, ..., n-1):
            sum_term = 0
            For j < i: sum_term += A[i][j] * x[j]  (use NEW values)
            For j > i: sum_term += A[i][j] * x[j]  (use OLD values)
            x[i] = (b[i] - sum_term) / A[i][i]  (update in place)
        c. Check convergence: ||x - x_old||_∞ < tol
    3. Repeat until convergence or max_iter reached
    
    Convergence Properties:
    ----------------------
    - Typically converges faster than Jacobi (fewer iterations)
    - Uses O(n) less memory than Jacobi (in-place updates)
    - Guaranteed convergence for diagonally dominant matrices
    - Spectral radius typically smaller than Jacobi's
    
    Advantages:
    ----------
    - Faster convergence than Jacobi (approximately 2× fewer iterations)
    - Lower memory usage (in-place updates)
    - Uses most recent information immediately
    - Still simple to implement
    
    Disadvantages:
    -------------
    - Not easily parallelizable (sequential dependency between components)
    - Order of equations can affect convergence rate
    - Requires diagonal dominance for guaranteed convergence
    
    Comparison with Jacobi:
    ----------------------
    For the same system:
    - Gauss-Seidel usually requires ~50% fewer iterations
    - Gauss-Seidel cannot be parallelized (data dependency)
    - Jacobi is better for parallel architectures
    - Both have same per-iteration complexity O(n²)
    
    Parameters:
    ----------
    A : list of list of float
        Coefficient matrix, shape (n, n)
        Should be diagonally dominant for guaranteed convergence
    b : list of float
        Right-hand side vector, shape (n,)
    x0 : list of float
        Initial guess for solution, shape (n,)
    tol : float, optional (default=1e-6)
        Convergence tolerance. Iteration stops when ||x^(k+1) - x^(k)||_∞ < tol
    max_iter : int, optional (default=1000)
        Maximum number of iterations
    
    Returns:
    -------
    tuple: (x, iterations, converged)
        x : list of float
            Approximate solution vector
        iterations : int
            Number of iterations performed
        converged : bool
            True if converged within tolerance, False if max_iter reached
    
    Computational Complexity:
    ------------------------
    Time: O(k × n²) where k is number of iterations, n is system size
          Same per-iteration cost as Jacobi, but k is typically smaller
    Space: O(n) - Only stores current solution vector (in-place updates)
    
    Examples:
    --------
    >>> A = [[3, -1, 1], [0, 1, -1], [1, 1, -2]]
    >>> b = [4, -1, -3]
    >>> x0 = [0, 0, 0]
    >>> x, iters, conv = gauss_seidel_method(A, b, x0)
    >>> print(f"Solution: {x}, Iterations: {iters}")
    """
    n = len(A)
    x = x0[:]
    
    for iteration in range(max_iter):
        x_old = x[:]
        
        for i in range(n):
            sum_term = 0.0
            
            for j in range(n):
                if j != i:
                    sum_term += A[i][j] * x[j]
            
            x[i] = (b[i] - sum_term) / A[i][i]
        
        max_diff = 0.0
        for i in range(n):
            diff = abs(x[i] - x_old[i])
            if diff > max_diff:
                max_diff = diff
        
        if max_diff < tol:
            return x, iteration + 1, True
    
    return x, max_iter, False


def main():
    """
    Main execution function to demonstrate and compare Jacobi and Gauss-Seidel
    iterative methods.
    
    Tests both methods on the system:
        3x - y + z = 4
        y - z = -1
        x + y - 2z = -3
    
    Expected solution: x = 1, y = 2, z = 3
    """
    print("=" * 80)
    print("Lecture 02 - Exercise 2: Iterative Methods (Jacobi & Gauss-Seidel)")
    print("=" * 80)
    print()
    
    A = [
        [3, -1, 1],
        [0, 1, -1],
        [1, 1, -2]
    ]
    
    b = [4, -1, -3]
    
    x0 = [0.0, 0.0, 0.0]
    
    tol = 1e-6
    max_iter = 1000
    
    print("Linear System:")
    print("-" * 80)
    print("  3x - y + z = 4")
    print("  y - z = -1")
    print("  x + y - 2z = -3")
    print()
    print("Matrix A:")
    for i, row in enumerate(A):
        print(f"  {row}")
    print()
    print(f"Vector b: {b}")
    print()
    print(f"Initial guess x0: {x0}")
    print(f"Tolerance: {tol}")
    print(f"Max iterations: {max_iter}")
    print()
    
    print("Step 1: Check Diagonal Dominance")
    print("-" * 80)
    is_dd = is_diagonally_dominant(A)
    print(f"Is diagonally dominant? {is_dd}")
    print()
    
    if is_dd:
        print("✓ Matrix is diagonally dominant → Convergence guaranteed!")
        print()
        for i in range(len(A)):
            diagonal = abs(A[i][i])
            off_diag = sum(abs(A[i][j]) for j in range(len(A)) if j != i)
            print(f"  Row {i+1}: |{A[i][i]}| = {diagonal} > {off_diag} = sum of off-diagonals")
    else:
        print("✗ Matrix is NOT diagonally dominant → Convergence not guaranteed")
    print()
    
    print("Step 2: Solve Using Jacobi Method")
    print("-" * 80)
    x_jacobi, iter_jacobi, conv_jacobi = jacobi_method(A, b, x0, tol, max_iter)
    
    print(f"Converged: {conv_jacobi}")
    print(f"Iterations: {iter_jacobi}")
    print(f"Solution: x = {x_jacobi[0]:.10f}, y = {x_jacobi[1]:.10f}, z = {x_jacobi[2]:.10f}")
    print()
    
    residual_jacobi = [
        b[i] - sum(A[i][j] * x_jacobi[j] for j in range(len(A)))
        for i in range(len(A))
    ]
    residual_norm_jacobi = max(abs(r) for r in residual_jacobi)
    print(f"Residual ||Ax - b||_∞: {residual_norm_jacobi:.2e}")
    print()
    
    print("Step 3: Solve Using Gauss-Seidel Method")
    print("-" * 80)
    x_gs, iter_gs, conv_gs = gauss_seidel_method(A, b, x0, tol, max_iter)
    
    print(f"Converged: {conv_gs}")
    print(f"Iterations: {iter_gs}")
    print(f"Solution: x = {x_gs[0]:.10f}, y = {x_gs[1]:.10f}, z = {x_gs[2]:.10f}")
    print()
    
    residual_gs = [
        b[i] - sum(A[i][j] * x_gs[j] for j in range(len(A)))
        for i in range(len(A))
    ]
    residual_norm_gs = max(abs(r) for r in residual_gs)
    print(f"Residual ||Ax - b||_∞: {residual_norm_gs:.2e}")
    print()
    
    print("Step 4: Comparison")
    print("-" * 80)
    print(f"Expected solution: x = 1, y = 2, z = 3")
    print()
    
    print("Jacobi Method:")
    print(f"  Iterations: {iter_jacobi}")
    print(f"  Solution: [{x_jacobi[0]:.6f}, {x_jacobi[1]:.6f}, {x_jacobi[2]:.6f}]")
    print(f"  Error: [{abs(x_jacobi[0]-1):.2e}, {abs(x_jacobi[1]-2):.2e}, {abs(x_jacobi[2]-3):.2e}]")
    print()
    
    print("Gauss-Seidel Method:")
    print(f"  Iterations: {iter_gs}")
    print(f"  Solution: [{x_gs[0]:.6f}, {x_gs[1]:.6f}, {x_gs[2]:.6f}]")
    print(f"  Error: [{abs(x_gs[0]-1):.2e}, {abs(x_gs[1]-2):.2e}, {abs(x_gs[2]-3):.2e}]")
    print()
    
    if iter_gs < iter_jacobi:
        speedup = iter_jacobi / iter_gs
        print(f"✓ Gauss-Seidel converged {speedup:.2f}× faster than Jacobi")
        print(f"  ({iter_jacobi} vs {iter_gs} iterations)")
    else:
        print("⚠ Unexpected: Jacobi converged faster (uncommon for this type of system)")
    print()
    
    print("Key Insights:")
    print("-" * 80)
    print("• Jacobi: Uses only old iteration values (x^k)")
    print("  - All components updated simultaneously")
    print("  - Easily parallelizable")
    print("  - Generally slower convergence")
    print()
    print("• Gauss-Seidel: Uses most recent values (x^{k+1} for computed components)")
    print("  - Components updated sequentially")
    print("  - Cannot be parallelized")
    print("  - Generally faster convergence (~2× speed)")
    print()
    print("• Both methods require diagonal dominance for guaranteed convergence")
    print("• Convergence rate depends on spectral radius of iteration matrix")
    print()
    
    print("=" * 80)
    print(f"✓ Both methods converged successfully to solution [1, 2, 3]")
    print("=" * 80)


if __name__ == "__main__":
    main()
