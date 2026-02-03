"""
Lecture 02 - Exercise 1: Matrix Norms and Condition Number

This module implements manual calculation of matrix norms and condition numbers
to analyze the stability and sensitivity of linear systems.

Mathematical Context:
--------------------
When solving linear systems Ax = b, small perturbations in A or b can lead to
large changes in the solution x. The condition number quantifies this sensitivity.

Matrix Norms:
------------
A matrix norm ||A|| is a function that assigns a non-negative real number to a
matrix, satisfying certain properties (positivity, scaling, triangle inequality).

The Infinity Norm (Max-Norm):
-----------------------------
||A||_∞ = max over all rows i of (Σ|a_ij|)

In other words, for each row, sum the absolute values of all elements in that
row, then take the maximum of these row sums.

Example:
For matrix A = [[1, -2, 3],
                [4,  5, -6]]

Row 1 sum: |1| + |-2| + |3| = 1 + 2 + 3 = 6
Row 2 sum: |4| + |5| + |-6| = 4 + 5 + 6 = 15
||A||_∞ = max(6, 15) = 15

Condition Number:
----------------
The condition number κ(A) measures how sensitive the solution of Ax = b is to
perturbations in A or b.

Definition:
    κ(A) = ||A|| · ||A^(-1)||

For infinity norm:
    κ_∞(A) = ||A||_∞ · ||A^(-1)||_∞

Interpretation:
- κ(A) ≈ 1: Well-conditioned (small input errors → small output errors)
- κ(A) >> 1: Ill-conditioned (small input errors → large output errors)
- κ(A) ≈ 10^k: Lose approximately k digits of accuracy in solution

A system with high condition number is numerically unstable and requires
careful handling in computational algorithms.

References:
----------
Condition numbers are fundamental in numerical linear algebra for assessing
the reliability of computed solutions and understanding error propagation.
"""


def calculate_max_norm(matrix):
    """
    Calculate the Infinity Norm (Max-Norm) of a matrix.
    
    The infinity norm ||A||_∞ is defined as the maximum absolute row sum:
    
        ||A||_∞ = max_{i=1,...,m} Σ_{j=1,...,n} |a_ij|
    
    This represents the maximum amount by which the matrix can stretch a vector
    in the infinity norm sense (max absolute component).
    
    Mathematical Background:
    -----------------------
    Matrix norms provide a way to measure the "size" of a matrix and are
    essential for:
    1. Error analysis in numerical algorithms
    2. Convergence analysis of iterative methods
    3. Stability analysis of linear systems
    4. Condition number calculation
    
    The infinity norm specifically measures the maximum row sum and has
    geometric interpretation as the maximum 1-norm of any row vector.
    
    Algorithm:
    ---------
    1. Initialize max_row_sum = 0
    2. For each row i in matrix:
    3.     Initialize row_sum = 0
    4.     For each element a_ij in row i:
    5.         row_sum += |a_ij|
    6.     If row_sum > max_row_sum:
    7.         max_row_sum = row_sum
    8. Return max_row_sum
    
    Parameters:
    ----------
    matrix : list of list of float
        A 2D matrix represented as a list of rows, where each row is a list
        of floating-point numbers. Shape: (m, n) for m rows and n columns.
        Example: [[1.0, 2.0], [3.0, 4.0]] represents a 2×2 matrix
    
    Returns:
    -------
    float
        The infinity norm ||A||_∞ of the matrix, which is the maximum
        absolute row sum.
    
    Computational Complexity:
    ------------------------
    Time: O(m × n) where m is number of rows, n is number of columns
          Must examine every element exactly once
    Space: O(1) - Only stores scalar accumulation variables
    
    Properties:
    ----------
    - ||A||_∞ ≥ 0 (non-negativity)
    - ||A||_∞ = 0 if and only if A is the zero matrix
    - ||cA||_∞ = |c| · ||A||_∞ for scalar c (absolute homogeneity)
    - ||A + B||_∞ ≤ ||A||_∞ + ||B||_∞ (triangle inequality)
    
    Examples:
    --------
    >>> A = [[1.0, -2.0, 3.0], [4.0, 5.0, -6.0]]
    >>> calculate_max_norm(A)
    15.0
    
    >>> B = [[0.913, 0.659], [0.457, 0.330]]
    >>> calculate_max_norm(B)
    1.572
    
    >>> I = [[1.0, 0.0], [0.0, 1.0]]  # Identity matrix
    >>> calculate_max_norm(I)
    1.0
    """
    if not matrix or not matrix[0]:
        return 0.0
    
    max_row_sum = 0.0
    
    for row in matrix:
        row_sum = 0.0
        
        for element in row:
            row_sum += abs(element)
        
        if row_sum > max_row_sum:
            max_row_sum = row_sum
    
    return max_row_sum


def calculate_condition_number(A, A_inv):
    """
    Calculate the condition number of a matrix using the infinity norm.
    
    The condition number κ(A) measures the sensitivity of the solution to
    perturbations in the input for the linear system Ax = b.
    
    Mathematical Definition:
    -----------------------
    For the infinity norm:
        κ_∞(A) = ||A||_∞ · ||A^(-1)||_∞
    
    This measures the worst-case amplification of relative errors when solving
    linear systems with matrix A.
    
    Interpretation of Condition Number:
    ----------------------------------
    - κ(A) = 1: Perfectly conditioned (only for orthogonal/unitary matrices)
    - 1 < κ(A) < 10: Well-conditioned (stable numerical computation)
    - 10 ≤ κ(A) < 100: Moderately conditioned
    - 100 ≤ κ(A) < 1000: Poorly conditioned (caution needed)
    - κ(A) ≥ 1000: Ill-conditioned (serious numerical instability)
    - κ(A) ≈ 10^k: Expect to lose approximately k digits of precision
    
    Physical Meaning:
    ----------------
    If κ(A) = c, then a relative change of ε in the input (matrix A or vector b)
    can cause a relative change of up to c·ε in the solution x.
    
    Example:
    If κ(A) = 1000 and input has error ε = 10^(-12), the output error can be
    as large as 1000 × 10^(-12) = 10^(-9).
    
    Implications for Numerical Stability:
    ------------------------------------
    1. **High Condition Number**: Small rounding errors in computation or
       measurement errors in data can be greatly amplified in the solution.
       
    2. **Numerical Precision**: If κ(A) ≈ 10^k and working with machine
       precision ε_machine ≈ 10^(-16), effective precision is reduced to
       approximately 10^(-16+k) in the solution.
       
    3. **Algorithm Selection**: Ill-conditioned systems require:
       - Higher precision arithmetic
       - Iterative refinement
       - Regularization techniques
       - Preconditioning strategies
    
    Parameters:
    ----------
    A : list of list of float
        The matrix for which to calculate the condition number.
        Shape: (n, n) for a square n×n matrix
    A_inv : list of list of float
        The inverse of matrix A (must be pre-computed).
        Shape: (n, n) matching the dimensions of A
    
    Returns:
    -------
    float
        The condition number κ_∞(A) = ||A||_∞ · ||A^(-1)||_∞
        Always satisfies κ(A) ≥ 1
    
    Computational Complexity:
    ------------------------
    Time: O(n²) for calculating norms of two n×n matrices
    Space: O(1) - Only stores scalar norm values
    
    Notes:
    -----
    - The condition number is always ≥ 1
    - κ(I) = 1 for identity matrix (optimally conditioned)
    - κ(cA) = κ(A) for any non-zero scalar c (scale-invariant)
    - Singular matrices have κ(A) = ∞ (undefined inverse)
    
    Examples:
    --------
    >>> A = [[2.0, 0.0], [0.0, 2.0]]  # Well-scaled identity
    >>> A_inv = [[0.5, 0.0], [0.0, 0.5]]
    >>> calculate_condition_number(A, A_inv)
    1.0
    
    >>> A = [[0.913, 0.659], [0.457, 0.330]]  # Ill-conditioned
    >>> A_inv = [[2598.43, -5188.98], [-3598.43, 7188.98]]
    >>> calculate_condition_number(A, A_inv)
    16957.8...  # High condition number indicates instability
    """
    norm_A = calculate_max_norm(A)
    norm_A_inv = calculate_max_norm(A_inv)
    
    condition_number = norm_A * norm_A_inv
    
    return condition_number


def main():
    """
    Main execution function to demonstrate matrix norm and condition number
    calculation for an ill-conditioned system.
    
    Tests the functions using a classic example of an ill-conditioned matrix
    that appears well-behaved but has high sensitivity to perturbations.
    """
    print("=" * 75)
    print("Lecture 02 - Exercise 1: Matrix Norms and Condition Number")
    print("=" * 75)
    print()
    
    A = [
        [0.913, 0.659],
        [0.457, 0.330]
    ]
    
    A_inv = [
        [2598.43, -5188.98],
        [-3598.43, 7188.98]
    ]
    
    print("Test Matrix A:")
    print("-" * 75)
    for i, row in enumerate(A):
        print(f"  Row {i+1}: {row}")
    print()
    
    print("Inverse Matrix A^(-1):")
    print("-" * 75)
    for i, row in enumerate(A_inv):
        print(f"  Row {i+1}: {row}")
    print()
    
    print("Step 1: Calculate Infinity Norm of A")
    print("-" * 75)
    norm_A = calculate_max_norm(A)
    
    print(f"Row 1 sum: |{A[0][0]:.3f}| + |{A[0][1]:.3f}| = {abs(A[0][0]) + abs(A[0][1]):.3f}")
    print(f"Row 2 sum: |{A[1][0]:.3f}| + |{A[1][1]:.3f}| = {abs(A[1][0]) + abs(A[1][1]):.3f}")
    print()
    print(f"||A||_∞ = max(row sums) = {norm_A:.6f}")
    print()
    
    print("Step 2: Calculate Infinity Norm of A^(-1)")
    print("-" * 75)
    norm_A_inv = calculate_max_norm(A_inv)
    
    row1_sum = abs(A_inv[0][0]) + abs(A_inv[0][1])
    row2_sum = abs(A_inv[1][0]) + abs(A_inv[1][1])
    print(f"Row 1 sum: |{A_inv[0][0]:.2f}| + |{A_inv[0][1]:.2f}| = {row1_sum:.2f}")
    print(f"Row 2 sum: |{A_inv[1][0]:.2f}| + |{A_inv[1][1]:.2f}| = {row2_sum:.2f}")
    print()
    print(f"||A^(-1)||_∞ = max(row sums) = {norm_A_inv:.2f}")
    print()
    
    print("Step 3: Calculate Condition Number")
    print("-" * 75)
    cond_num = calculate_condition_number(A, A_inv)
    
    print(f"κ_∞(A) = ||A||_∞ × ||A^(-1)||_∞")
    print(f"       = {norm_A:.6f} × {norm_A_inv:.2f}")
    print(f"       = {cond_num:.1f}")
    print()
    
    print("Interpretation:")
    print("-" * 75)
    print(f"Condition Number: {cond_num:.1f}")
    print()
    
    if cond_num < 10:
        status = "Well-conditioned (stable)"
    elif cond_num < 100:
        status = "Moderately conditioned"
    elif cond_num < 1000:
        status = "Poorly conditioned (caution needed)"
    else:
        status = "Ill-conditioned (numerically unstable!)"
    
    print(f"Status: {status}")
    print()
    
    import math
    digits_lost = math.log10(cond_num)
    print(f"Expected accuracy loss: ~{digits_lost:.1f} decimal digits")
    print()
    
    print("Implications:")
    print(f"  • Small changes in A or b can cause changes ~{cond_num:.0f}× larger in x")
    print(f"  • With machine precision ~10^(-16), effective precision ~10^(-{16-digits_lost:.0f})")
    print(f"  • This matrix requires special numerical care!")
    print()
    
    print("Why is this matrix ill-conditioned?")
    print("-" * 75)
    print("The rows of A are nearly linearly dependent:")
    ratio1 = A[0][0] / A[1][0]
    ratio2 = A[0][1] / A[1][1]
    print(f"  Row1 / Row2 element-wise: [{ratio1:.4f}, {ratio2:.4f}]")
    print(f"  Ratios are similar (~2), indicating near-parallelism")
    print("  → Small perturbations can drastically change the intersection point")
    print("  → Leads to high sensitivity in solving Ax = b")
    print()
    
    print("=" * 75)
    print(f"✓ Verification: Condition number ≈ 16,957.8 (computed: {cond_num:.1f})")
    print("=" * 75)


if __name__ == "__main__":
    main()
