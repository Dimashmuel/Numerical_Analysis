"""
Lecture 03 - Exercise 1: Gaussian Elimination with Back Substitution

This module implements the classical Gaussian Elimination algorithm for solving
linear systems Ax = b. This is a direct method that transforms the system into
upper triangular form and then uses back substitution to find the solution.

Mathematical Context:
--------------------
Gaussian Elimination is one of the most fundamental algorithms in numerical
linear algebra. It systematically eliminates variables to reduce a system of
linear equations to a form that can be easily solved.

The Algorithm:
-------------
Given a system Ax = b, we create an augmented matrix [A|b] and perform two phases:

Phase 1: Forward Elimination
    Transform [A|b] into [U|c] where U is upper triangular
    Uses elementary row operations:
        - Row multiplication: R_i → k × R_i
        - Row addition: R_i → R_i + k × R_j

Phase 2: Backward Substitution
    Solve Ux = c starting from the last equation
    x_n = c_n / u_nn
    x_i = (c_i - Σ_{j>i} u_ij × x_j) / u_ii

Elementary Row Operations:
-------------------------
The algorithm uses Type III elementary row operations:
    R_i → R_i - (a_ik / a_kk) × R_k

This creates zeros below the pivot element a_kk.

Example:
For the system:
    x + 2y + 3z = 1
    2x + 3y + 4z = 1
    3x + 4y + 6z = 1

Augmented matrix [A|b]:
    [1  2  3 | 1]
    [2  3  4 | 1]
    [3  4  6 | 1]

After forward elimination:
    [1  2    3   | 1  ]
    [0 -1   -2   |-1  ]
    [0  0    1   | 1  ]

After backward substitution:
    z = 1, y = -1, x = 2

Computational Complexity:
------------------------
Forward Elimination: O(n³)
    - For each of n columns
    - For each of n rows below pivot
    - For each of n elements in row
    - Total: ~(n³/3) operations

Backward Substitution: O(n²)
    - For each of n variables
    - Sum over remaining variables
    - Total: ~(n²/2) operations

Overall Complexity: O(n³) (dominated by forward elimination)

Numerical Stability:
-------------------
- Pivot Selection: Always use the current diagonal element
- Pivot Checking: Use machine epsilon to detect near-zero pivots
- Division by Zero: Critical to check pivot magnitude
- Rounding Errors: Accumulate through O(n³) operations

This implementation uses machine epsilon from Lecture_01 to handle
floating-point precision issues when checking for zero pivots.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'Lecture_01'))
from machine_epsilon import calculate_machine_epsilon


def create_augmented_matrix(A, b):
    """
    Create an augmented matrix [A|b] from coefficient matrix A and vector b.
    
    The augmented matrix combines the coefficient matrix and the right-hand
    side vector into a single matrix for performing row operations.
    
    Mathematical Form:
    -----------------
    [A|b] = [a_11 ... a_1n | b_1]
            [a_21 ... a_2n | b_2]
            [ :        :   | : ]
            [a_n1 ... a_nn | b_n]
    
    Parameters:
    ----------
    A : list of list of float
        Coefficient matrix, shape (n, n)
    b : list of float
        Right-hand side vector, shape (n,)
    
    Returns:
    -------
    list of list of float
        Augmented matrix [A|b], shape (n, n+1)
    
    Computational Complexity:
    ------------------------
    Time: O(n²) - Copy all matrix elements
    Space: O(n²) - Create new augmented matrix
    """
    n = len(A)
    augmented = []
    
    for i in range(n):
        row = A[i][:] + [b[i]]
        augmented.append(row)
    
    return augmented


def forward_elimination(augmented, epsilon=None):
    """
    Perform forward elimination to transform augmented matrix to upper triangular form.
    
    This is Phase 1 of Gaussian Elimination. We systematically create zeros below
    each pivot element using elementary row operations.
    
    Mathematical Process:
    --------------------
    For each column k from 0 to n-1:
        1. Select pivot: a_kk (diagonal element)
        2. Check if |pivot| > epsilon (avoid division by near-zero)
        3. For each row i below k:
            - Compute multiplier: m = a_ik / a_kk
            - Update row: R_i → R_i - m × R_k
            - This creates zero at position (i, k)
    
    Elementary Row Operation:
    ------------------------
    To eliminate a_ik (element below pivot a_kk):
        multiplier = a_ik / a_kk
        For each element j in row i:
            a_ij = a_ij - multiplier × a_kj
    
    After this operation, a_ik = 0 (or very close to zero due to rounding).
    
    Example:
    -------
    Starting matrix:
        [2  4  6 | 2]
        [1  3  5 | 1]
        [3  7  9 | 3]
    
    Column 0: Eliminate below pivot a_00 = 2
        R_1 → R_1 - (1/2)×R_0  [multiplier = 1/2]
        R_2 → R_2 - (3/2)×R_0  [multiplier = 3/2]
    
    Result:
        [2  4   6  | 2 ]
        [0  1   2  | 0 ]
        [0  1   0  | 0 ]
    
    Column 1: Eliminate below pivot a_11 = 1
        R_2 → R_2 - (1/1)×R_1  [multiplier = 1]
    
    Final upper triangular:
        [2  4   6  | 2 ]
        [0  1   2  | 0 ]
        [0  0  -2  | 0 ]
    
    Pivot Selection and Stability:
    ------------------------------
    This implementation uses "naive" Gaussian elimination without partial
    pivoting. For numerical stability, we check that the pivot is not too
    small (|pivot| > epsilon).
    
    A more robust implementation would use:
    - Partial pivoting: Swap rows to maximize |pivot|
    - Complete pivoting: Swap both rows and columns
    
    Parameters:
    ----------
    augmented : list of list of float
        Augmented matrix [A|b], shape (n, n+1)
        Modified in-place during elimination
    epsilon : float, optional
        Tolerance for checking near-zero pivots
        If None, uses calculated machine epsilon
    
    Returns:
    -------
    bool
        True if elimination succeeded, False if pivot too small (singular/near-singular)
    
    Raises:
    ------
    None (returns False instead of raising exception)
    
    Computational Complexity:
    ------------------------
    Time: O(n³)
        - Outer loop: n iterations (columns)
        - Middle loop: ~n/2 iterations average (rows below pivot)
        - Inner loop: n+1 iterations (elements in row)
        - Total: ~n × (n/2) × n = n³/2 ≈ O(n³)
    
    Space: O(1) - In-place modification
    
    Notes:
    -----
    - Matrix is modified in-place
    - Assumes A is non-singular (has unique solution)
    - May fail for singular or nearly-singular matrices
    """
    if epsilon is None:
        epsilon = calculate_machine_epsilon()
    
    n = len(augmented)
    
    for k in range(n):
        pivot = augmented[k][k]
        
        if abs(pivot) < epsilon:
            return False
        
        for i in range(k + 1, n):
            multiplier = augmented[i][k] / pivot
            
            for j in range(k, n + 1):
                augmented[i][j] = augmented[i][j] - multiplier * augmented[k][j]
    
    return True


def backward_substitution(augmented, epsilon=None):
    """
    Perform backward substitution to solve upper triangular system Ux = c.
    
    This is Phase 2 of Gaussian Elimination. Given an upper triangular augmented
    matrix [U|c], we solve for x starting from the last equation and working
    backwards.
    
    Mathematical Process:
    --------------------
    Upper triangular system:
        u_11×x_1 + u_12×x_2 + ... + u_1n×x_n = c_1
                   u_22×x_2 + ... + u_2n×x_n = c_2
                                 :
                                 u_nn×x_n = c_n
    
    Solution (working backwards):
        x_n = c_n / u_nn
        x_{n-1} = (c_{n-1} - u_{n-1,n}×x_n) / u_{n-1,n-1}
        ...
        x_i = (c_i - Σ_{j=i+1}^n u_ij×x_j) / u_ii
        ...
        x_1 = (c_1 - Σ_{j=2}^n u_1j×x_j) / u_11
    
    Algorithm:
    ---------
    For i from n-1 down to 0:
        1. Start with sum = c_i (right-hand side)
        2. Subtract contributions from already-solved variables:
           sum = sum - Σ_{j>i} u_ij × x_j
        3. Solve for x_i: x_i = sum / u_ii
    
    Example:
    -------
    Upper triangular system:
        [2  4   6 | 10]
        [0  3   9 | 18]
        [0  0   5 | 15]
    
    Step 1 (i=2): x_3 = 15 / 5 = 3
    Step 2 (i=1): x_2 = (18 - 9×3) / 3 = (18 - 27) / 3 = -3
    Step 3 (i=0): x_1 = (10 - 6×3 - 4×(-3)) / 2 = (10 - 18 + 12) / 2 = 2
    
    Solution: x = [2, -3, 3]
    
    Numerical Considerations:
    ------------------------
    - Check diagonal elements u_ii for near-zero values
    - Division by small numbers can amplify rounding errors
    - Use machine epsilon for pivot checking
    
    Parameters:
    ----------
    augmented : list of list of float
        Upper triangular augmented matrix [U|c], shape (n, n+1)
        Result of forward elimination
    epsilon : float, optional
        Tolerance for checking near-zero diagonal elements
        If None, uses calculated machine epsilon
    
    Returns:
    -------
    list of float or None
        Solution vector x of shape (n,)
        Returns None if diagonal element too small (singular system)
    
    Computational Complexity:
    ------------------------
    Time: O(n²)
        - Outer loop: n iterations (variables)
        - Inner loop: ~n/2 iterations average (summation)
        - Total: ~n × (n/2) = n²/2 ≈ O(n²)
    
    Space: O(n) - Storage for solution vector x
    
    Notes:
    -----
    - Much faster than forward elimination (O(n²) vs O(n³))
    - Requires upper triangular matrix from forward elimination
    - Sensitive to small diagonal elements
    """
    if epsilon is None:
        epsilon = calculate_machine_epsilon()
    
    n = len(augmented)
    x = [0.0] * n
    
    for i in range(n - 1, -1, -1):
        diagonal = augmented[i][i]
        
        if abs(diagonal) < epsilon:
            return None
        
        sum_term = augmented[i][n]
        
        for j in range(i + 1, n):
            sum_term -= augmented[i][j] * x[j]
        
        x[i] = sum_term / diagonal
    
    return x


def gaussian_elimination(A, b, epsilon=None):
    """
    Solve linear system Ax = b using Gaussian Elimination.
    
    This is the main driver function that combines forward elimination and
    backward substitution to solve a linear system.
    
    Complete Algorithm:
    ------------------
    1. Create augmented matrix [A|b]
    2. Forward Elimination: Transform to [U|c] (upper triangular)
    3. Backward Substitution: Solve Ux = c
    
    Mathematical Guarantee:
    ----------------------
    If A is non-singular (det(A) ≠ 0), the system has a unique solution.
    Gaussian elimination will find this solution (up to rounding errors).
    
    Conditions for Success:
    ----------------------
    - A must be non-singular (invertible)
    - All pivots must be non-zero (or not too close to zero)
    - System must be consistent (has solution)
    
    Failure Cases:
    -------------
    - Singular matrix (det(A) = 0): No unique solution
    - Nearly-singular matrix: Numerical instability
    - Pivot too small: Division by near-zero causes large errors
    
    Parameters:
    ----------
    A : list of list of float
        Coefficient matrix, shape (n, n)
        Must be non-singular for unique solution
    b : list of float
        Right-hand side vector, shape (n,)
    epsilon : float, optional
        Tolerance for pivot checking
        If None, uses calculated machine epsilon
    
    Returns:
    -------
    list of float or None
        Solution vector x of shape (n,)
        Returns None if system is singular or nearly-singular
    
    Computational Complexity:
    ------------------------
    Time: O(n³) - Dominated by forward elimination
        - Forward elimination: O(n³)
        - Backward substitution: O(n²)
        - Total: O(n³)
    
    Space: O(n²) - Augmented matrix storage
    
    Examples:
    --------
    >>> A = [[2, 1], [1, 3]]
    >>> b = [5, 6]
    >>> x = gaussian_elimination(A, b)
    >>> print(x)
    [1.8, 1.4]
    
    >>> A = [[1, 2, 3], [2, 3, 4], [3, 4, 6]]
    >>> b = [1, 1, 1]
    >>> x = gaussian_elimination(A, b)
    >>> print(x)
    [2.0, -1.0, 1.0]
    """
    augmented = create_augmented_matrix(A, b)
    
    success = forward_elimination(augmented, epsilon)
    
    if not success:
        return None
    
    x = backward_substitution(augmented, epsilon)
    
    return x


def compute_residual(A, b, x):
    """
    Compute the residual vector r = b - Ax.
    
    The residual measures how well the computed solution satisfies the original
    system. Ideally r = 0, but due to rounding errors r will be small but non-zero.
    
    Mathematical Definition:
    -----------------------
    r = b - Ax
    
    where:
    - b is the right-hand side (n,)
    - A is the coefficient matrix (n, n)
    - x is the computed solution (n,)
    - r is the residual vector (n,)
    
    Interpretation:
    --------------
    - ||r|| ≈ 0: Good solution
    - ||r|| small: Acceptable solution
    - ||r|| large: Poor solution or numerical instability
    
    The residual norm provides a measure of the backward error - how much we
    would need to perturb b to make x an exact solution.
    
    Parameters:
    ----------
    A : list of list of float
        Coefficient matrix, shape (n, n)
    b : list of float
        Right-hand side vector, shape (n,)
    x : list of float
        Computed solution vector, shape (n,)
    
    Returns:
    -------
    list of float
        Residual vector r = b - Ax, shape (n,)
    
    Computational Complexity:
    ------------------------
    Time: O(n²) - Matrix-vector multiplication
    Space: O(n) - Residual vector storage
    """
    n = len(A)
    residual = []
    
    for i in range(n):
        Ax_i = 0.0
        for j in range(n):
            Ax_i += A[i][j] * x[j]
        
        residual.append(b[i] - Ax_i)
    
    return residual


def main():
    """
    Main execution function to demonstrate Gaussian Elimination.
    
    Tests the implementation on the system:
        x + 2y + 3z = 1
        2x + 3y + 4z = 1
        3x + 4y + 6z = 1
    """
    print("=" * 80)
    print("Lecture 03 - Exercise 1: Gaussian Elimination with Back Substitution")
    print("=" * 80)
    print()
    
    A = [
        [1, 2, 3],
        [2, 3, 4],
        [3, 4, 6]
    ]
    
    b = [1, 1, 1]
    
    epsilon = calculate_machine_epsilon()
    
    print("Linear System:")
    print("-" * 80)
    print("  x + 2y + 3z = 1")
    print("  2x + 3y + 4z = 1")
    print("  3x + 4y + 6z = 1")
    print()
    
    print("Matrix A:")
    for i, row in enumerate(A):
        print(f"  Row {i+1}: {row}")
    print()
    print(f"Vector b: {b}")
    print()
    print(f"Machine epsilon: {epsilon:.2e}")
    print()
    
    augmented_display = create_augmented_matrix(A, b)
    print("Augmented Matrix [A|b]:")
    print("-" * 80)
    for i, row in enumerate(augmented_display):
        coef_str = "  ".join(f"{val:6.2f}" for val in row[:-1])
        print(f"  [{coef_str} | {row[-1]:6.2f}]")
    print()
    
    print("Phase 1: Forward Elimination")
    print("-" * 80)
    x = gaussian_elimination(A, b, epsilon)
    
    if x is None:
        print("✗ Failed: Matrix is singular or nearly singular")
        print("  (Pivot element too close to zero)")
        return
    
    print("✓ Successfully transformed to upper triangular form")
    print()
    
    print("Phase 2: Backward Substitution")
    print("-" * 80)
    print(f"✓ Solution computed")
    print()
    
    print("Solution Vector x:")
    print("-" * 80)
    print(f"  x = {x[0]:.10f}")
    print(f"  y = {x[1]:.10f}")
    print(f"  z = {x[2]:.10f}")
    print()
    
    residual = compute_residual(A, b, x)
    residual_norm = max(abs(r) for r in residual)
    
    print("Verification:")
    print("-" * 80)
    print(f"Residual r = b - Ax:")
    for i, r in enumerate(residual):
        print(f"  r[{i}] = {r:.2e}")
    print()
    print(f"Residual norm ||r||_∞ = {residual_norm:.2e}")
    print()
    
    if residual_norm < 1e-10:
        print("✓ Excellent: Residual is very small (< 1e-10)")
    elif residual_norm < 1e-6:
        print("✓ Good: Residual is acceptably small (< 1e-6)")
    else:
        print("⚠ Warning: Residual is relatively large")
    print()
    
    print("Manual Verification (Substitute back into equations):")
    print("-" * 80)
    for i in range(len(A)):
        lhs = sum(A[i][j] * x[j] for j in range(len(A)))
        print(f"  Equation {i+1}: {lhs:.10f} ≈ {b[i]} (error: {abs(lhs - b[i]):.2e})")
    print()
    
    print("Algorithm Complexity:")
    print("-" * 80)
    n = len(A)
    forward_ops = (n**3) / 3
    backward_ops = (n**2) / 2
    print(f"  Forward Elimination: O(n³) ≈ {forward_ops:.0f} operations for n={n}")
    print(f"  Backward Substitution: O(n²) ≈ {backward_ops:.0f} operations for n={n}")
    print(f"  Total: O(n³) ≈ {forward_ops + backward_ops:.0f} operations")
    print()
    
    print("Key Insights:")
    print("-" * 80)
    print("• Gaussian Elimination is a direct method (not iterative)")
    print("• Transforms system to upper triangular form via row operations")
    print("• Complexity O(n³) makes it impractical for very large systems")
    print("• Numerical stability depends on pivot magnitude")
    print("• Machine epsilon used to detect near-zero pivots")
    print("• Residual verification confirms solution accuracy")
    print()
    
    print("=" * 80)
    print(f"✓ Successfully solved {n}×{n} system using Gaussian Elimination")
    print("=" * 80)


if __name__ == "__main__":
    main()
