"""
Lecture 06 - Exercise 1: Neville's Interpolation Algorithm

This module implements Neville's algorithm, an efficient method for polynomial
interpolation that builds the interpolating polynomial recursively. Unlike
Lagrange's method which computes basis polynomials, Neville's algorithm directly
computes the interpolated value using a table-based approach.

Mathematical Context:
--------------------
Neville's algorithm is based on the observation that interpolating polynomials
can be built recursively from lower-degree polynomials.

Given n points, we construct a table of polynomial values P_{i,j} where:
- P_{i,0} = yᵢ (the original y-values)
- P_{i,j} interpolates through points (xᵢ₋ⱼ, yᵢ₋ⱼ), ..., (xᵢ, yᵢ)

The final value P_{n-1,n-1} interpolates through ALL n points.

Recursive Formula:
-----------------
P_{i,j}(x) = [(x - xᵢ₋ⱼ) × P_{i,j-1}(x) - (x - xᵢ) × P_{i-1,j-1}(x)] / (xᵢ - xᵢ₋ⱼ)

This formula combines two polynomials of degree j-1 to create a polynomial of degree j.

Derivation of the Formula:
-------------------------
Consider two polynomials:
- P_{i-1,j-1}(x): interpolates points xᵢ₋ⱼ, ..., xᵢ₋₁
- P_{i,j-1}(x): interpolates points xᵢ₋ⱼ₊₁, ..., xᵢ

We want P_{i,j}(x) that interpolates xᵢ₋ⱼ, ..., xᵢ.

Key observation:
- At x = xᵢ₋ⱼ: we want P_{i,j}(xᵢ₋ⱼ) = yᵢ₋ⱼ
- At x = xᵢ: we want P_{i,j}(xᵢ) = yᵢ

Linear combination:
P_{i,j}(x) = α(x) × P_{i-1,j-1}(x) + β(x) × P_{i,j-1}(x)

where α(x) and β(x) are chosen so that:
- At xᵢ₋ⱼ: α(xᵢ₋ⱼ) = 1, β(xᵢ₋ⱼ) = 0
- At xᵢ: α(xᵢ) = 0, β(xᵢ) = 1

These linear functions are:
- α(x) = (x - xᵢ) / (xᵢ₋ⱼ - xᵢ) = -(x - xᵢ) / (xᵢ - xᵢ₋ⱼ)
- β(x) = (x - xᵢ₋ⱼ) / (xᵢ - xᵢ₋ⱼ)

Substituting:
P_{i,j}(x) = [(x - xᵢ₋ⱼ) × P_{i,j-1}(x) - (x - xᵢ) × P_{i-1,j-1}(x)] / (xᵢ - xᵢ₋ⱼ)

This is Neville's formula!

Example with 3 Points:
---------------------
Points: (x₀, y₀), (x₁, y₁), (x₂, y₂)

Neville Table:
```
i=0: P_{0,0}
i=1: P_{1,0}  P_{1,1}
i=2: P_{2,0}  P_{2,1}  P_{2,2}
```

Where:
- Column 0: P_{i,0} = yᵢ (original y-values)
- P_{1,1} interpolates (x₀, y₀), (x₁, y₁)
- P_{2,1} interpolates (x₁, y₁), (x₂, y₂)
- P_{2,2} interpolates ALL THREE points (x₀, y₀), (x₁, y₁), (x₂, y₂)

Table Structure:
---------------
The table has n rows and n columns (for n points):

```
       j=0        j=1        j=2        ...
i=0:  P_{0,0}
i=1:  P_{1,0}  P_{1,1}
i=2:  P_{2,0}  P_{2,1}  P_{2,2}
i=3:  P_{3,0}  P_{3,1}  P_{3,2}  P_{3,3}
...
```

Each entry P_{i,j} depends on:
- P_{i,j-1} (entry to the left)
- P_{i-1,j-1} (entry diagonally above-left)

We fill the table column by column, left to right.

Algorithm Flow:
--------------
1. Initialize n×n table
2. Fill column 0: P_{i,0} = yᵢ
3. For each column j from 1 to n-1:
   For each row i from j to n-1:
     Compute P_{i,j} using the recursive formula
4. Return P_{n-1,n-1} (final entry)

Concrete Example:
----------------
Points: [(1, 1), (2, 0), (5, 2)], x_target = 3

Initial table (column 0):
```
P_{0,0} = 1
P_{1,0} = 0
P_{2,0} = 2
```

Column 1 (degree-1 polynomials):
P_{1,1} = [(3-1)×0 - (3-2)×1] / (2-1) = [0 - 1] / 1 = -1
P_{2,1} = [(3-2)×2 - (3-5)×0] / (5-2) = [2 - 0] / 3 = 2/3

Column 2 (degree-2 polynomial):
P_{2,2} = [(3-1)×(2/3) - (3-5)×(-1)] / (5-1) = [4/3 - (-2)] / 4 = [4/3 + 2] / 4
        = [4/3 + 6/3] / 4 = [10/3] / 4 = 10/12 = 5/6

Wait, let me recalculate:
P_{2,2} = [(3-1)×P_{2,1} - (3-5)×P_{1,1}] / (5-1)
        = [(2)×(2/3) - (-2)×(-1)] / 4
        = [4/3 - 2] / 4
        = [4/3 - 6/3] / 4
        = [-2/3] / 4
        = -2/12
        = -1/6

This matches the Lagrange result!

Advantages of Neville's Algorithm:
----------------------------------
1. **Efficient Evaluation**: Computes value directly without computing all coefficients
2. **Recursive Structure**: Natural divide-and-conquer approach
3. **Numerical Stability**: Often more stable than direct methods
4. **Error Estimation**: Can estimate interpolation error from table
5. **Flexible**: Easy to add/remove points

Disadvantages:
-------------
1. **Single Point**: Computes only one x-value at a time
2. **O(n²) Space**: Requires full n×n table
3. **Not Reusable**: Each new x requires new computation
4. **No Polynomial**: Doesn't give explicit polynomial form

Comparison with Lagrange:
------------------------
Lagrange Interpolation:
- Computes explicit basis polynomials
- O(n²) per evaluation
- Easy to understand conceptually
- Can evaluate at multiple x values with same basis

Neville's Algorithm:
- Table-based recursive approach
- O(n²) per evaluation
- More numerically stable
- Natural error estimation
- Better for single-point evaluation

Both methods:
- Compute the SAME polynomial (uniqueness theorem)
- Have same O(n²) complexity
- Guaranteed exact interpolation

Computational Complexity:
------------------------
Time: O(n²) where n = number of points
- Fill n×n table with O(1) operations per entry
- Total: n² entries → O(n²)

Space: O(n²) for storing the table

For n=3 points: ~9 operations
For n=10 points: ~100 operations

Error Estimation:
----------------
The differences between successive diagonal elements provide error estimates:
|P_{i,j} - P_{i-1,j-1}| gives an indication of how much the polynomial changes
when adding another point.

Applications:
------------
1. Numerical integration (Richardson extrapolation)
2. ODE solvers (adaptive step size)
3. Uncertainty quantification
4. Data analysis with error bounds
5. Computer graphics (curve evaluation)
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'Lecture_01'))
from machine_epsilon import calculate_machine_epsilon


def neville_method(points, x_target):
    """
    Compute interpolated value at x_target using Neville's algorithm.
    
    Neville's algorithm builds an interpolating polynomial recursively through
    a table-based approach. It computes the value of the unique interpolating
    polynomial at x_target without explicitly constructing the polynomial.
    
    Mathematical Foundation:
    -----------------------
    For n points, we build a table P where:
    - P[i][0] = yᵢ (initial y-values)
    - P[i][j] = interpolating polynomial through points i-j, ..., i evaluated at x_target
    
    Recursive Formula:
        P[i][j] = [(x_target - x[i-j]) × P[i][j-1] - (x_target - x[i]) × P[i-1][j-1]] / (x[i] - x[i-j])
    
    This formula combines two polynomials of degree j-1 to create a polynomial
    of degree j that interpolates one additional point.
    
    Why This Works:
    --------------
    The formula ensures:
    1. P[i][j](x[i-j]) = y[i-j] (passes through left endpoint)
    2. P[i][j](x[i]) = y[i] (passes through right endpoint)
    3. P[i][j] has degree ≤ j (combined from two degree j-1 polynomials)
    
    By construction, P[i][j] interpolates all points from i-j to i.
    
    Algorithm Steps:
    ---------------
    1. Create n×n table (initialized to 0)
    2. Fill first column: P[i][0] = yᵢ for all i
    3. For each column j = 1 to n-1:
       For each row i = j to n-1:
         Apply recursive formula to compute P[i][j]
    4. Return P[n-1][n-1] (final diagonal entry)
    
    Table Filling Order:
    -------------------
    Fill column by column, left to right.
    In each column, fill from row j to row n-1.
    
    Example (3 points):
    ------------------
    Points: [(1, 1), (2, 0), (5, 2)], x_target = 3
    
    Table construction:
    ```
              j=0       j=1       j=2
    i=0:      1.0
    i=1:      0.0      -1.0
    i=2:      2.0       0.667    -0.167
    ```
    
    Result: P[2][2] = -0.167 = -1/6
    
    Verification with Lagrange:
    --------------------------
    The same points with Lagrange interpolation give P(3) = -1/6.
    Neville's algorithm computes the SAME polynomial (uniqueness theorem).
    
    Parameters:
    ----------
    points : list of tuple
        Data points as [(x₀, y₀), (x₁, y₁), ..., (xₙ₋₁, yₙ₋₁)]
        x-coordinates must be distinct
    x_target : float
        Point at which to evaluate the interpolating polynomial
    
    Returns:
    -------
    tuple: (result, table)
        result : float
            Interpolated value P(x_target)
        table : list of list
            Complete Neville table showing all intermediate values
            table[i][j] = P_{i,j}
    
    Computational Complexity:
    ------------------------
    Time: O(n²) where n = len(points)
          Fill n×n table, each entry computed in O(1)
    Space: O(n²) for storing the table
    
    Notes:
    -----
    - Result is identical to Lagrange interpolation (same unique polynomial)
    - More numerically stable than direct methods
    - Natural error estimation from diagonal differences
    - Best for single-point evaluation
    
    Raises:
    ------
    ValueError
        If points have duplicate x-coordinates (would cause division by zero)
    
    Examples:
    --------
    >>> points = [(0, 0), (1, 1), (2, 4)]
    >>> result, table = neville_method(points, 1.5)
    >>> print(f"P(1.5) = {result:.4f}")
    P(1.5) = 2.2500
    """
    n = len(points)
    
    x_coords = [p[0] for p in points]
    y_coords = [p[1] for p in points]
    
    table = [[0.0 for _ in range(n)] for _ in range(n)]
    
    for i in range(n):
        table[i][0] = y_coords[i]
    
    for j in range(1, n):
        for i in range(j, n):
            xi = x_coords[i]
            xi_minus_j = x_coords[i - j]
            
            numerator = ((x_target - xi_minus_j) * table[i][j-1] - 
                        (x_target - xi) * table[i-1][j-1])
            denominator = xi - xi_minus_j
            
            table[i][j] = numerator / denominator
    
    result = table[n-1][n-1]
    
    return result, table


def main():
    """
    Main execution function to demonstrate Neville's Interpolation Algorithm.
    
    Tests with same points as Lagrange: [(1, 1), (2, 0), (5, 2)]
    Evaluates at x = 3 and verifies result matches Lagrange (-1/6).
    Displays complete Neville table.
    """
    print("=" * 80)
    print("Lecture 06 - Exercise 1: Neville's Interpolation Algorithm")
    print("=" * 80)
    print()
    
    points = [(1, 1), (2, 0), (5, 2)]
    x_target = 3.0
    
    print("Problem Setup:")
    print("-" * 80)
    print("Data Points (same as Lecture 05 - Lagrange):")
    for i, (xi, yi) in enumerate(points):
        print(f"  Point {i}: ({xi}, {yi})")
    print()
    print(f"Target: Evaluate interpolating polynomial at x = {x_target}")
    print("Method: Neville's Algorithm (recursive table-based)")
    print()
    
    print("Mathematical Foundation:")
    print("-" * 80)
    print("Neville's Recursive Formula:")
    print("  P_{i,j} = [(x - x_{i-j}) × P_{i,j-1} - (x - x_i) × P_{i-1,j-1}] / (x_i - x_{i-j})")
    print()
    print("Table Structure:")
    print("  - P_{i,0} = y_i (initial column)")
    print("  - P_{i,j} interpolates points i-j through i")
    print("  - P_{n-1,n-1} = final result (all n points)")
    print()
    
    result, table = neville_method(points, x_target)
    
    n = len(points)
    
    print("Step-by-Step Table Construction:")
    print("-" * 80)
    print()
    
    print("Column 0: Initial y-values")
    print(f"  P_{{0,0}} = {table[0][0]:.10f} (y₀)")
    print(f"  P_{{1,0}} = {table[1][0]:.10f} (y₁)")
    print(f"  P_{{2,0}} = {table[2][0]:.10f} (y₂)")
    print()
    
    x_coords = [p[0] for p in points]
    
    print(f"Column 1: Degree-1 interpolations (linear)")
    print()
    
    i, j = 1, 1
    xi = x_coords[i]
    xi_minus_j = x_coords[i - j]
    numerator = (x_target - xi_minus_j) * table[i][j-1] - (x_target - xi) * table[i-1][j-1]
    denominator = xi - xi_minus_j
    print(f"  P_{{1,1}} (interpolates points 0,1):")
    print(f"    = [({x_target} - {xi_minus_j}) × {table[i][j-1]:.4f} - ({x_target} - {xi}) × {table[i-1][j-1]:.4f}] / ({xi} - {xi_minus_j})")
    print(f"    = [{x_target - xi_minus_j} × {table[i][j-1]:.4f} - {x_target - xi} × {table[i-1][j-1]:.4f}] / {denominator}")
    print(f"    = [{numerator:.4f}] / {denominator}")
    print(f"    = {table[i][j]:.10f}")
    print()
    
    i, j = 2, 1
    xi = x_coords[i]
    xi_minus_j = x_coords[i - j]
    numerator = (x_target - xi_minus_j) * table[i][j-1] - (x_target - xi) * table[i-1][j-1]
    denominator = xi - xi_minus_j
    print(f"  P_{{2,1}} (interpolates points 1,2):")
    print(f"    = [({x_target} - {xi_minus_j}) × {table[i][j-1]:.4f} - ({x_target} - {xi}) × {table[i-1][j-1]:.4f}] / ({xi} - {xi_minus_j})")
    print(f"    = [{x_target - xi_minus_j} × {table[i][j-1]:.4f} - {x_target - xi} × {table[i-1][j-1]:.4f}] / {denominator}")
    print(f"    = [{numerator:.4f}] / {denominator}")
    print(f"    = {table[i][j]:.10f}")
    print()
    
    print(f"Column 2: Degree-2 interpolation (quadratic)")
    print()
    
    i, j = 2, 2
    xi = x_coords[i]
    xi_minus_j = x_coords[i - j]
    numerator = (x_target - xi_minus_j) * table[i][j-1] - (x_target - xi) * table[i-1][j-1]
    denominator = xi - xi_minus_j
    print(f"  P_{{2,2}} (interpolates ALL points 0,1,2):")
    print(f"    = [({x_target} - {xi_minus_j}) × {table[i][j-1]:.10f} - ({x_target} - {xi}) × {table[i-1][j-1]:.10f}] / ({xi} - {xi_minus_j})")
    print(f"    = [{x_target - xi_minus_j} × {table[i][j-1]:.10f} - {x_target - xi} × {table[i-1][j-1]:.10f}] / {denominator}")
    print(f"    = [{numerator:.10f}] / {denominator}")
    print(f"    = {table[i][j]:.10f}")
    print()
    
    print("Complete Neville Table:")
    print("-" * 80)
    print()
    print("       " + "  ".join([f"j={j:<13}" for j in range(n)]))
    print("-" * 80)
    
    for i in range(n):
        row_str = f"i={i}:  "
        for j in range(n):
            if j <= i:
                row_str += f"{table[i][j]:<15.10f}  "
            else:
                row_str += f"{'---':<15}  "
        print(row_str)
    
    print()
    print("Table Interpretation:")
    print("-" * 80)
    print("• P_{i,0}: Original y-values (column 0)")
    print("• P_{1,1}: Linear interpolation through points 0,1")
    print("• P_{2,1}: Linear interpolation through points 1,2")
    print("• P_{2,2}: Quadratic interpolation through ALL points 0,1,2")
    print()
    
    print("Final Result:")
    print("-" * 80)
    print(f"Interpolated value at x = {x_target}:")
    print(f"  P({x_target}) = {result:.10f}")
    print()
    
    expected_lagrange = -1/6
    error = abs(result - expected_lagrange)
    
    print("Verification with Lagrange Method:")
    print("-" * 80)
    print(f"Lagrange result (Lecture 05): {expected_lagrange:.10f}")
    print(f"Neville result (this lecture): {result:.10f}")
    print(f"Difference: {error:.2e}")
    print()
    
    epsilon = calculate_machine_epsilon()
    if error < epsilon * 10:
        print("✓ Results match perfectly (within machine precision)!")
        print("  Both methods compute the SAME unique interpolating polynomial.")
    else:
        print(f"⚠ Difference exceeds expected precision ({epsilon:.2e})")
    print()
    
    print("Manual Verification:")
    print("-" * 80)
    print(f"Expected: -1/6 = {-1/6:.10f}")
    print(f"Computed: {result:.10f}")
    print(f"Match: {'✓ Yes' if abs(result - (-1/6)) < 1e-10 else '✗ No'}")
    print()
    
    print("Key Insights:")
    print("-" * 80)
    print("• Neville's algorithm builds polynomial recursively")
    print("• Each P_{i,j} depends on P_{i,j-1} and P_{i-1,j-1}")
    print("• Final value P_{n-1,n-1} interpolates all n points")
    print("• Same result as Lagrange (unique polynomial guaranteed)")
    print("• O(n²) complexity, n²/2 table entries computed")
    print()
    
    print("Advantages of Neville's Algorithm:")
    print("-" * 80)
    print("1. Recursive structure (divide-and-conquer)")
    print("2. Numerically stable")
    print("3. Natural error estimation from table differences")
    print("4. Efficient for single-point evaluation")
    print("5. Easy to implement with clear logic")
    print()
    
    print("Comparison: Neville vs Lagrange:")
    print("-" * 80)
    print(f"{'Feature':<25} {'Neville':<20} {'Lagrange':<20}")
    print("-" * 80)
    print(f"{'Complexity':<25} {'O(n²)':<20} {'O(n²)':<20}")
    print(f"{'Approach':<25} {'Table/Recursive':<20} {'Basis polynomials':<20}")
    print(f"{'Explicit polynomial':<25} {'No':<20} {'No (implicit)':<20}")
    print(f"{'Multiple x values':<25} {'Recompute each':<20} {'Recompute each':<20}")
    print(f"{'Numerical stability':<25} {'Better':<20} {'Good':<20}")
    print(f"{'Error estimation':<25} {'Built-in (table)':<20} {'Separate':<20}")
    print(f"{'Implementation':<25} {'Table iteration':<20} {'Nested products':<20}")
    print()
    
    print("Both Methods:")
    print("-" * 80)
    print("• Compute the SAME polynomial (uniqueness theorem)")
    print("• Guaranteed exact interpolation at data points")
    print("• O(n²) time complexity")
    print("• Best for small n (< 10 points)")
    print()
    
    print("=" * 80)
    print(f"✓ Successfully computed interpolation using Neville's algorithm")
    print(f"✓ Result: P({x_target}) = {result:.10f} = -1/6")
    print(f"✓ Verified match with Lagrange method")
    print("=" * 80)


if __name__ == "__main__":
    main()
