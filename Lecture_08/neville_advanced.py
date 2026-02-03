"""
Lecture 08 - Exercise 1: Advanced Neville's Interpolation

This module implements Neville's algorithm for polynomial interpolation,
demonstrating how to construct a degree-3 polynomial from 4 data points.

Mathematical Background:
-----------------------
Neville's algorithm is an efficient method for polynomial interpolation that
builds the interpolating polynomial recursively without explicitly forming
the polynomial coefficients.

Given n+1 data points, Neville's algorithm constructs a table where each
entry P_{i,j} represents the value of a polynomial of degree j that
interpolates j+1 consecutive points ending at point i.

Polynomial Interpolation Fundamentals:
--------------------------------------
**Uniqueness Theorem**:
Given n+1 distinct points (x₀, y₀), ..., (xₙ, yₙ), there exists a UNIQUE
polynomial P(x) of degree ≤ n such that P(xᵢ) = yᵢ for all i.

**Degree-3 Polynomial** (4 points):
For 4 points, we construct a polynomial of degree at most 3:
    P₃(x) = a₀ + a₁x + a₂x² + a₃x³

This polynomial:
- Passes through all 4 data points exactly
- Is unique (no other degree-3 polynomial fits all 4 points)
- Can be evaluated at any x (interpolation or extrapolation)

Neville's Recursive Formula:
----------------------------
The algorithm builds a table using this recursive relationship:

    P_{i,j}(x) = [(x - x_{i-j}) P_{i,j-1}(x) - (x - x_i) P_{i-1,j-1}(x)] / (x_i - x_{i-j})

Where:
- i: Current point index (row in table)
- j: Polynomial degree (column in table)
- P_{i,j}: Polynomial of degree j using points from (i-j) to i
- x: Target evaluation point

**Derivation of Formula**:
The formula comes from the property that P_{i,j}(x) must:
1. Pass through points x_{i-j}, ..., x_i
2. Reduce to P_{i,j-1}(x) at x = x_i
3. Reduce to P_{i-1,j-1}(x) at x = x_{i-j}

Using linear interpolation between these two polynomials:
    P_{i,j}(x) = λ(x) P_{i,j-1}(x) + (1-λ(x)) P_{i-1,j-1}(x)

Choosing λ(x) = (x - x_{i-j})/(x_i - x_{i-j}) gives the formula.

**Base Case**: P_{i,0}(x) = y_i (constant polynomial, degree 0)

Table Structure for 4 Points:
-----------------------------
For points (x₀, y₀), (x₁, y₁), (x₂, y₂), (x₃, y₃):

Row | j=0      j=1        j=2          j=3
----|------------------------------------------
 0  | P_{0,0}  --         --           --
 1  | P_{1,0}  P_{1,1}    --           --
 2  | P_{2,0}  P_{2,1}    P_{2,2}      --
 3  | P_{3,0}  P_{3,1}    P_{3,2}      P_{3,3}

Where:
- P_{i,0} = y_i (base case)
- P_{i,j} uses formula with P_{i,j-1} and P_{i-1,j-1}

Each entry represents:
- P_{0,0}: Constant (degree 0) at x₀
- P_{1,1}: Linear (degree 1) through x₀, x₁
- P_{2,2}: Quadratic (degree 2) through x₀, x₁, x₂
- P_{3,3}: Cubic (degree 3) through x₀, x₁, x₂, x₃ ← FINAL ANSWER

**Diagonal Interpretation**:
- Main diagonal (j=0): All y-values
- First off-diagonal (j=1): Linear interpolations
- Second off-diagonal (j=2): Quadratic interpolations
- Third off-diagonal (j=3): Cubic interpolation

Example Calculation Flow:
-------------------------
Given points: [(1,1), (2,0), (5,2), (7,3)], evaluate at x=3

**Step 1: Initialize base cases (j=0)**
    P_{0,0} = y₀ = 1
    P_{1,0} = y₁ = 0
    P_{2,0} = y₂ = 2
    P_{3,0} = y₃ = 3

**Step 2: Build j=1 column (linear interpolations)**
    P_{1,1} = [(3-1)P_{1,0} - (3-2)P_{0,0}] / (2-1)
            = [(2)(0) - (1)(1)] / 1
            = -1
    
    P_{2,1} = [(3-2)P_{2,0} - (3-5)P_{1,0}] / (5-2)
            = [(1)(2) - (-2)(0)] / 3
            = 2/3
    
    P_{3,1} = [(3-5)P_{3,0} - (3-7)P_{2,0}] / (7-5)
            = [(-2)(3) - (-4)(2)] / 2
            = 1

**Step 3: Build j=2 column (quadratic interpolations)**
    P_{2,2} = [(3-1)P_{2,1} - (3-5)P_{1,1}] / (5-1)
            = [(2)(2/3) - (-2)(-1)] / 4
            = (4/3 - 2) / 4
            = -1/6
    
    P_{3,2} = [(3-2)P_{3,1} - (3-7)P_{2,1}] / (7-2)
            = [(1)(1) - (-4)(2/3)] / 5
            = (1 + 8/3) / 5
            = 11/15

**Step 4: Build j=3 entry (cubic interpolation)**
    P_{3,3} = [(3-1)P_{3,2} - (3-7)P_{2,2}] / (7-1)
            = [(2)(11/15) - (-4)(-1/6)] / 6
            = (22/15 - 2/3) / 6
            = (22/15 - 10/15) / 6
            = 12/15 / 6
            = 4/5 / 3
            = 2/15

The final answer P₃(3) = P_{3,3} is the degree-3 polynomial
evaluated at x=3 that passes through all 4 points.

Computational Properties:
-------------------------
**Time Complexity**: O(n²)
- Build n columns
- Each column has up to n entries
- Each entry requires O(1) computation

**Space Complexity**: O(n²)
- Store full table of size n×n

**Numerical Stability**: Good
- No matrix inversion required
- Only addition, subtraction, multiplication, division
- Stable for well-spaced points

Advantages of Neville's Algorithm:
----------------------------------
1. **Incremental**: Can add points one at a time
2. **No matrix**: Avoids solving linear systems
3. **Efficient**: O(n²) vs O(n³) for direct methods
4. **One value**: Optimized for single evaluation point
5. **Stable**: Good numerical properties

Disadvantages:
--------------
1. **Multiple evaluations**: Must rebuild table for each x
2. **No polynomial**: Doesn't give explicit coefficients
3. **Memory**: Requires O(n²) storage for table

Comparison with Other Methods:
------------------------------
**Lagrange**:
- Explicit formula for polynomial
- O(n²) per evaluation
- Can evaluate at many points efficiently
- More prone to numerical errors

**Neville**:
- Recursive table construction
- O(n²) per evaluation
- Optimized for single point
- Better numerical stability

**Newton Divided Differences**:
- Builds coefficient table
- O(n²) preprocessing, O(n) per evaluation
- Best for multiple evaluations
- Provides error estimates

Our Test Case:
--------------
Points: [(1, 1), (2, 0), (5, 2), (7, 3)]
Target: x = 3

This represents a degree-3 polynomial interpolation problem:
- 4 points → unique degree-3 polynomial
- x = 3 is between x₁=2 and x₂=5 (interpolation, not extrapolation)
- Points not equally spaced (1, 2, 5, 7)
- Expected result should be reasonable (no wild oscillations)

Why This Example Matters:
-------------------------
1. Shows full Neville table for 4 points
2. Demonstrates recursive construction clearly
3. Target inside data range (safe interpolation)
4. Non-uniform spacing (realistic scenario)
5. Simple numbers (easy verification)

Mathematical Verification:
-------------------------
The computed value P₃(3) can be verified by:
1. Computing via Lagrange formula (should match exactly)
2. Checking that P₃(1)=1, P₃(2)=0, P₃(5)=2, P₃(7)=3
3. Confirming polynomial degree ≤ 3

Implementation Strategy:
-----------------------
1. Create 2D list for table storage
2. Initialize first column with y-values
3. Build table column by column (increasing degree)
4. Use nested loops for row iteration
5. Apply recursive formula at each entry
6. Return top-right corner (final answer)
"""


def neville_interpolation(points, x_target):
    """
    Compute polynomial interpolation using Neville's algorithm.
    
    Neville's algorithm builds a table of polynomial values recursively,
    where each entry represents a polynomial of increasing degree that
    interpolates an increasing number of consecutive data points.
    
    Mathematical Theory:
    -------------------
    Given n+1 points, we construct polynomials P_{i,j} where:
    - i: Index of the last point used (0 to n)
    - j: Degree of polynomial (0 to n)
    - P_{i,j} interpolates points from (i-j) to i
    
    The recursive formula is:
        P_{i,j}(x) = [(x - x_{i-j}) P_{i,j-1}(x) - (x - x_i) P_{i-1,j-1}(x)] / (x_i - x_{i-j})
    
    With base case:
        P_{i,0}(x) = y_i
    
    Derivation:
    ----------
    P_{i,j} must be a polynomial of degree j that satisfies:
        P_{i,j}(x_k) = y_k  for k = i-j, i-j+1, ..., i
    
    Consider two lower-degree polynomials:
    - P_{i-1,j-1}: degree j-1, interpolates points (i-j) to (i-1)
    - P_{i,j-1}: degree j-1, interpolates points (i-j+1) to i
    
    We combine them with linear interpolation:
        P_{i,j}(x) = λ(x) P_{i,j-1}(x) + (1-λ(x)) P_{i-1,j-1}(x)
    
    Choose λ(x) so that:
        P_{i,j}(x_{i-j}) = y_{i-j}  (left boundary)
        P_{i,j}(x_i) = y_i          (right boundary)
    
    This requires:
        λ(x) = (x - x_{i-j}) / (x_i - x_{i-j})
    
    Substituting and simplifying gives the recursive formula.
    
    Algorithm Steps:
    ---------------
    1. Initialize n×n table with None
    2. Fill first column (j=0) with y-values: P_{i,0} = y_i
    3. For each column j from 1 to n:
       For each row i from j to n:
           Apply recursive formula using P_{i,j-1} and P_{i-1,j-1}
    4. Return P_{n,n} (top-right corner)
    
    Table Construction for n=3 (4 points):
    --------------------------------------
    After initialization (j=0):
        [y₀,  --,  --,  --]
        [y₁,  --,  --,  --]
        [y₂,  --,  --,  --]
        [y₃,  --,  --,  --]
    
    After j=1 (linear):
        [y₀,  --,   --,   --]
        [y₁, P₁₁,   --,   --]
        [y₂, P₂₁,   --,   --]
        [y₃, P₃₁,   --,   --]
    
    After j=2 (quadratic):
        [y₀,  --,   --,   --]
        [y₁, P₁₁,   --,   --]
        [y₂, P₂₁,  P₂₂,   --]
        [y₃, P₃₁,  P₃₂,   --]
    
    After j=3 (cubic):
        [y₀,  --,   --,   --]
        [y₁, P₁₁,   --,   --]
        [y₂, P₂₁,  P₂₂,   --]
        [y₃, P₃₁,  P₃₂,  P₃₃]  ← Answer is P₃₃
    
    Complexity Analysis:
    -------------------
    Time: O(n²)
        - n columns to build
        - Each column has up to n entries
        - Each entry: O(1) arithmetic
    
    Space: O(n²)
        - Full table storage
        - Could be optimized to O(n) with two columns
    
    Parameters:
    ----------
    points : list of tuple
        List of (x, y) data points
        Must have at least 1 point
        x-coordinates must be distinct
    x_target : float
        Point at which to evaluate the interpolating polynomial
    
    Returns:
    -------
    tuple: (result, table)
        result: float - P_n(x_target), the interpolated value
        table: list of list - Full Neville table for inspection
    
    Examples:
    --------
    >>> points = [(1, 1), (2, 4), (3, 9)]
    >>> result, table = neville_interpolation(points, 2.5)
    >>> # Should give value close to f(x)=x² at x=2.5
    
    Notes:
    -----
    - Works for any number of points (n+1 ≥ 1)
    - Numerically stable for well-spaced points
    - Returns full table for educational purposes
    - For production, only return final result
    """
    n = len(points)
    
    table = [[None for _ in range(n)] for _ in range(n)]
    
    for i in range(n):
        table[i][0] = points[i][1]
    
    for j in range(1, n):
        for i in range(j, n):
            x_i = points[i][0]
            x_i_minus_j = points[i - j][0]
            
            numerator = (x_target - x_i_minus_j) * table[i][j - 1] - (x_target - x_i) * table[i - 1][j - 1]
            denominator = x_i - x_i_minus_j
            
            table[i][j] = numerator / denominator
    
    result = table[n - 1][n - 1]
    
    return result, table


def main():
    """
    Main function: Demonstrate Neville's algorithm with 4 points.
    
    Uses concise output as specified:
    - Clear header
    - Input data
    - Neville table
    - Final result
    """
    print("=" * 60)
    print("Lecture 08 - Advanced Neville's Interpolation")
    print("=" * 60)
    print()
    
    points = [(1, 1), (2, 0), (5, 2), (7, 3)]
    x_target = 3
    
    print("Input:")
    print(f"  Points: {points}")
    print(f"  Target: x = {x_target}")
    print()
    
    result, table = neville_interpolation(points, x_target)
    
    print("Neville Table (4x4):")
    print("-" * 60)
    print(f"{'Row':<6} {'j=0':<15} {'j=1':<15} {'j=2':<15} {'j=3':<15}")
    print("-" * 60)
    
    for i in range(len(table)):
        row_str = f"  {i:<4}"
        for j in range(len(table[i])):
            if table[i][j] is not None:
                row_str += f" {table[i][j]:<14.10f}"
            else:
                row_str += f" {'--':<14}"
        print(row_str)
    
    print("-" * 60)
    print()
    print(f"Final Result: P(3) = {result:.10f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
