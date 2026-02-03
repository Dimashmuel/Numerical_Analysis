"""
Lecture 05 - Exercise 1: Lagrange Interpolating Polynomial

This module implements Lagrange Interpolation, a fundamental method for 
polynomial interpolation through a set of data points. Unlike curve fitting
methods that minimize error, interpolation guarantees the polynomial passes
EXACTLY through all given points.

Mathematical Context:
--------------------
Given n+1 data points (x₀, y₀), (x₁, y₁), ..., (xₙ, yₙ) with distinct x-values,
there exists a UNIQUE polynomial P(x) of degree at most n such that:
    P(xᵢ) = yᵢ  for all i = 0, 1, ..., n

This is guaranteed by the Polynomial Interpolation Theorem.

Lagrange's Approach:
-------------------
Joseph-Louis Lagrange (1736-1813) discovered an elegant explicit formula for
the interpolating polynomial using basis polynomials.

The Lagrange Form:
    P(x) = Σᵢ₌₀ⁿ yᵢ × Lᵢ(x)

where Lᵢ(x) are the Lagrange basis polynomials.

Lagrange Basis Polynomials:
---------------------------
The i-th basis polynomial Lᵢ(x) is defined as:

    Lᵢ(x) = Πⱼ₌₀,ⱼ≠ᵢⁿ (x - xⱼ) / (xᵢ - xⱼ)

This is a product over all j ≠ i.

Key Properties of Basis Polynomials:
-----------------------------------
1. **Degree**: Each Lᵢ(x) has degree n
2. **Kronecker Delta Property**: 
   Lᵢ(xⱼ) = δᵢⱼ = {1 if i=j, 0 if i≠j}
3. **Partition of Unity**: 
   Σᵢ Lᵢ(x) = 1 for all x

Why This Works:
--------------
The Kronecker delta property ensures exact interpolation:

    P(xⱼ) = Σᵢ yᵢ × Lᵢ(xⱼ) 
          = Σᵢ yᵢ × δᵢⱼ
          = yⱼ

Thus P(xⱼ) = yⱼ for all data points!

Example with 3 Points:
---------------------
Given: (x₀, y₀), (x₁, y₁), (x₂, y₂)

Basis polynomials:
    L₀(x) = [(x-x₁)(x-x₂)] / [(x₀-x₁)(x₀-x₂)]
    L₁(x) = [(x-x₀)(x-x₂)] / [(x₁-x₀)(x₁-x₂)]
    L₂(x) = [(x-x₀)(x-x₁)] / [(x₂-x₀)(x₂-x₁)]

Interpolating polynomial:
    P(x) = y₀L₀(x) + y₁L₁(x) + y₂L₂(x)

Verification (x = x₁):
    L₀(x₁) = [(x₁-x₁)(x₁-x₂)] / [...] = 0
    L₁(x₁) = [(x₁-x₀)(x₁-x₂)] / [(x₁-x₀)(x₁-x₂)] = 1
    L₂(x₁) = [(x₁-x₀)(x₁-x₁)] / [...] = 0
    
    P(x₁) = y₀(0) + y₁(1) + y₂(0) = y₁ ✓

Concrete Example:
----------------
Points: (1, 1), (2, 0), (5, 2)

L₀(x) = [(x-2)(x-5)] / [(1-2)(1-5)] = [(x-2)(x-5)] / [(-1)(-4)] = (x-2)(x-5) / 4

L₁(x) = [(x-1)(x-5)] / [(2-1)(2-5)] = [(x-1)(x-5)] / [(1)(-3)] = -(x-1)(x-5) / 3

L₂(x) = [(x-1)(x-2)] / [(5-1)(5-2)] = [(x-1)(x-2)] / [(4)(3)] = (x-1)(x-2) / 12

P(x) = 1 × L₀(x) + 0 × L₁(x) + 2 × L₂(x)
     = (x-2)(x-5)/4 + 0 + 2(x-1)(x-2)/12
     = (x-2)(x-5)/4 + (x-1)(x-2)/6

At x = 3:
    L₀(3) = (3-2)(3-5)/4 = (1)(-2)/4 = -1/2
    L₁(3) = -(3-1)(3-5)/3 = -(2)(-2)/3 = 4/3
    L₂(3) = (3-1)(3-2)/12 = (2)(1)/12 = 1/6
    
    P(3) = 1(-1/2) + 0(4/3) + 2(1/6) = -1/2 + 0 + 1/3 = -3/6 + 2/6 = -1/6

Advantages of Lagrange Form:
----------------------------
1. **Explicit Formula**: Direct computation, no system to solve
2. **Conceptually Simple**: Easy to understand and implement
3. **Numerical Stability**: Each basis polynomial independent
4. **Exact Interpolation**: Guaranteed to pass through all points

Disadvantages:
-------------
1. **Expensive to Evaluate**: O(n²) operations per evaluation
2. **Adding Points**: Requires complete recalculation
3. **Numerical Issues**: Can have large oscillations (Runge phenomenon)
4. **High Degree**: Polynomial degree = number of points - 1

Computational Complexity:
------------------------
For n+1 data points:
- Computing one basis polynomial Lᵢ(x): O(n) operations
- Computing all basis polynomials: O(n²) operations
- Final interpolation P(x): O(n²) total

Space: O(n) to store points

Runge Phenomenon:
----------------
For equally-spaced points, high-degree Lagrange interpolation can exhibit
large oscillations near the boundaries, even for smooth functions.

Example: f(x) = 1/(1+x²) on [-5, 5] with many equally-spaced points
→ Interpolating polynomial oscillates wildly near endpoints

Solution: Use Chebyshev nodes (non-uniform spacing) or piecewise polynomials
(splines) instead of single high-degree polynomial.

Alternative Interpolation Methods:
----------------------------------
1. **Newton Divided Differences**: More efficient for adding points
2. **Barycentric Form**: Numerically stable, O(n) evaluation
3. **Spline Interpolation**: Piecewise polynomials, smooth
4. **Hermite Interpolation**: Matches derivatives too

When to Use Lagrange:
--------------------
1. Few data points (n small, e.g., n < 10)
2. Educational purposes (clear mathematical structure)
3. One-time interpolation (not repeatedly adding points)
4. Theoretical analysis (explicit formula available)

Applications:
------------
1. Numerical integration (Gaussian quadrature)
2. Computer graphics (curve/surface modeling)
3. Signal processing (reconstruction)
4. Scientific data analysis
5. Numerical differentiation
"""


def calculate_lagrange_basis(x_points, i, x):
    """
    Calculate the i-th Lagrange basis polynomial Lᵢ(x) at point x.
    
    The i-th Lagrange basis polynomial is defined as:
        Lᵢ(x) = Πⱼ₌₀,ⱼ≠ᵢⁿ (x - xⱼ) / (xᵢ - xⱼ)
    
    This is a product of (n) terms, where n+1 is the total number of points.
    
    Mathematical Properties:
    -----------------------
    1. Kronecker Delta Property:
       Lᵢ(xⱼ) = 1 if i = j
       Lᵢ(xⱼ) = 0 if i ≠ j
       
    This property ensures exact interpolation!
    
    2. Degree:
       Each Lᵢ(x) is a polynomial of degree n (where we have n+1 points)
    
    3. Why the Kronecker Delta Works:
       - Numerator at xⱼ (j≠i): Contains factor (xⱼ - xⱼ) = 0 → entire product = 0
       - Numerator at xᵢ: All factors non-zero
       - Denominator: Product of (xᵢ - xⱼ) for all j≠i
       - At x = xᵢ: numerator = denominator → Lᵢ(xᵢ) = 1
    
    Example:
    -------
    Points: x = [1, 2, 5], compute L₁(x) at x = 3
    
    i = 1, so xᵢ = 2
    j = 0: (3-1)/(2-1) = 2/1 = 2
    j = 2: (3-5)/(2-5) = -2/-3 = 2/3
    L₁(3) = 2 × 2/3 = 4/3
    
    Verification at data points:
    L₁(1) = (1-1)/(2-1) × (1-5)/(2-5) = 0 × ... = 0 ✓
    L₁(2) = (2-1)/(2-1) × (2-5)/(2-5) = 1 × 1 = 1 ✓
    L₁(5) = (5-1)/(2-1) × (5-5)/(2-5) = 4 × 0 = 0 ✓
    
    Algorithm:
    ---------
    1. Initialize product = 1.0
    2. For each j from 0 to n (where n+1 = len(x_points)):
       a. If j ≠ i:
          - Multiply product by (x - x[j]) / (x[i] - x[j])
    3. Return product
    
    Parameters:
    ----------
    x_points : list of float
        List of x-coordinates of data points
        Must have distinct values (no duplicates)
    i : int
        Index of the basis polynomial to compute (0 ≤ i < len(x_points))
    x : float
        Point at which to evaluate the basis polynomial
    
    Returns:
    -------
    float
        Value of Lᵢ(x), the i-th Lagrange basis polynomial at x
    
    Computational Complexity:
    ------------------------
    Time: O(n) where n = len(x_points)
          One pass through all points (except i)
    Space: O(1) - Only stores running product
    
    Notes:
    -----
    - Assumes x_points has no duplicate values
    - If x[i] = x[j] for i≠j, division by zero occurs
    - Numerically stable for small n (<10)
    - Can have precision issues for very large n
    
    Examples:
    --------
    >>> x_points = [1, 2, 5]
    >>> calculate_lagrange_basis(x_points, 0, 1)
    1.0
    >>> calculate_lagrange_basis(x_points, 0, 2)
    0.0
    >>> calculate_lagrange_basis(x_points, 1, 2)
    1.0
    """
    n = len(x_points)
    xi = x_points[i]
    
    product = 1.0
    
    for j in range(n):
        if j != i:
            xj = x_points[j]
            product *= (x - xj) / (xi - xj)
    
    return product


def lagrange_interpolation(points, x):
    """
    Compute the value of the Lagrange interpolating polynomial at point x.
    
    Given n+1 data points, computes the unique polynomial P(x) of degree ≤ n
    that passes through all points, evaluated at x.
    
    Formula:
        P(x) = Σᵢ₌₀ⁿ yᵢ × Lᵢ(x)
    
    where Lᵢ(x) are the Lagrange basis polynomials.
    
    Why This Guarantees Interpolation:
    ----------------------------------
    At any data point xⱼ:
        P(xⱼ) = Σᵢ yᵢ × Lᵢ(xⱼ)
              = Σᵢ yᵢ × δᵢⱼ    (Kronecker delta)
              = yⱼ
    
    The basis polynomials "select" the correct y-value at each data point!
    
    Geometric Interpretation:
    ------------------------
    Each basis polynomial Lᵢ(x) is a "tent" function:
    - Lᵢ(xᵢ) = 1 (peak at the i-th point)
    - Lᵢ(xⱼ) = 0 for all j ≠ i (zero at all other points)
    
    The final polynomial P(x) is a weighted sum of these tents,
    with weights yᵢ, ensuring it passes through all data points.
    
    Example:
    -------
    Points: [(1, 1), (2, 0), (5, 2)]
    
    At x = 3:
    1. Compute L₀(3) = (3-2)(3-5) / (1-2)(1-5) = (1)(-2) / (-1)(-4) = -1/2
    2. Compute L₁(3) = (3-1)(3-5) / (2-1)(2-5) = (2)(-2) / (1)(-3) = 4/3
    3. Compute L₂(3) = (3-1)(3-2) / (5-1)(5-2) = (2)(1) / (4)(3) = 1/6
    
    P(3) = 1×(-1/2) + 0×(4/3) + 2×(1/6) = -1/2 + 0 + 1/3 = -1/6
    
    Verification at data points:
    P(1) = 1×L₀(1) + 0×L₁(1) + 2×L₂(1) = 1×1 + 0×0 + 2×0 = 1 ✓
    P(2) = 1×L₀(2) + 0×L₁(2) + 2×L₂(2) = 1×0 + 0×1 + 2×0 = 0 ✓
    P(5) = 1×L₀(5) + 0×L₁(5) + 2×L₂(5) = 1×0 + 0×0 + 2×1 = 2 ✓
    
    Algorithm:
    ---------
    1. Extract x-coordinates from points
    2. Initialize sum = 0
    3. For each point i:
       a. Compute basis polynomial Lᵢ(x)
       b. Add yᵢ × Lᵢ(x) to sum
    4. Return sum
    
    Parameters:
    ----------
    points : list of tuple
        Data points as [(x₀, y₀), (x₁, y₁), ..., (xₙ, yₙ)]
        x-coordinates must be distinct
    x : float
        Point at which to evaluate the interpolating polynomial
    
    Returns:
    -------
    float
        Value of P(x), the interpolating polynomial at x
    
    Computational Complexity:
    ------------------------
    Time: O(n²) where n = number of points
          - Compute n basis polynomials: n × O(n) = O(n²)
          - Sum n terms: O(n)
          - Total: O(n²)
    Space: O(n) for storing x-coordinates
    
    Notes:
    -----
    - Polynomial degree = len(points) - 1
    - For n points: unique polynomial of degree at most n-1
    - High-degree polynomials may oscillate (Runge phenomenon)
    - Recommended: use n < 10 for numerical stability
    
    Uniqueness:
    ----------
    The Polynomial Interpolation Theorem guarantees:
    "Given n+1 points with distinct x-values, there exists a UNIQUE
    polynomial of degree at most n passing through all points."
    
    This method computes that unique polynomial (in Lagrange form).
    
    Examples:
    --------
    >>> points = [(0, 0), (1, 1), (2, 4)]
    >>> lagrange_interpolation(points, 0)
    0.0
    >>> lagrange_interpolation(points, 1)
    1.0
    >>> lagrange_interpolation(points, 1.5)
    2.25
    """
    x_points = [p[0] for p in points]
    y_points = [p[1] for p in points]
    
    n = len(points)
    result = 0.0
    
    for i in range(n):
        Li = calculate_lagrange_basis(x_points, i, x)
        result += y_points[i] * Li
    
    return result


def main():
    """
    Main execution function to demonstrate Lagrange Interpolation.
    
    Tests with points: [(1, 1), (2, 0), (5, 2)]
    Verifies exact passage through data points.
    Computes interpolated value at x = 3.
    """
    print("=" * 80)
    print("Lecture 05 - Exercise 1: Lagrange Interpolating Polynomial")
    print("=" * 80)
    print()
    
    points = [(1, 1), (2, 0), (5, 2)]
    
    print("Problem Setup:")
    print("-" * 80)
    print("Data Points:")
    for i, (xi, yi) in enumerate(points):
        print(f"  Point {i}: ({xi}, {yi})")
    print()
    print("Goal: Find polynomial P(x) that passes through all points")
    print("Method: Lagrange Interpolation")
    print()
    
    print("Mathematical Foundation:")
    print("-" * 80)
    print("Lagrange Form: P(x) = Σᵢ yᵢ × Lᵢ(x)")
    print()
    print("Basis Polynomial: Lᵢ(x) = Πⱼ≠ᵢ (x - xⱼ) / (xᵢ - xⱼ)")
    print()
    print("Key Property: Lᵢ(xⱼ) = δᵢⱼ (Kronecker delta)")
    print("  → Ensures P(xᵢ) = yᵢ for all data points")
    print()
    
    x_coords = [p[0] for p in points]
    
    print("Step 1: Compute Basis Polynomials at Data Points")
    print("-" * 80)
    print(f"{'x':<10} {'L₀(x)':<15} {'L₁(x)':<15} {'L₂(x)':<15} {'Sum':<15}")
    print("-" * 80)
    
    for x in x_coords:
        L0 = calculate_lagrange_basis(x_coords, 0, x)
        L1 = calculate_lagrange_basis(x_coords, 1, x)
        L2 = calculate_lagrange_basis(x_coords, 2, x)
        total = L0 + L1 + L2
        print(f"{x:<10} {L0:<15.10f} {L1:<15.10f} {L2:<15.10f} {total:<15.10f}")
    
    print()
    print("✓ Kronecker delta property verified:")
    print("  Each Lᵢ(xᵢ) = 1 and Lᵢ(xⱼ) = 0 for j ≠ i")
    print("✓ Partition of unity: Σᵢ Lᵢ(x) = 1 for all x")
    print()
    
    print("Step 2: Verify Exact Interpolation")
    print("-" * 80)
    print(f"{'Point':<10} {'x':<10} {'Expected y':<15} {'P(x)':<15} {'Error':<15}")
    print("-" * 80)
    
    for i, (xi, yi) in enumerate(points):
        P_xi = lagrange_interpolation(points, xi)
        error = abs(P_xi - yi)
        status = "✓" if error < 1e-10 else "✗"
        print(f"{status} Point {i:<4} {xi:<10} {yi:<15} {P_xi:<15.10f} {error:<15.2e}")
    
    print()
    print("✓ Polynomial passes EXACTLY through all data points")
    print()
    
    print("Step 3: Interpolate at x = 3 (between points)")
    print("-" * 80)
    x_test = 3.0
    
    print(f"Computing P({x_test}):")
    print()
    
    L0 = calculate_lagrange_basis(x_coords, 0, x_test)
    L1 = calculate_lagrange_basis(x_coords, 1, x_test)
    L2 = calculate_lagrange_basis(x_coords, 2, x_test)
    
    print(f"Basis polynomials at x = {x_test}:")
    print(f"  L₀({x_test}) = {L0:.10f}")
    print(f"  L₁({x_test}) = {L1:.10f}")
    print(f"  L₂({x_test}) = {L2:.10f}")
    print()
    
    y0, y1, y2 = points[0][1], points[1][1], points[2][1]
    
    print(f"Weighted sum:")
    print(f"  y₀ × L₀({x_test}) = {y0} × {L0:.10f} = {y0 * L0:.10f}")
    print(f"  y₁ × L₁({x_test}) = {y1} × {L1:.10f} = {y1 * L1:.10f}")
    print(f"  y₂ × L₂({x_test}) = {y2} × {L2:.10f} = {y2 * L2:.10f}")
    print()
    
    P_test = lagrange_interpolation(points, x_test)
    
    print(f"P({x_test}) = {P_test:.10f}")
    print()
    
    print("Manual Calculation Verification:")
    print("-" * 80)
    print(f"L₀(3) = (3-2)(3-5) / (1-2)(1-5)")
    print(f"      = (1)(-2) / (-1)(-4)")
    print(f"      = -2 / 4 = {L0:.10f} ✓")
    print()
    print(f"L₁(3) = (3-1)(3-5) / (2-1)(2-5)")
    print(f"      = (2)(-2) / (1)(-3)")
    print(f"      = -4 / -3 = {L1:.10f} ✓")
    print()
    print(f"L₂(3) = (3-1)(3-2) / (5-1)(5-2)")
    print(f"      = (2)(1) / (4)(3)")
    print(f"      = 2 / 12 = {L2:.10f} ✓")
    print()
    print(f"P(3) = 1×{L0:.4f} + 0×{L1:.4f} + 2×{L2:.4f}")
    print(f"     = {y0*L0:.4f} + {y1*L1:.4f} + {y2*L2:.4f}")
    print(f"     = {P_test:.10f} ✓")
    print()
    
    print("Additional Test Points:")
    print("-" * 80)
    test_points = [0, 1.5, 3, 4, 6]
    print(f"{'x':<10} {'P(x)':<15} {'Notes':<40}")
    print("-" * 80)
    
    for x_val in test_points:
        P_val = lagrange_interpolation(points, x_val)
        
        if x_val in x_coords:
            idx = x_coords.index(x_val)
            note = f"Data point (exact: y = {points[idx][1]})"
        elif x_val < min(x_coords):
            note = "Extrapolation (left of data)"
        elif x_val > max(x_coords):
            note = "Extrapolation (right of data)"
        else:
            note = "Interpolation (between data points)"
        
        print(f"{x_val:<10} {P_val:<15.10f} {note:<40}")
    
    print()
    
    print("Key Insights:")
    print("-" * 80)
    print("• Lagrange interpolation guarantees EXACT passage through data points")
    print("• Polynomial degree = number of points - 1 (here: degree 2)")
    print("• Basis polynomials satisfy Kronecker delta: Lᵢ(xⱼ) = δᵢⱼ")
    print("• Partition of unity: basis polynomials sum to 1 at any x")
    print("• O(n²) complexity per evaluation (n = number of points)")
    print()
    
    print("Applications:")
    print("-" * 80)
    print("• Numerical integration (Gaussian quadrature)")
    print("• Computer graphics (curve modeling)")
    print("• Data reconstruction from samples")
    print("• Numerical differentiation")
    print("• Solving differential equations")
    print()
    
    print("Caution - Runge Phenomenon:")
    print("-" * 80)
    print("• High-degree polynomials can oscillate wildly")
    print("• Especially with equally-spaced points")
    print("• Recommendation: use n < 10 points")
    print("• Alternative: piecewise polynomials (splines)")
    print()
    
    print("=" * 80)
    print(f"✓ Successfully interpolated polynomial through {len(points)} points")
    print(f"✓ Intermediate value: P(3) = {P_test:.10f}")
    print("=" * 80)


if __name__ == "__main__":
    main()
