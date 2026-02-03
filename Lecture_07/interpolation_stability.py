"""
Lecture 07 - Exercise 2: Interpolation Stability and Extrapolation Risk

This module demonstrates the dramatic difference between interpolation and
extrapolation using polynomial interpolation. We analyze how polynomial
interpolation behaves inside vs outside the data range.

Mathematical Context:
--------------------
Polynomial interpolation works well INSIDE the data range (interpolation)
but can fail catastrophically OUTSIDE the range (extrapolation).

The Runge Function:
------------------
We use the famous Runge function to demonstrate this phenomenon:

    f(x) = 1 / (1 + x²)

This function is smooth and well-behaved, but high-degree polynomial
interpolation at equally-spaced points leads to large oscillations
near the boundaries (Runge phenomenon).

The Runge function has these properties:
- Smooth (C^∞): infinitely differentiable
- Bounded: 0 < f(x) ≤ 1 for all x
- Symmetric: f(-x) = f(x) (even function)
- Maximum at x = 0: f(0) = 1
- Approaches 0 as |x| → ∞

Despite being smooth, polynomial interpolation at equally-spaced points
can produce large errors, especially near the boundaries and beyond.

Interpolation vs Extrapolation:
-------------------------------
**Interpolation**: x is INSIDE [x₀, xₙ]
- Polynomial constrained by surrounding data points
- Error bounded by properties of f in the interval
- Generally reliable and stable
- Error controlled by max|f^(n+1)| in interval

**Extrapolation**: x is OUTSIDE [x₀, xₙ]
- Polynomial not constrained by any nearby data
- Extends polynomial trend beyond known region
- Highly unreliable and unstable
- Error can grow without bound

Why Extrapolation Fails:
------------------------
The error formula for polynomial interpolation is:

    E(x) = f(x) - Pₙ(x) = [f^(n+1)(ξ) / (n+1)!] × ∏(x - xᵢ)

where ξ is some point in the convex hull of {x, x₀, ..., xₙ}.

The product term ∏(x - xᵢ) is CRUCIAL:

**Inside the interval** [x₀, xₙ]:
- Each factor (x - xᵢ) has magnitude at most h (spacing)
- Product is bounded: |∏(x - xᵢ)| ≤ hⁿ⁺¹
- Error controlled and predictable

**Outside the interval**:
- At least one factor has large magnitude
- Product grows rapidly as x moves away
- |∏(x - xᵢ)| can be MUCH larger than hⁿ⁺¹
- Error unbounded and unpredictable

Example with our 5-point setup:
Points at x = -2, -1, 0, 1, 2

Case A: x = 0.5 (inside)
∏(x - xᵢ) = (0.5-(-2))(0.5-(-1))(0.5-0)(0.5-1)(0.5-2)
          = (2.5)(1.5)(0.5)(-0.5)(-1.5)
          = 2.8125

Case B: x = 2.5 (just outside)
∏(x - xᵢ) = (2.5-(-2))(2.5-(-1))(2.5-0)(2.5-1)(2.5-2)
          = (4.5)(3.5)(2.5)(1.5)(0.5)
          = 147.65625
(52× larger than Case A!)

Case C: x = 4.0 (far outside)
∏(x - xᵢ) = (4-(-2))(4-(-1))(4-0)(4-1)(4-2)
          = (6)(5)(4)(3)(2)
          = 720
(256× larger than Case A!)

This dramatic growth explains why extrapolation error explodes.

Runge Phenomenon:
-----------------
For the Runge function f(x) = 1/(1+x²) with equally-spaced points:
- Polynomial interpolation converges near the center
- Large oscillations near the boundaries
- Oscillations grow with polynomial degree
- Divergence beyond the boundaries

This is a classic example of why:
1. High-degree polynomials can be dangerous
2. Equally-spaced points may not be optimal
3. Extrapolation is extremely risky

Solutions to Runge Phenomenon:
------------------------------
1. **Chebyshev nodes**: Use non-uniform spacing (clustered at ends)
2. **Spline interpolation**: Use piecewise low-degree polynomials
3. **Lower degree**: Use fewer points (but less accuracy)
4. **Never extrapolate**: Stay within data range

Lagrange Interpolation Review:
------------------------------
Given n+1 points (x₀, y₀), ..., (xₙ, yₙ), the Lagrange interpolating
polynomial is:

    Pₙ(x) = Σ yᵢ Lᵢ(x)

where Lᵢ(x) is the i-th Lagrange basis polynomial:

    Lᵢ(x) = ∏(x - xⱼ) / ∏(xᵢ - xⱼ)  for j ≠ i

Properties:
- Lᵢ(xⱼ) = δᵢⱼ (Kronecker delta: 1 if i=j, else 0)
- Pₙ(xᵢ) = yᵢ (exact at data points)
- Unique polynomial of degree ≤ n

Error Analysis for Runge Function:
----------------------------------
For f(x) = 1/(1+x²), the derivatives grow rapidly:

f'(x) = -2x / (1+x²)²
f''(x) = (6x² - 2) / (1+x²)³
...

Higher derivatives have larger magnitudes, so the error term
f^(n+1)(ξ)/(n+1)! can be significant.

Combined with the growing product term ∏(x - xᵢ) for extrapolation,
this produces catastrophic errors outside the data range.

Practical Implications:
----------------------
1. **Trust interpolation, not extrapolation**
   - Inside [x₀, xₙ]: Reasonable accuracy expected
   - Outside [x₀, xₙ]: No reliability guarantee

2. **Check your x value**
   - Before using interpolation, verify x is in range
   - If extrapolating, use extreme caution (or don't!)

3. **Error grows with distance**
   - Slightly outside: Moderate error increase
   - Far outside: Catastrophic error explosion

4. **Higher degree ≠ Better**
   - More points don't always improve accuracy
   - Runge phenomenon shows limits of polynomial interpolation

5. **Alternative methods**
   - Splines: Better stability for many points
   - Local interpolation: Use only nearby points
   - Regression: Fit model that doesn't pass through all points

Our Experiment Setup:
--------------------
Function: f(x) = 1/(1+x²)
Points: 5 equally-spaced in [-2, 2]
    (-2, 0.2), (-1, 0.5), (0, 1.0), (1, 0.5), (2, 0.2)

Test Cases:
- Case A: x = 0.5 (interpolation, inside [-2, 2])
- Case B: x = 2.5 (extrapolation, just outside)
- Case C: x = 4.0 (extreme extrapolation, far outside)

We expect:
- Case A: Small error (interpolation works)
- Case B: Larger error (extrapolation starts failing)
- Case C: Huge error (extrapolation catastrophic)

This demonstrates the fundamental principle:
**Interpolation is safe, extrapolation is dangerous.**
"""


def lagrange_basis(points, i, x):
    """
    Calculate the i-th Lagrange basis polynomial Lᵢ(x).
    
    The Lagrange basis polynomial Lᵢ(x) has the property:
        Lᵢ(xⱼ) = 1 if i == j
        Lᵢ(xⱼ) = 0 if i != j
    
    This is called the Kronecker delta property.
    
    Mathematical Formula:
    --------------------
    Lᵢ(x) = ∏(x - xⱼ) / ∏(xᵢ - xⱼ)  for all j ≠ i
    
    Numerator: Product of (x - xⱼ) for all j ≠ i
    Denominator: Product of (xᵢ - xⱼ) for all j ≠ i
    
    Example:
    -------
    For 3 points with x-coordinates [0, 1, 2], the basis polynomials are:
    
    L₀(x) = (x-1)(x-2) / (0-1)(0-2) = (x-1)(x-2) / 2
    L₁(x) = (x-0)(x-2) / (1-0)(1-2) = -x(x-2)
    L₂(x) = (x-0)(x-1) / (2-0)(2-1) = x(x-1) / 2
    
    Verification:
    L₀(0) = 1, L₀(1) = 0, L₀(2) = 0 ✓
    L₁(0) = 0, L₁(1) = 1, L₁(2) = 0 ✓
    L₂(0) = 0, L₂(1) = 0, L₂(2) = 1 ✓
    
    Computational Process:
    ---------------------
    1. Initialize numerator = 1, denominator = 1
    2. For each point j (except i):
       - Multiply numerator by (x - xⱼ)
       - Multiply denominator by (xᵢ - xⱼ)
    3. Return numerator / denominator
    
    Parameters:
    ----------
    points : list of tuple
        List of (x, y) data points
    i : int
        Index of the basis polynomial to compute
    x : float
        Point at which to evaluate the basis polynomial
    
    Returns:
    -------
    float
        Value of Lᵢ(x)
    
    Computational Complexity:
    ------------------------
    Time: O(n) where n is number of points
    Space: O(1)
    
    Notes:
    -----
    - Denominator is independent of x (can be precomputed)
    - Numerator is a polynomial of degree (n-1)
    - Division by zero if two x-coordinates are identical
    
    Examples:
    --------
    >>> points = [(0, 0), (1, 1), (2, 4)]
    >>> lagrange_basis(points, 0, 0.5)
    0.75  # L₀(0.5)
    >>> lagrange_basis(points, 1, 1.0)
    1.0   # L₁(1) = 1 (Kronecker delta)
    """
    n = len(points)
    xi = points[i][0]
    
    numerator = 1.0
    denominator = 1.0
    
    for j in range(n):
        if j != i:
            xj = points[j][0]
            numerator *= (x - xj)
            denominator *= (xi - xj)
    
    return numerator / denominator


def lagrange_interpolation(points, x):
    """
    Compute the Lagrange interpolating polynomial at point x.
    
    Given n+1 data points, constructs the unique polynomial of degree ≤ n
    that passes through all points, then evaluates it at x.
    
    Mathematical Formula:
    --------------------
    Pₙ(x) = Σ yᵢ Lᵢ(x)
    
    where Lᵢ(x) is the i-th Lagrange basis polynomial.
    
    Why This Works:
    --------------
    At each data point xₖ:
        Pₙ(xₖ) = Σ yᵢ Lᵢ(xₖ)
               = yₖ Lₖ(xₖ) + Σ(i≠k) yᵢ Lᵢ(xₖ)
               = yₖ × 1 + Σ(i≠k) yᵢ × 0
               = yₖ ✓
    
    The Kronecker delta property ensures exact interpolation.
    
    Algorithm:
    ---------
    1. Initialize result = 0
    2. For each point i:
       a. Compute Lagrange basis Lᵢ(x)
       b. Add yᵢ × Lᵢ(x) to result
    3. Return result
    
    Interpolation vs Extrapolation:
    -------------------------------
    Let x_min = min(xᵢ) and x_max = max(xᵢ)
    
    **Interpolation**: x_min ≤ x ≤ x_max
        - x is inside the data range
        - Polynomial bounded by surrounding points
        - Error controlled by function behavior in [x_min, x_max]
        - Generally reliable
    
    **Extrapolation**: x < x_min or x > x_max
        - x is outside the data range
        - Polynomial unconstrained by nearby data
        - Error can grow rapidly (see error formula)
        - Generally unreliable - AVOID!
    
    Error Formula:
    -------------
    E(x) = f(x) - Pₙ(x) = [f^(n+1)(ξ) / (n+1)!] × ∏(x - xᵢ)
    
    The product term ∏(x - xᵢ) is key to understanding extrapolation failure:
    
    **Inside [x_min, x_max]**:
        Each |x - xᵢ| ≤ (x_max - x_min)
        Product is bounded
        
    **Outside [x_min, x_max]**:
        At least one |x - xᵢ| is large
        Product grows rapidly as x moves away
        Error unbounded!
    
    Example with 3 points at x = 0, 1, 2:
    
    At x = 1 (interpolation):
        ∏(x - xᵢ) = (1-0)(1-1)(1-2) = 0 (exact!)
    
    At x = 0.5 (interpolation):
        ∏(x - xᵢ) = (0.5-0)(0.5-1)(0.5-2) = 0.375
    
    At x = 3 (extrapolation):
        ∏(x - xᵢ) = (3-0)(3-1)(3-2) = 6 (16× larger!)
    
    At x = 5 (far extrapolation):
        ∏(x - xᵢ) = (5-0)(5-1)(5-2) = 60 (160× larger!)
    
    This exponential growth explains extrapolation failure.
    
    Parameters:
    ----------
    points : list of tuple
        List of (x, y) data points
        Must have at least 2 points
        x-coordinates must be distinct
    x : float
        Point at which to evaluate the interpolating polynomial
    
    Returns:
    -------
    float
        Value of the interpolating polynomial Pₙ(x)
    
    Computational Complexity:
    ------------------------
    Time: O(n²) where n is number of points
        - n iterations (one per basis polynomial)
        - Each basis computation is O(n)
    Space: O(1) excluding input
    
    Notes:
    -----
    - Result is exact at all data points (by construction)
    - Polynomial degree is at most n-1 for n points
    - Uniqueness guaranteed by interpolation theorem
    - High-degree polynomials can oscillate (Runge phenomenon)
    
    Examples:
    --------
    >>> points = [(0, 0), (1, 1), (2, 4)]
    >>> lagrange_interpolation(points, 0.5)
    0.25  # Linear interpolation between (0,0) and (1,1)
    >>> lagrange_interpolation(points, 1.0)
    1.0   # Exact at data point
    """
    result = 0.0
    
    for i in range(len(points)):
        yi = points[i][1]
        Li = lagrange_basis(points, i, x)
        result += yi * Li
    
    return result


def runge_function(x):
    """
    Evaluate the Runge function at x.
    
    The Runge function is defined as:
        f(x) = 1 / (1 + x²)
    
    This function is famous in numerical analysis for demonstrating
    the Runge phenomenon: polynomial interpolation at equally-spaced
    points can diverge even for smooth functions.
    
    Properties:
    ----------
    - Domain: All real numbers
    - Range: (0, 1]
    - Maximum: f(0) = 1
    - Symmetric: f(-x) = f(x) (even function)
    - Smooth: C^∞ (infinitely differentiable)
    - Limits: lim(x→±∞) f(x) = 0
    
    Why It's Important:
    ------------------
    Despite being smooth and well-behaved, the Runge function reveals
    fundamental limitations of polynomial interpolation:
    
    1. High-degree polynomials at equally-spaced points can oscillate
    2. More points don't always mean better approximation
    3. Near the boundaries, errors can be large (Runge phenomenon)
    4. Extrapolation can be catastrophic
    
    The Runge Phenomenon:
    --------------------
    When interpolating f(x) = 1/(1+x²) on [-5, 5] with equally-spaced
    points, the interpolating polynomial:
    - Approximates well near the center
    - Oscillates wildly near x = ±5
    - Diverges beyond the data range
    - Gets WORSE as degree increases!
    
    This counterintuitive behavior (more data → worse result) shows that:
    - Polynomial interpolation has limits
    - Point spacing matters (Chebyshev nodes are better)
    - Splines are often preferable to high-degree polynomials
    
    Historical Note:
    ---------------
    Named after Carl Runge (1901), who used it to demonstrate that
    polynomial interpolation doesn't always converge, even for
    analytic functions.
    
    Parameters:
    ----------
    x : float
        Point at which to evaluate the function
    
    Returns:
    -------
    float
        Value of 1/(1+x²)
    
    Examples:
    --------
    >>> runge_function(0)
    1.0  # Maximum value
    >>> runge_function(1)
    0.5
    >>> runge_function(-1)
    0.5  # Symmetry
    >>> runge_function(10)
    0.0099...  # Approaches 0
    """
    return 1.0 / (1.0 + x**2)


def calculate_product_term(points, x):
    """
    Calculate the product term ∏(x - xᵢ) in the interpolation error formula.
    
    This term is crucial for understanding extrapolation failure.
    
    Mathematical Context:
    --------------------
    The interpolation error for polynomial interpolation is:
        E(x) = [f^(n+1)(ξ) / (n+1)!] × ∏(x - xᵢ)
    
    The product term ∏(x - xᵢ) = (x - x₀)(x - x₁)...(x - xₙ)
    
    Why This Matters:
    ----------------
    This term controls error growth and explains extrapolation failure:
    
    **Interpolation** (x inside [x_min, x_max]):
        - Some factors positive, some negative
        - Factors have bounded magnitude
        - Product bounded by O(h^(n+1)) where h = max spacing
        - Error stays reasonable
    
    **Extrapolation** (x outside [x_min, x_max]):
        - All factors have same sign
        - At least one factor is large
        - Product grows rapidly with distance
        - Error explodes!
    
    Example:
    -------
    Points at x = -2, -1, 0, 1, 2
    
    At x = 0.5 (inside):
        (0.5-(-2)) × (0.5-(-1)) × (0.5-0) × (0.5-1) × (0.5-2)
        = 2.5 × 1.5 × 0.5 × (-0.5) × (-1.5)
        = 2.8125
    
    At x = 2.5 (outside):
        (2.5-(-2)) × (2.5-(-1)) × (2.5-0) × (2.5-1) × (2.5-2)
        = 4.5 × 3.5 × 2.5 × 1.5 × 0.5
        = 147.65625 (52× larger!)
    
    At x = 4.0 (far outside):
        (4-(-2)) × (4-(-1)) × (4-0) × (4-1) × (4-2)
        = 6 × 5 × 4 × 3 × 2
        = 720 (256× larger!)
    
    This dramatic growth is why extrapolation error explodes.
    
    Parameters:
    ----------
    points : list of tuple
        List of (x, y) data points
    x : float
        Point at which to evaluate the product
    
    Returns:
    -------
    float
        Value of ∏(x - xᵢ)
    
    Notes:
    -----
    - Returns 0 if x equals any data point x-coordinate
    - Magnitude indicates potential error size
    - Sign alternates inside the interval
    
    Examples:
    --------
    >>> points = [(0, 0), (1, 1), (2, 4)]
    >>> calculate_product_term(points, 1)
    0.0  # Zero at data point
    >>> abs(calculate_product_term(points, 0.5))  # Inside
    0.375
    >>> abs(calculate_product_term(points, 3))    # Outside
    6.0  # Much larger!
    """
    product = 1.0
    for point in points:
        xi = point[0]
        product *= (x - xi)
    return product


def main():
    """
    Main execution function demonstrating interpolation vs extrapolation.
    
    Compares polynomial interpolation accuracy:
    - Case A: Inside data range (interpolation)
    - Case B: Just outside range (extrapolation)
    - Case C: Far outside range (extreme extrapolation)
    
    Shows how error explodes for extrapolation.
    """
    print("=" * 80)
    print("Lecture 07 - Exercise 2: Interpolation Stability vs Extrapolation Risk")
    print("=" * 80)
    print()
    
    print("Objective:")
    print("-" * 80)
    print("Compare polynomial interpolation accuracy inside vs outside data range.")
    print("Demonstrate why extrapolation is dangerous.")
    print()
    
    print("Test Function: Runge Function")
    print("-" * 80)
    print("f(x) = 1 / (1 + x²)")
    print()
    print("Properties:")
    print("  • Smooth (infinitely differentiable)")
    print("  • Well-behaved (bounded, no singularities)")
    print("  • Famous for demonstrating Runge phenomenon")
    print("  • Shows limits of polynomial interpolation")
    print()
    
    points = [
        (-2.0, runge_function(-2.0)),
        (-1.0, runge_function(-1.0)),
        (0.0, runge_function(0.0)),
        (1.0, runge_function(1.0)),
        (2.0, runge_function(2.0))
    ]
    
    print("Data Points (5 equally-spaced in [-2, 2]):")
    print("-" * 80)
    for i, (xi, yi) in enumerate(points):
        print(f"  Point {i}: (x, y) = ({xi:5.1f}, {yi:.10f})")
    print()
    
    x_min = min(p[0] for p in points)
    x_max = max(p[0] for p in points)
    print(f"Data range: [{x_min:.1f}, {x_max:.1f}]")
    print()
    
    test_cases = [
        ("Case A: Interpolation", 0.5, "Inside [-2, 2]", "Safe"),
        ("Case B: Extrapolation", 2.5, "Just outside [-2, 2]", "Risky"),
        ("Case C: Extreme Extrapolation", 4.0, "Far outside [-2, 2]", "Very Dangerous")
    ]
    
    print("Test Cases:")
    print("-" * 80)
    for name, x, location, safety in test_cases:
        status = "INTERPOLATION" if x_min <= x <= x_max else "EXTRAPOLATION"
        print(f"{name}:")
        print(f"  x = {x:.1f} ({location})")
        print(f"  Type: {status}")
        print(f"  Safety: {safety}")
        print()
    
    print("=" * 80)
    print("Analysis:")
    print("=" * 80)
    print()
    
    results = []
    
    for name, x, location, safety in test_cases:
        print(f"{name} (x = {x:.1f}):")
        print("-" * 80)
        
        status = "Interpolation" if x_min <= x <= x_max else "Extrapolation"
        print(f"Type: {status}")
        print()
        
        exact_value = runge_function(x)
        print(f"Exact value:        f({x:.1f}) = 1/(1+{x:.1f}²) = {exact_value:.10f}")
        
        interpolated_value = lagrange_interpolation(points, x)
        print(f"Interpolated value: P({x:.1f}) = {interpolated_value:.10f}")
        
        absolute_error = abs(exact_value - interpolated_value)
        print(f"Absolute error:     |f - P| = {absolute_error:.10f}")
        
        if exact_value != 0:
            relative_error = absolute_error / abs(exact_value)
            print(f"Relative error:     {relative_error:.2%}")
        
        print()
        
        product_term = calculate_product_term(points, x)
        print(f"Product term ∏(x - xᵢ):")
        print(f"  Value: {product_term:.10f}")
        print(f"  This appears in error formula: E(x) = [f^(n+1)(ξ)/(n+1)!] × ∏(x-xᵢ)")
        print()
        
        results.append({
            'name': name,
            'x': x,
            'exact': exact_value,
            'interpolated': interpolated_value,
            'error': absolute_error,
            'product': abs(product_term)
        })
        
        print()
    
    print("=" * 80)
    print("Comparison Table:")
    print("=" * 80)
    print()
    print(f"{'Case':<30} {'x':<8} {'Exact f(x)':<15} {'Interp P(x)':<15} {'Error':<15} {'|∏(x-xᵢ)|':<15}")
    print("-" * 110)
    for r in results:
        print(f"{r['name']:<30} {r['x']:<8.1f} {r['exact']:<15.10f} {r['interpolated']:<15.10f} {r['error']:<15.2e} {r['product']:<15.2f}")
    print()
    
    print("Error Growth Analysis:")
    print("-" * 80)
    base_error = results[0]['error']
    base_product = results[0]['product']
    
    for i, r in enumerate(results):
        if i == 0:
            print(f"{r['name']}: Baseline (interpolation)")
        else:
            error_ratio = r['error'] / base_error if base_error > 0 else float('inf')
            product_ratio = r['product'] / base_product if base_product > 0 else float('inf')
            print(f"{r['name']}:")
            print(f"  Error increased by {error_ratio:.1f}× compared to interpolation")
            print(f"  Product term increased by {product_ratio:.1f}×")
    print()
    
    print("Why Extrapolation Error Explodes:")
    print("-" * 80)
    print("The interpolation error formula is:")
    print("  E(x) = [f^(n+1)(ξ) / (n+1)!] × ∏(x - xᵢ)")
    print()
    print("The product term ∏(x - xᵢ) is the key:")
    print()
    print("**Inside the data range** (interpolation):")
    print("  • Some factors (x - xᵢ) are positive, some negative")
    print("  • Factors have bounded magnitude")
    print("  • Product stays relatively small")
    print(f"  • Case A: |∏(x - xᵢ)| = {results[0]['product']:.2f}")
    print()
    print("**Outside the data range** (extrapolation):")
    print("  • ALL factors have the SAME SIGN")
    print("  • At least one factor is LARGE")
    print("  • Product GROWS RAPIDLY with distance")
    print(f"  • Case B: |∏(x - xᵢ)| = {results[1]['product']:.2f} ({results[1]['product']/results[0]['product']:.0f}× larger)")
    print(f"  • Case C: |∏(x - xᵢ)| = {results[2]['product']:.2f} ({results[2]['product']/results[0]['product']:.0f}× larger)")
    print()
    print("This explains the error explosion in extrapolation!")
    print()
    
    print("Key Insights:")
    print("-" * 80)
    print("1. **Interpolation is safe**: Error bounded, predictable")
    print("2. **Extrapolation is dangerous**: Error grows rapidly with distance")
    print("3. **Product term dominates**: ∏(x - xᵢ) controls error magnitude")
    print("4. **Distance matters**: Further from data = larger error")
    print("5. **Polynomial degree matters**: More points = larger product")
    print()
    
    print("Practical Guidelines:")
    print("-" * 80)
    print("✓ DO: Use interpolation inside the data range")
    print("✓ DO: Check x is within [x_min, x_max] before interpolating")
    print("✓ DO: Use splines or local methods for many points")
    print()
    print("✗ DON'T: Extrapolate beyond the data range")
    print("✗ DON'T: Trust high-degree polynomials at equally-spaced points")
    print("✗ DON'T: Assume more points always means better accuracy")
    print()
    
    print("The Runge Phenomenon:")
    print("-" * 80)
    print("Even for smooth functions like 1/(1+x²), polynomial interpolation")
    print("at equally-spaced points can produce large oscillations near the")
    print("boundaries and catastrophic errors beyond them.")
    print()
    print("Solutions:")
    print("  • Use Chebyshev nodes (non-uniform spacing)")
    print("  • Use spline interpolation (piecewise polynomials)")
    print("  • Keep polynomial degree low")
    print("  • NEVER extrapolate!")
    print()
    
    print("=" * 80)
    print("✓ Interpolation (Case A): Small error, reliable")
    print(f"  Error: {results[0]['error']:.2e}")
    print()
    print("⚠ Extrapolation (Case B): Moderate error, risky")
    print(f"  Error: {results[1]['error']:.2e} ({results[1]['error']/results[0]['error']:.1f}× worse)")
    print()
    print("✗ Extreme Extrapolation (Case C): Large error, dangerous")
    print(f"  Error: {results[2]['error']:.2e} ({results[2]['error']/results[0]['error']:.1f}× worse)")
    print()
    print("Conclusion: INTERPOLATE, DON'T EXTRAPOLATE!")
    print("=" * 80)


if __name__ == "__main__":
    main()
