"""
Lecture 10 - Exercise 1: Romberg Integration Implementation

This module implements Romberg integration, a numerical method for
approximating definite integrals that combines the trapezoidal rule
with Richardson extrapolation to achieve high accuracy efficiently.

Mathematical Background:
-----------------------
Romberg integration is a powerful technique that systematically improves
the accuracy of the trapezoidal rule by applying Richardson extrapolation.
It builds a triangular table where each entry refines the previous estimates.

Definite Integral:
-----------------
We want to compute:
    I = ∫[a to b] f(x) dx

Numerically approximate the area under the curve f(x) from x=a to x=b.

Trapezoidal Rule:
----------------
The simplest numerical integration method approximates the integral
by dividing [a, b] into n sub-intervals and connecting function values
with straight lines (trapezoids).

**Single Trapezoid** (n=1):
    T₁ = (b-a)/2 × [f(a) + f(b)]

**Composite Trapezoidal Rule** (n sub-intervals):
Let h = (b-a)/n, xᵢ = a + ih for i = 0, 1, ..., n

    Tₙ = h/2 × [f(x₀) + 2f(x₁) + 2f(x₂) + ... + 2f(xₙ₋₁) + f(xₙ)]
       = h × [f(x₀)/2 + f(x₁) + f(x₂) + ... + f(xₙ₋₁) + f(xₙ)/2]

**Error Term**:
For smooth f with continuous second derivative:
    E = -(b-a)³/(12n²) × f''(ξ)  for some ξ ∈ [a, b]

Thus: Error = O(h²) where h = (b-a)/n

This means doubling n (halving h) reduces error by ~1/4.

Richardson Extrapolation:
------------------------
The key insight: If we know the error structure, we can combine
two approximations to eliminate the leading error term.

Suppose T(h) = I + c₂h² + c₄h⁴ + c₆h⁶ + ...

Then T(h/2) = I + c₂(h/2)² + c₄(h/2)⁴ + ...
            = I + c₂h²/4 + c₄h⁴/16 + ...

Combining to eliminate c₂h²:
    4T(h/2) - T(h) = 4I - I + c₂h²(4/4 - 1) + ...
    3T(h/2) - T(h) = 3I + O(h⁴)
    
    T*(h/2) = [4T(h/2) - T(h)]/3 = I + O(h⁴)

This is Simpson's rule! Error now O(h⁴).

Continuing this process creates the Romberg table.

Romberg Table Structure:
-----------------------
Each entry R(i, j) represents an approximation with:
- i: Row index (related to number of sub-intervals)
- j: Column index (number of extrapolation steps)

    j=0         j=1         j=2         j=3         j=4
i=0 R(0,0)
i=1 R(1,0)     R(1,1)
i=2 R(2,0)     R(2,1)     R(2,2)
i=3 R(3,0)     R(3,1)     R(3,2)     R(3,3)
i=4 R(4,0)     R(4,1)     R(4,2)     R(4,3)     R(4,4)

**Column 0** (j=0): Trapezoidal rule with 2^i intervals
    R(0,0) = T₁     (1 interval)
    R(1,0) = T₂     (2 intervals)
    R(2,0) = T₄     (4 intervals)
    R(3,0) = T₈     (8 intervals)
    R(4,0) = T₁₆    (16 intervals)

**Column 1** (j=1): First extrapolation (Simpson-like)
    R(i,1) = (4R(i,0) - R(i-1,0))/3
    Error: O(h⁴)

**Column 2** (j=2): Second extrapolation
    R(i,2) = (16R(i,1) - R(i-1,1))/15
    Error: O(h⁶)

**Column 3** (j=3): Third extrapolation
    R(i,3) = (64R(i,2) - R(i-1,2))/63
    Error: O(h⁸)

**General Formula**:
    R(i, j) = R(i, j-1) + [R(i, j-1) - R(i-1, j-1)]/(4^j - 1)

Derivation:
    R(i, j-1) is better approximation (finer grid)
    R(i-1, j-1) is coarser approximation
    Difference R(i, j-1) - R(i-1, j-1) estimates error
    4^j comes from h → h/2 reducing error by factor of 4^j
    
Rewriting:
    R(i, j) = [4^j × R(i, j-1) - R(i-1, j-1)] / (4^j - 1)

This formula systematically eliminates error terms of order h^(2j).

Error Analysis:
--------------
Each column j has error O(h^(2j+2)):
- Column 0: O(h²)
- Column 1: O(h⁴)
- Column 2: O(h⁶)
- Column 3: O(h⁸)
- Column 4: O(h¹⁰)

Since h = (b-a)/2^i, doubling i (adding a row) halves h.
For column j, error reduces by factor of 2^(2j+2) = 4^(j+1).

Moving diagonally (same i, increasing j) eliminates next error term.
Moving down (increasing i, same j) refines mesh.

Best estimate: Bottom-right entry R(n-1, n-1).

Convergence:
-----------
Under smoothness assumptions on f:
    |I - R(i, j)| ≤ C × h^(2j+2)

Typically converges very rapidly:
- Row 4, column 4: Often accurate to 10+ decimal places
- Much more efficient than simple trapezoidal rule

Test Problem:
------------
Compute: ∫[0 to 1] 1/(1+x) dx

**Exact Value**:
Let u = 1+x, then du = dx
When x=0: u=1, when x=1: u=2

∫ 1/(1+x) dx = ∫ 1/u du = ln|u| + C = ln(1+x) + C

∫₀¹ 1/(1+x) dx = ln(1+1) - ln(1+0) = ln(2) - ln(1) = ln(2)

ln(2) ≈ 0.693147180559945309417232121458...

**Why This Function?**:
1. Simple to evaluate: f(x) = 1/(1+x)
2. Known exact answer: ln(2)
3. Smooth (infinitely differentiable on [0,1])
4. Good test of convergence
5. Commonly used benchmark in numerical integration

Algorithm Steps:
---------------
**Step 1**: Compute R(i, 0) for i = 0, 1, ..., n-1
    Use trapezoidal rule with 2^i intervals

**Step 2**: Fill table column by column using Richardson formula
    For j = 1 to n-1:
        For i = j to n-1:
            R(i, j) = R(i, j-1) + [R(i, j-1) - R(i-1, j-1)]/(4^j - 1)

**Step 3**: Extract best estimate R(n-1, n-1)

Example Calculation:
-------------------
For our test: f(x) = 1/(1+x), a=0, b=1

**R(0,0)**: Trapezoidal with 1 interval (h=1)
    T₁ = 1/2 × [f(0) + f(1)]
       = 1/2 × [1/1 + 1/2]
       = 1/2 × [1 + 0.5]
       = 0.75

**R(1,0)**: Trapezoidal with 2 intervals (h=0.5)
    T₂ = 0.5/2 × [f(0) + 2f(0.5) + f(1)]
       = 0.25 × [1 + 2×(1/1.5) + 0.5]
       = 0.25 × [1 + 1.3333... + 0.5]
       = 0.25 × 2.8333...
       ≈ 0.708333...

**R(1,1)**: First extrapolation
    R(1,1) = R(1,0) + [R(1,0) - R(0,0)]/(4-1)
           = 0.708333... + [0.708333... - 0.75]/3
           = 0.708333... - 0.0138888...
           ≈ 0.694444...

Already much closer to ln(2) ≈ 0.693147!

Properties:
----------
**Advantages**:
1. **High accuracy**: Exponential convergence for smooth functions
2. **Efficiency**: Fewer evaluations than simple methods
3. **Self-correcting**: Each step refines previous estimates
4. **Adaptive**: Can stop when desired accuracy reached
5. **Theoretical basis**: Richardson extrapolation is rigorous

**Disadvantages**:
1. **Smoothness required**: Assumes f has many derivatives
2. **Memory**: Stores triangular table (O(n²) space)
3. **Not adaptive**: Fixed doubling of intervals
4. **Singularities**: Poor for discontinuous or non-smooth f

Comparison with Other Methods:
-----------------------------
**Simple Trapezoidal**: O(h²) error
    - Need very fine mesh for accuracy
    - Simple but inefficient

**Simpson's Rule**: O(h⁴) error
    - Equivalent to R(i,1)
    - Better than trapezoidal

**Romberg Integration**: O(h^(2j+2)) error for column j
    - Systematically improves accuracy
    - Best of the classical methods

**Adaptive Quadrature**: Variable mesh
    - Concentrates points where needed
    - Better for non-smooth functions

**Gaussian Quadrature**: Optimal nodes
    - Highest accuracy per evaluation
    - Complex to implement

For smooth functions on fixed intervals, Romberg is excellent.

Applications:
------------
1. **Numerical Analysis**: Computing definite integrals
2. **Physics**: Area, work, probability calculations
3. **Engineering**: Signal processing, system analysis
4. **Statistics**: Computing CDFs, moments
5. **Computer Graphics**: Curve lengths, surface areas

Stopping Criteria:
-----------------
In practice, stop when:
1. |R(i,j) - R(i-1,j-1)| < tolerance
2. Maximum depth reached
3. Sufficient accuracy achieved

For this implementation, we compute fixed depth (4-5 rows)
and report final accuracy.

Computational Complexity:
------------------------
For n rows:
- Trapezoidal evaluations: 1 + 2 + 4 + ... + 2^(n-1) = 2^n - 1
- Table entries: n(n+1)/2
- Total time: O(2^n) function evaluations
- Space: O(n²)

Despite exponential growth, convergence is so fast that
n=5 (31 evaluations) usually gives excellent accuracy.

Implementation Notes:
--------------------
- Manual power computation (no built-in **): 4^j via loop
- 2D list for Romberg table
- Natural logarithm via manual computation (if needed)
- Clear output formatting for table inspection
"""


def trapezoidal_rule(f, a, b, n):
    """
    Compute the composite trapezoidal rule approximation.
    
    The trapezoidal rule approximates the integral by dividing
    the interval [a, b] into n equal sub-intervals and approximating
    the area under f(x) by trapezoids.
    
    Mathematical Formula:
    --------------------
    Let h = (b - a) / n
    Let xᵢ = a + i×h for i = 0, 1, ..., n
    
    T_n = h × [f(x₀)/2 + f(x₁) + f(x₂) + ... + f(xₙ₋₁) + f(xₙ)/2]
    
    Alternative form:
    T_n = (h/2) × [f(x₀) + 2f(x₁) + 2f(x₂) + ... + 2f(xₙ₋₁) + f(xₙ)]
    
    Derivation:
    ----------
    Each trapezoid has area:
        A_i = (h/2) × [f(xᵢ) + f(xᵢ₊₁)]
    
    Summing all n trapezoids:
        T_n = Σᵢ₌₀ⁿ⁻¹ (h/2) × [f(xᵢ) + f(xᵢ₊₁)]
            = (h/2) × [f(x₀) + f(x₁) + f(x₁) + f(x₂) + ... + f(xₙ₋₁) + f(xₙ)]
            = (h/2) × [f(x₀) + 2f(x₁) + 2f(x₂) + ... + 2f(xₙ₋₁) + f(xₙ)]
    
    Error Analysis:
    --------------
    For f with continuous second derivative on [a, b]:
        E = -(b-a)³/(12n²) × f''(ξ)
    
    where ξ ∈ [a, b] is some point (mean value theorem).
    
    Thus: Error = O(h²) where h = (b-a)/n
    
    This means:
    - Doubling n (halving h) reduces error by ~1/4
    - To gain one decimal place, need ~10× more intervals
    - Converges slowly for high accuracy
    
    Implementation Strategy:
    -----------------------
    We use the equivalent form:
        T_n = h × [f(a)/2 + f(x₁) + ... + f(xₙ₋₁) + f(b)/2]
    
    This avoids multiplying interior points by 2 explicitly.
    
    Parameters:
    ----------
    f : callable
        Function to integrate, f(x) returns float
    a : float
        Lower integration limit
    b : float
        Upper integration limit
    n : int
        Number of sub-intervals (must be positive)
    
    Returns:
    -------
    float
        Trapezoidal approximation to ∫[a to b] f(x) dx
    
    Examples:
    --------
    >>> f = lambda x: x**2
    >>> trapezoidal_rule(f, 0, 1, 100)
    0.33335...  # Exact: 1/3
    
    >>> f = lambda x: 1/(1+x)
    >>> trapezoidal_rule(f, 0, 1, 1)
    0.75  # One interval
    
    Notes:
    -----
    - Requires n+1 function evaluations
    - Simple and stable algorithm
    - Good for smooth functions
    - Can be improved with Richardson extrapolation (Romberg)
    """
    h = (b - a) / n
    
    total = f(a) / 2.0
    
    for i in range(1, n):
        x = a + i * h
        total += f(x)
    
    total += f(b) / 2.0
    
    return h * total


def romberg_integration(f, a, b, max_steps):
    """
    Compute Romberg integration using Richardson extrapolation.
    
    Romberg integration combines the trapezoidal rule with Richardson
    extrapolation to achieve high-order accuracy. It builds a triangular
    table where each entry refines previous approximations.
    
    Algorithm Overview:
    ------------------
    **Step 1**: Initialize first column with trapezoidal rule
        R(i, 0) = Trapezoidal rule with 2^i intervals
        
        R(0, 0): 1 interval
        R(1, 0): 2 intervals
        R(2, 0): 4 intervals
        ...
    
    **Step 2**: Apply Richardson extrapolation column by column
        R(i, j) = R(i, j-1) + [R(i, j-1) - R(i-1, j-1)] / (4^j - 1)
        
        This formula eliminates the leading error term of order h^(2j).
    
    **Step 3**: Best estimate is R(max_steps-1, max_steps-1)
        Bottom-right corner of table
    
    Richardson Extrapolation Formula:
    ---------------------------------
    General form:
        R(i, j) = [4^j × R(i, j-1) - R(i-1, j-1)] / (4^j - 1)
    
    Equivalent to:
        R(i, j) = R(i, j-1) + [R(i, j-1) - R(i-1, j-1)] / (4^j - 1)
    
    Derivation:
    ----------
    Suppose approximation has error expansion:
        R(i, j-1) = I + c₁h^(2j) + c₂h^(2j+2) + ...
    
    where h = (b-a)/2^i is the step size.
    
    Then R(i-1, j-1) uses h' = 2h:
        R(i-1, j-1) = I + c₁(2h)^(2j) + c₂(2h)^(2j+2) + ...
                    = I + c₁·4^j·h^(2j) + c₂·4^(j+1)·h^(2j+2) + ...
    
    To eliminate the h^(2j) term:
        4^j × R(i, j-1) - R(i-1, j-1)
        = 4^j·I + 4^j·c₁·h^(2j) - I - c₁·4^j·h^(2j) + O(h^(2j+2))
        = (4^j - 1)I + O(h^(2j+2))
    
    Therefore:
        R(i, j) = [4^j × R(i, j-1) - R(i-1, j-1)] / (4^j - 1)
                = I + O(h^(2j+2))
    
    Each extrapolation step increases the order of accuracy by 2.
    
    Table Structure:
    ---------------
        j=0         j=1         j=2         j=3
    i=0 R(0,0)
    i=1 R(1,0)     R(1,1)
    i=2 R(2,0)     R(2,1)     R(2,2)
    i=3 R(3,0)     R(3,1)     R(3,2)     R(3,3)
    
    Column 0: Trapezoidal (O(h²))
    Column 1: Simpson-like (O(h⁴))
    Column 2: O(h⁶)
    Column 3: O(h⁸)
    
    Error Orders:
    ------------
    R(i, j) has error O(h^(2j+2)) where h = (b-a)/2^i
    
    - As i increases (down rows): h decreases, error decreases
    - As j increases (across columns): order increases, error decreases
    
    Best estimate: R(max_steps-1, max_steps-1)
    
    Convergence:
    -----------
    For smooth functions (many continuous derivatives):
    - Exponential convergence rate
    - Each row/column typically gains several decimal places
    - 4-5 rows often sufficient for machine precision
    
    Computational Cost:
    ------------------
    For n rows:
    - Function evaluations: 2^n - 1 (total from all trapezoidal rules)
    - Table computations: n(n+1)/2
    - Time: O(2^n)
    - Space: O(n²)
    
    Despite exponential cost, n=5 (31 function evaluations) typically
    gives 10+ digit accuracy for smooth functions.
    
    Parameters:
    ----------
    f : callable
        Function to integrate, f(x) returns float
    a : float
        Lower integration limit
    b : float
        Upper integration limit
    max_steps : int
        Number of rows in Romberg table (typically 4-6)
    
    Returns:
    -------
    tuple of (float, list of list)
        - Final estimate: R(max_steps-1, max_steps-1)
        - Romberg table: 2D list with table[i][j] = R(i, j)
    
    Examples:
    --------
    >>> f = lambda x: 1/(1+x)
    >>> result, table = romberg_integration(f, 0, 1, 5)
    >>> result
    0.6931471805...  # ln(2)
    
    Notes:
    -----
    - Assumes f is smooth (many continuous derivatives)
    - Poor for functions with discontinuities or singularities
    - Best for fixed-interval problems with smooth integrands
    - Can add stopping criterion based on convergence
    """
    table = [[None for _ in range(max_steps)] for _ in range(max_steps)]
    
    for i in range(max_steps):
        n = 1
        for _ in range(i):
            n *= 2
        table[i][0] = trapezoidal_rule(f, a, b, n)
    
    for j in range(1, max_steps):
        for i in range(j, max_steps):
            power_of_4 = 1
            for _ in range(j):
                power_of_4 *= 4
            
            numerator = table[i][j - 1] - table[i - 1][j - 1]
            denominator = power_of_4 - 1
            
            table[i][j] = table[i][j - 1] + numerator / denominator
    
    result = table[max_steps - 1][max_steps - 1]
    
    return result, table


def natural_log(x, terms=100):
    """
    Compute natural logarithm using Taylor series (for verification).
    
    Uses the Taylor series expansion around x=1:
        ln(x) = (x-1) - (x-1)²/2 + (x-1)³/3 - (x-1)⁴/4 + ...
    
    Valid for 0 < x ≤ 2. For x=2, we compute ln(2).
    
    Parameters:
    ----------
    x : float
        Argument (must be positive)
    terms : int
        Number of terms in series
    
    Returns:
    -------
    float
        Approximate value of ln(x)
    
    Notes:
    -----
    - For x=2, converges slowly but accurately with enough terms
    - Used only for verification against known value
    """
    if x <= 0:
        raise ValueError("Logarithm undefined for non-positive values")
    
    z = x - 1.0
    result = 0.0
    term = z
    
    for n in range(1, terms + 1):
        if n % 2 == 1:
            result += term / n
        else:
            result -= term / n
        term *= z
    
    return result


def main():
    """
    Main function: Demonstrate Romberg integration.
    
    Computes ∫[0 to 1] 1/(1+x) dx = ln(2)
    
    Displays:
    - Function and integration range
    - Complete Romberg table
    - Final estimate and actual error
    """
    print("=" * 70)
    print("Lecture 10 - Romberg Integration")
    print("=" * 70)
    print()
    
    f = lambda x: 1.0 / (1.0 + x)
    a = 0.0
    b = 1.0
    max_steps = 5
    
    print("Function: f(x) = 1 / (1 + x)")
    print(f"Integration Range: [{a}, {b}]")
    print(f"Exact Value: ln(2) = 0.6931471805599453...")
    print()
    
    result, table = romberg_integration(f, a, b, max_steps)
    
    print("Romberg Table:")
    print("-" * 70)
    
    header = "Row |"
    for j in range(max_steps):
        header += f"  j={j}          |"
    print(header)
    print("-" * 70)
    
    for i in range(max_steps):
        row_str = f" {i}  |"
        for j in range(max_steps):
            if table[i][j] is not None:
                row_str += f" {table[i][j]:.12f} |"
            else:
                row_str += "              |"
        print(row_str)
    
    print("-" * 70)
    print()
    
    exact_value = natural_log(2.0, 150)
    error = abs(result - exact_value)
    
    print(f"Final Estimate: {result:.16f}")
    print(f"Exact Value:    {exact_value:.16f}")
    print(f"Actual Error:   {error:.16e}")
    print("=" * 70)


if __name__ == "__main__":
    main()
