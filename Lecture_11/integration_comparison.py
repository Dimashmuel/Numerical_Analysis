"""
Lecture 11 - Exercise 1: Comparative Numerical Integration Lab

This module compares the performance and accuracy of different numerical
integration methods: Trapezoidal Rule, Simpson's Rule, and Romberg Integration.

Mathematical Background:
-----------------------
Numerical integration (quadrature) approximates definite integrals when
analytical solutions are difficult or impossible. Different methods have
different error characteristics and computational costs.

Test Problem:
------------
We compute: ∫[0 to π] sin(x) dx

**Exact Value**:
∫ sin(x) dx = -cos(x) + C
∫₀^π sin(x) dx = -cos(π) - (-cos(0)) = -(-1) - (-1) = 1 + 1 = 2.0

This is an excellent test case because:
1. Simple to evaluate: f(x) = sin(x)
2. Known exact answer: 2.0
3. Smooth (infinitely differentiable)
4. Derivatives easy to compute for error analysis
5. Common benchmark in numerical analysis

Integration Methods:
-------------------

**1. Trapezoidal Rule**:
Approximates integral by connecting function values with straight lines.

For n sub-intervals with h = (b-a)/n:
    T_n = (h/2) × [f(x₀) + 2f(x₁) + 2f(x₂) + ... + 2f(xₙ₋₁) + f(xₙ)]

**Error Formula**:
    E_trap = -(b-a)³/(12n²) × f''(ξ)  for some ξ ∈ [a, b]
    
    |E_trap| ≤ (b-a)³/(12n²) × max|f''(x)|

Error is O(h²) where h = (b-a)/n.

**2. Simpson's 1/3 Rule**:
Uses parabolic (quadratic) interpolation through 3 consecutive points.
Requires n to be even.

For n sub-intervals with h = (b-a)/n:
    S_n = (h/3) × [f(x₀) + 4f(x₁) + 2f(x₂) + 4f(x₃) + ... + 4f(xₙ₋₁) + f(xₙ)]

Pattern:
- First and last: coefficient 1
- Odd indices: coefficient 4
- Even indices (interior): coefficient 2

**Error Formula**:
    E_simp = -(b-a)⁵/(180n⁴) × f⁽⁴⁾(ξ)  for some ξ ∈ [a, b]
    
    |E_simp| ≤ (b-a)⁵/(180n⁴) × max|f⁽⁴⁾(x)|

Error is O(h⁴) where h = (b-a)/n.

**3. Romberg Integration**:
Systematic Richardson extrapolation on trapezoidal rule.

Builds table with error O(h^(2j+2)) for column j.
See Lecture 10 for full details.

Comparison of Methods:
---------------------

| Method | Error Order | Coefficient Pattern | n Requirement |
|--------|-------------|---------------------|---------------|
| Trapezoidal | O(h²) | 1, 2, 2, ..., 2, 1 | Any positive n |
| Simpson | O(h⁴) | 1, 4, 2, 4, ..., 4, 1 | n must be even |
| Romberg | O(h^(2j+2)) | Richardson formula | Powers of 2 |

For the same n:
- Simpson is typically much more accurate than Trapezoidal
- Romberg achieves highest accuracy with modest n

Calculating Required n:
----------------------
Given target error tolerance ε, we can calculate minimum n.

**Trapezoidal Rule**:
From |E_trap| ≤ (b-a)³/(12n²) × max|f''(x)|

Setting this ≤ ε:
    (b-a)³/(12n²) × max|f''(x)| ≤ ε
    n² ≥ (b-a)³ × max|f''(x)| / (12ε)
    n ≥ √[(b-a)³ × max|f''(x)| / (12ε)]

For our test: f(x) = sin(x), [0, π]
    f''(x) = -sin(x)
    max|f''(x)| = 1  (occurs at x = π/2)
    
    n ≥ √[π³ × 1 / (12ε)]
    n ≥ √[π³ / (12ε)]

For ε = 10⁻⁴:
    n ≥ √[31.006 / 0.0012]
    n ≥ √[25838.5]
    n ≥ 160.7
    
Round up to even: n = 162

**Simpson's Rule**:
From |E_simp| ≤ (b-a)⁵/(180n⁴) × max|f⁽⁴⁾(x)|

For f(x) = sin(x):
    f⁽⁴⁾(x) = sin(x)
    max|f⁽⁴⁾(x)| = 1
    
    n ≥ ⁴√[(b-a)⁵ × max|f⁽⁴⁾(x)| / (180ε)]
    n ≥ ⁴√[π⁵ / (180ε)]

For ε = 10⁻⁴:
    n ≥ ⁴√[306.02 / 0.018]
    n ≥ ⁴√[17001]
    n ≥ 11.4
    
Round up to even: n = 12

Much smaller n required for Simpson! This is the power of O(h⁴) vs O(h²).

Why Simpson is More Accurate:
-----------------------------
**1. Higher Order Polynomial**:
- Trapezoidal: Linear interpolation (degree 1)
- Simpson: Parabolic interpolation (degree 2)
- Higher degree → better approximation of curve

**2. Error Order**:
- Trapezoidal: O(h²)
- Simpson: O(h⁴)
- Halving h: Trap error reduces by 1/4, Simpson by 1/16

**3. Exact for Polynomials**:
- Trapezoidal: Exact for linear functions
- Simpson: Exact for cubic polynomials!
  (Even though it uses parabolas, it integrates cubics exactly)

**4. Coefficient Structure**:
Simpson's 4-2-4-2 pattern weights interior points more heavily,
better capturing curve behavior.

For sin(x) which is smooth and "well-behaved":
- Parabolic approximation is much closer than linear
- Error formula has h⁴ vs h² → quadratic improvement
- Fourth derivative (sin) smaller than second derivative (-sin)

Expected Results:
----------------
For target error 10⁻⁴ and f(x) = sin(x) on [0, π]:

**Trapezoidal (n ≈ 162)**:
- Required n: ~162
- Error: ~10⁻⁴ (by design)
- Evaluations: 163

**Simpson (n = 162)**:
- Same n as Trapezoidal
- Error: ~10⁻⁸ or better!
- Evaluations: 163
- 10,000× more accurate for same cost

**Romberg (5 rows)**:
- Evaluations: 31
- Error: ~10⁻¹² or better
- Much fewer evaluations, much higher accuracy

Practical Implications:
----------------------
**When to Use Trapezoidal**:
- Simple implementation
- Adaptive quadrature (variable h)
- Non-smooth functions
- Quick estimates

**When to Use Simpson**:
- Smooth functions
- Better accuracy needed
- Fixed interval
- Standard choice for most problems

**When to Use Romberg**:
- Very high accuracy needed
- Smooth functions
- Fixed interval
- Willing to store table

Implementation Notes:
--------------------
All methods implemented from scratch using:
- Basic arithmetic
- Loops and conditionals
- Manual calculation of π and square roots
- No external libraries (numpy, scipy)
"""


def calculate_pi(terms=10000):
    """
    Calculate π using Leibniz formula (for demonstration).
    
    π/4 = 1 - 1/3 + 1/5 - 1/7 + 1/9 - ...
    
    Converges slowly but accurately with enough terms.
    
    Parameters:
    ----------
    terms : int
        Number of terms in series
    
    Returns:
    -------
    float
        Approximation of π
    """
    pi_over_4 = 0.0
    for n in range(terms):
        sign = 1 if n % 2 == 0 else -1
        pi_over_4 += sign / (2 * n + 1)
    return 4.0 * pi_over_4


def sin_manual(x, terms=50):
    """
    Calculate sin(x) using Taylor series.
    
    sin(x) = x - x³/3! + x⁵/5! - x⁷/7! + ...
    
    Parameters:
    ----------
    x : float
        Angle in radians
    terms : int
        Number of terms in series
    
    Returns:
    -------
    float
        sin(x)
    """
    result = 0.0
    term = x
    
    for n in range(terms):
        result += term
        term *= -x * x / ((2 * n + 2) * (2 * n + 3))
    
    return result


def sqrt_manual(x, tolerance=1e-12):
    """
    Calculate square root using Newton's method.
    
    To find √x, solve: y² - x = 0
    Newton iteration: y_new = (y + x/y) / 2
    
    Parameters:
    ----------
    x : float
        Number to take square root of
    tolerance : float
        Convergence tolerance
    
    Returns:
    -------
    float
        √x
    """
    if x < 0:
        raise ValueError("Cannot take square root of negative number")
    if x == 0:
        return 0.0
    
    y = x / 2.0
    
    while True:
        y_new = (y + x / y) / 2.0
        if abs(y_new - y) < tolerance:
            return y_new
        y = y_new


def trapezoidal_rule(f, a, b, n):
    """
    Compute composite trapezoidal rule approximation.
    
    Mathematical Formula:
    --------------------
    T_n = (h/2) × [f(x₀) + 2f(x₁) + ... + 2f(xₙ₋₁) + f(xₙ)]
    
    where h = (b-a)/n and xᵢ = a + ih.
    
    Derivation:
    ----------
    Each trapezoid approximates area over [xᵢ, xᵢ₊₁]:
        Area_i = (h/2) × [f(xᵢ) + f(xᵢ₊₁)]
    
    Summing n trapezoids and collecting terms:
        T_n = (h/2) × [f(x₀) + 2f(x₁) + ... + 2f(xₙ₋₁) + f(xₙ)]
    
    Error Analysis:
    --------------
    For f with continuous f'':
        E = -(b-a)³/(12n²) × f''(ξ)  for some ξ ∈ [a,b]
    
    Error bound:
        |E| ≤ (b-a)³/(12n²) × max|f''(x)|
    
    Error is O(h²) where h = (b-a)/n.
    
    Parameters:
    ----------
    f : callable
        Function to integrate
    a : float
        Lower limit
    b : float
        Upper limit
    n : int
        Number of sub-intervals
    
    Returns:
    -------
    float
        Trapezoidal approximation
    
    Complexity:
    ----------
    Time: O(n) - n+1 function evaluations
    Space: O(1) - constant space
    """
    h = (b - a) / n
    
    total = f(a) / 2.0
    
    for i in range(1, n):
        x = a + i * h
        total += f(x)
    
    total += f(b) / 2.0
    
    return h * total


def simpsons_rule(f, a, b, n):
    """
    Compute composite Simpson's 1/3 rule approximation.
    
    Mathematical Formula:
    --------------------
    S_n = (h/3) × [f(x₀) + 4f(x₁) + 2f(x₂) + 4f(x₃) + ... + f(xₙ)]
    
    where h = (b-a)/n, n must be even, and xᵢ = a + ih.
    
    Coefficient pattern:
    - x₀ and xₙ: coefficient 1
    - Odd indices: coefficient 4
    - Even indices (interior): coefficient 2
    
    Derivation:
    ----------
    Simpson's rule on [x₀, x₂] with midpoint x₁:
        ∫[x₀ to x₂] f(x) dx ≈ (h/3)[f(x₀) + 4f(x₁) + f(x₂)]
    
    where h = (x₂-x₀)/2.
    
    This formula is exact for polynomials up to degree 3!
    
    Proof of exactness for cubics:
    Let f(x) = ax³ + bx² + cx + d
    The Simpson formula integrates this exactly, even though
    it's based on parabolic (degree 2) interpolation.
    
    For composite rule, apply to each pair of sub-intervals:
        [x₀,x₂], [x₂,x₄], ..., [xₙ₋₂,xₙ]
    
    Collecting terms gives the 1-4-2-4-...-4-2-4-1 pattern.
    
    Error Analysis:
    --------------
    For f with continuous f⁽⁴⁾:
        E = -(b-a)⁵/(180n⁴) × f⁽⁴⁾(ξ)  for some ξ ∈ [a,b]
    
    Error bound:
        |E| ≤ (b-a)⁵/(180n⁴) × max|f⁽⁴⁾(x)|
    
    Error is O(h⁴) where h = (b-a)/n.
    
    Much better than trapezoidal's O(h²)!
    
    Parameters:
    ----------
    f : callable
        Function to integrate
    a : float
        Lower limit
    b : float
        Upper limit
    n : int
        Number of sub-intervals (must be even)
    
    Returns:
    -------
    float
        Simpson's rule approximation
    
    Raises:
    ------
    ValueError
        If n is not even
    
    Complexity:
    ----------
    Time: O(n) - n+1 function evaluations
    Space: O(1) - constant space
    
    Notes:
    -----
    - n must be even for proper pairing
    - Same number of evaluations as trapezoidal
    - Much more accurate for smooth functions
    - Exact for polynomials up to degree 3
    """
    if n % 2 != 0:
        raise ValueError("n must be even for Simpson's rule")
    
    h = (b - a) / n
    
    total = f(a) + f(b)
    
    for i in range(1, n):
        x = a + i * h
        if i % 2 == 1:
            total += 4 * f(x)
        else:
            total += 2 * f(x)
    
    return (h / 3.0) * total


def calculate_required_n_trapezoidal(a, b, tolerance, max_f_double_prime):
    """
    Calculate required n for trapezoidal rule to achieve target error.
    
    Mathematical Derivation:
    -----------------------
    Error bound for trapezoidal rule:
        |E| ≤ (b-a)³/(12n²) × max|f''(x)|
    
    To achieve |E| ≤ ε (tolerance):
        (b-a)³/(12n²) × max|f''(x)| ≤ ε
    
    Solving for n:
        n² ≥ (b-a)³ × max|f''(x)| / (12ε)
        n ≥ √[(b-a)³ × max|f''(x)| / (12ε)]
    
    Example: f(x) = sin(x) on [0, π]
    ----------
    f'(x) = cos(x)
    f''(x) = -sin(x)
    max|f''(x)| = 1  (at x = π/2)
    
    For ε = 10⁻⁴:
        n ≥ √[π³ / (12 × 10⁻⁴)]
        n ≥ √[31.006 / 0.0012]
        n ≥ √25838.5
        n ≥ 160.7
    
    Round up to even for compatibility: n = 162
    
    Parameters:
    ----------
    a : float
        Lower integration limit
    b : float
        Upper integration limit
    tolerance : float
        Target error tolerance
    max_f_double_prime : float
        Maximum value of |f''(x)| on [a, b]
    
    Returns:
    -------
    int
        Minimum n (rounded up to even) to achieve tolerance
    
    Notes:
    -----
    - Returns even n for compatibility with Simpson's rule
    - Conservative estimate (assumes worst case f'')
    - Actual error may be smaller
    """
    numerator = (b - a) ** 3 * max_f_double_prime
    denominator = 12.0 * tolerance
    
    n_squared = numerator / denominator
    n_float = sqrt_manual(n_squared)
    
    n = int(n_float) + 1
    
    if n % 2 != 0:
        n += 1
    
    return n


def romberg_integration(f, a, b, max_steps):
    """
    Romberg integration using Richardson extrapolation.
    
    See Lecture 10 for full documentation.
    
    Formula: R(i,j) = R(i,j-1) + [R(i,j-1) - R(i-1,j-1)]/(4^j - 1)
    
    Parameters:
    ----------
    f : callable
        Function to integrate
    a : float
        Lower limit
    b : float
        Upper limit
    max_steps : int
        Number of rows in Romberg table
    
    Returns:
    -------
    float
        Best estimate R(max_steps-1, max_steps-1)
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
    
    return table[max_steps - 1][max_steps - 1]


def main():
    """
    Main function: Compare numerical integration methods.
    
    Tests Trapezoidal, Simpson, and Romberg on:
        f(x) = sin(x), [0, π], exact = 2.0
    """
    print("=" * 75)
    print("Lecture 11 - Integration Comparison Lab")
    print("=" * 75)
    print()
    
    pi = calculate_pi(10000)
    
    f = lambda x: sin_manual(x)
    a = 0.0
    b = pi
    exact_value = 2.0
    
    print(f"Function: f(x) = sin(x)")
    print(f"Integration Range: [0, π]")
    print(f"Exact Value: 2.0")
    print(f"Target Error: 1.0e-4")
    print()
    
    tolerance = 1e-4
    max_f_double_prime = 1.0
    
    n_trap = calculate_required_n_trapezoidal(a, b, tolerance, max_f_double_prime)
    
    print(f"Required n for Trapezoidal Rule (tolerance 1e-4): {n_trap}")
    print()
    
    result_trap = trapezoidal_rule(f, a, b, n_trap)
    error_trap = abs(result_trap - exact_value)
    
    result_simp = simpsons_rule(f, a, b, n_trap)
    error_simp = abs(result_simp - exact_value)
    
    result_romb = romberg_integration(f, a, b, 5)
    error_romb = abs(result_romb - exact_value)
    
    print("Comparison Table:")
    print("-" * 75)
    print(f"{'Method':<20} {'n':<10} {'Result':<20} {'Absolute Error':<20}")
    print("-" * 75)
    print(f"{'Trapezoidal':<20} {n_trap:<10} {result_trap:<20.15f} {error_trap:<20.15e}")
    print(f"{'Simpson':<20} {n_trap:<10} {result_simp:<20.15f} {error_simp:<20.15e}")
    print(f"{'Romberg (5 rows)':<20} {'31 evals':<10} {result_romb:<20.15f} {error_romb:<20.15e}")
    print("-" * 75)
    print()
    
    print("Key Observations:")
    print("-" * 75)
    print(f"1. Simpson's error is ~{error_trap/error_simp:.1f}× smaller than Trapezoidal")
    print(f"   for the SAME number of function evaluations (n={n_trap}).")
    print()
    print("2. Why Simpson is more accurate:")
    print("   - Uses parabolic (quadratic) interpolation vs linear")
    print("   - Error is O(h⁴) vs O(h²) - quartic vs quadratic")
    print("   - Exact for polynomials up to degree 3")
    print("   - Better coefficient weighting (4-2-4-2 pattern)")
    print()
    print("3. Romberg achieves even higher accuracy with fewer evaluations")
    print(f"   using Richardson extrapolation (only {31} vs {n_trap}).")
    print("=" * 75)


if __name__ == "__main__":
    main()
