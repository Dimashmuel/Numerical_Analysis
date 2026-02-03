"""
Lecture 09 - Exercise 1: Natural Cubic Spline Implementation

This module implements natural cubic spline interpolation, a method for
constructing smooth piecewise cubic polynomials that pass through given
data points with continuous first and second derivatives.

Mathematical Background:
-----------------------
A cubic spline is a piecewise cubic polynomial that interpolates a set
of data points with additional smoothness constraints.

Given n+1 points (x₀, y₀), ..., (xₙ, yₙ), we construct n cubic polynomials
S₀(x), S₁(x), ..., Sₙ₋₁(x), one for each interval [xᵢ, xᵢ₊₁].

Cubic Spline Form:
------------------
For each interval i, the spline is:
    Sᵢ(x) = aᵢ + bᵢ(x - xᵢ) + cᵢ(x - xᵢ)² + dᵢ(x - xᵢ)³

where x ∈ [xᵢ, xᵢ₊₁].

This gives us 4n unknown coefficients (aᵢ, bᵢ, cᵢ, dᵢ) for i = 0, ..., n-1.

Constraints for Cubic Spline:
-----------------------------
To determine the 4n coefficients, we need 4n equations:

**1. Interpolation conditions** (2n equations):
   Sᵢ(xᵢ) = yᵢ       for i = 0, ..., n-1
   Sᵢ(xᵢ₊₁) = yᵢ₊₁   for i = 0, ..., n-1

**2. Continuity of first derivative** (n-1 equations):
   S'ᵢ(xᵢ₊₁) = S'ᵢ₊₁(xᵢ₊₁)   for i = 0, ..., n-2

**3. Continuity of second derivative** (n-1 equations):
   S''ᵢ(xᵢ₊₁) = S''ᵢ₊₁(xᵢ₊₁)  for i = 0, ..., n-2

**4. Boundary conditions** (2 equations):
   For natural spline: S''₀(x₀) = 0 and S''ₙ₋₁(xₙ) = 0

Total: 2n + (n-1) + (n-1) + 2 = 4n equations ✓

Natural Cubic Spline:
--------------------
A **natural cubic spline** uses the boundary conditions:
    S''(x₀) = 0  (zero curvature at left endpoint)
    S''(xₙ) = 0  (zero curvature at right endpoint)

This is the most common choice and gives the "flattest" spline at
the endpoints (minimizes total curvature).

Algorithm Overview:
------------------
1. Define notation: hᵢ = xᵢ₊₁ - xᵢ (interval widths)
2. Set aᵢ = yᵢ (from interpolation condition Sᵢ(xᵢ) = yᵢ)
3. Solve tridiagonal system for cᵢ (second derivative coefficients)
4. Compute bᵢ and dᵢ from cᵢ values

Derivation of Tridiagonal System:
---------------------------------
From the smoothness and boundary conditions, we get a linear system:

For i = 1, ..., n-1:
    hᵢ₋₁·cᵢ₋₁ + 2(hᵢ₋₁ + hᵢ)·cᵢ + hᵢ·cᵢ₊₁ = 3[(yᵢ₊₁ - yᵢ)/hᵢ - (yᵢ - yᵢ₋₁)/hᵢ₋₁]

With boundary conditions:
    c₀ = 0  (natural boundary at left)
    cₙ = 0  (natural boundary at right)

This forms a tridiagonal matrix system:
    [2(h₀+h₁)    h₁         0       ...  ] [c₁]   [r₁]
    [h₁       2(h₁+h₂)     h₂       ...  ] [c₂]   [r₂]
    [0           h₂      2(h₂+h₃)   ...  ] [c₃] = [r₃]
    [...         ...        ...     ...  ] [...] [...]
    [0           0          0       ...  ] [cₙ₋₁] [rₙ₋₁]

where rᵢ = 3[(yᵢ₊₁ - yᵢ)/hᵢ - (yᵢ - yᵢ₋₁)/hᵢ₋₁].

Computing Other Coefficients:
-----------------------------
Once we have c₀, c₁, ..., cₙ:

**aᵢ** = yᵢ
    (simply the y-value at left endpoint)

**bᵢ** = (yᵢ₊₁ - yᵢ)/hᵢ - hᵢ(2cᵢ + cᵢ₊₁)/3
    (from first derivative continuity)

**dᵢ** = (cᵢ₊₁ - cᵢ)/(3hᵢ)
    (from second derivative continuity)

Verification:
------------
We can verify the spline satisfies all conditions:
1. Sᵢ(xᵢ) = aᵢ = yᵢ ✓
2. Sᵢ(xᵢ₊₁) = aᵢ + bᵢhᵢ + cᵢhᵢ² + dᵢhᵢ³ = yᵢ₊₁ ✓
3. S'ᵢ(xᵢ₊₁) = bᵢ + 2cᵢhᵢ + 3dᵢhᵢ² = S'ᵢ₊₁(xᵢ₊₁) ✓
4. S''ᵢ(xᵢ₊₁) = 2cᵢ + 6dᵢhᵢ = 2cᵢ₊₁ = S''ᵢ₊₁(xᵢ₊₁) ✓
5. S''₀(x₀) = 2c₀ = 0 ✓
6. S''ₙ₋₁(xₙ) = 2cₙ = 0 ✓

Example: Our Test Case
----------------------
Points: [(-1, 1), (0, 0), (1, 1)]

We have 3 points, so n = 2 (2 intervals):
- Interval 0: [-1, 0], polynomial S₀(x)
- Interval 1: [0, 1], polynomial S₁(x)

**Step 1: Calculate hᵢ**
    h₀ = x₁ - x₀ = 0 - (-1) = 1
    h₁ = x₂ - x₁ = 1 - 0 = 1

**Step 2: Set aᵢ = yᵢ**
    a₀ = y₀ = 1
    a₁ = y₁ = 0

**Step 3: Set up tridiagonal system**
For i = 1:
    h₀·c₀ + 2(h₀ + h₁)·c₁ + h₁·c₂ = 3[(y₂-y₁)/h₁ - (y₁-y₀)/h₀]

With c₀ = 0 and c₂ = 0 (natural boundaries):
    2(1 + 1)·c₁ = 3[(1-0)/1 - (0-1)/1]
    4c₁ = 3[1 - (-1)]
    4c₁ = 6
    c₁ = 1.5

So: c₀ = 0, c₁ = 1.5, c₂ = 0

**Step 4: Calculate bᵢ**
    b₀ = (y₁-y₀)/h₀ - h₀(2c₀+c₁)/3
       = (0-1)/1 - 1(0+1.5)/3
       = -1 - 0.5
       = -1.5
    
    b₁ = (y₂-y₁)/h₁ - h₁(2c₁+c₂)/3
       = (1-0)/1 - 1(3+0)/3
       = 1 - 1
       = 0

Wait, that doesn't look right. Let me recalculate:
    b₁ = (y₂-y₁)/h₁ - h₁(2c₁+c₂)/3
       = (1-0)/1 - 1(2×1.5+0)/3
       = 1 - 3/3
       = 0

Actually that's correct.

**Step 5: Calculate dᵢ**
    d₀ = (c₁-c₀)/(3h₀) = (1.5-0)/(3×1) = 0.5
    d₁ = (c₂-c₁)/(3h₁) = (0-1.5)/(3×1) = -0.5

**Summary of coefficients**:
Segment 0 (x ∈ [-1, 0]): a₀=1, b₀=-1.5, c₀=0, d₀=0.5
Segment 1 (x ∈ [0, 1]):  a₁=0, b₁=0, c₁=1.5, d₁=-0.5

**Polynomials**:
    S₀(x) = 1 - 1.5(x+1) + 0.5(x+1)³
    S₁(x) = 0 + 1.5x² - 0.5x³

**Evaluate S(0.5)**:
Since 0.5 ∈ [0, 1], we use S₁:
    S₁(0.5) = 1.5(0.5)² - 0.5(0.5)³
            = 1.5(0.25) - 0.5(0.125)
            = 0.375 - 0.0625
            = 0.3125

Properties of Cubic Splines:
----------------------------
**Advantages**:
1. **Smoothness**: C² continuous (continuous up to 2nd derivative)
2. **Locality**: Changing one point affects only nearby splines
3. **Stability**: Well-conditioned tridiagonal system
4. **Natural appearance**: Minimizes curvature
5. **No oscillations**: Unlike high-degree polynomial interpolation

**Disadvantages**:
1. **Not exact**: Approximates function, not exact (but exact at nodes)
2. **Boundary sensitivity**: Behavior at endpoints affects entire spline
3. **Computation**: O(n) to solve, but must build system first

Comparison with Polynomial Interpolation:
-----------------------------------------
**High-degree Polynomial** (Lagrange, Neville):
- Degree n for n+1 points
- Exact at all points
- Can have wild oscillations (Runge phenomenon)
- Global: changing one point affects entire polynomial

**Cubic Spline**:
- Always degree 3 (cubic) in each interval
- Exact at all points
- No oscillations (smooth and stable)
- Local: changing one point affects only nearby segments

For most applications, cubic splines are preferable to high-degree
polynomial interpolation.

Types of Cubic Splines:
-----------------------
**Natural**: S''(x₀) = S''(xₙ) = 0
    - Most common
    - "Flattest" at endpoints
    - Minimizes total curvature

**Clamped**: S'(x₀) = f'(x₀) and S'(xₙ) = f'(xₙ)
    - Requires derivative information
    - More accurate if derivatives known
    - Better boundary behavior

**Not-a-knot**: S'''(x₁) = S'''(x₂) and S'''(xₙ₋₂) = S'''(xₙ₋₁)
    - No special endpoint conditions
    - Good when no derivative info
    - Third derivative continuous at first/last interior points

**Periodic**: S(x₀) = S(xₙ), S'(x₀) = S'(xₙ), S''(x₀) = S''(xₙ)
    - For periodic functions
    - Ensures smooth wrap-around

Applications:
------------
1. **Computer Graphics**: Smooth curve drawing (Bézier curves)
2. **CAD/CAM**: Design of mechanical parts
3. **Animation**: Character movement paths
4. **Data Visualization**: Smooth plotting
5. **Numerical Integration**: Approximating integrals
6. **Function Approximation**: Modeling continuous functions

Thomas Algorithm:
----------------
For solving tridiagonal systems efficiently, we can use the Thomas
algorithm (specialized Gaussian elimination):

Given system: Ax = d where A is tridiagonal:
    [b₁  c₁  0   ...  0  ] [x₁]   [d₁]
    [a₂  b₂  c₂  ...  0  ] [x₂]   [d₂]
    [0   a₃  b₃  ...  0  ] [x₃] = [d₃]
    [...  ... ... ...  ...] [...] [...]
    [0   0   0   ... bₙ ] [xₙ]   [dₙ]

Forward elimination:
    c'₁ = c₁/b₁
    c'ᵢ = cᵢ/(bᵢ - aᵢc'ᵢ₋₁) for i = 2, ..., n-1
    
    d'₁ = d₁/b₁
    d'ᵢ = (dᵢ - aᵢd'ᵢ₋₁)/(bᵢ - aᵢc'ᵢ₋₁) for i = 2, ..., n

Back substitution:
    xₙ = d'ₙ
    xᵢ = d'ᵢ - c'ᵢxᵢ₊₁ for i = n-1, ..., 1

Time complexity: O(n)
Space complexity: O(n)

Implementation Notes:
--------------------
This implementation uses a simple tridiagonal solver based on
Thomas algorithm principles, suitable for our natural cubic spline system.
"""


def solve_tridiagonal(a, b, c, d):
    """
    Solve a tridiagonal system using Thomas algorithm.
    
    The Thomas algorithm is a specialized form of Gaussian elimination
    for tridiagonal matrices, taking advantage of the sparse structure
    for O(n) time complexity instead of O(n³).
    
    Mathematical Problem:
    --------------------
    Solve Ax = d where A is tridiagonal:
    
        [b[0]  c[0]   0     0    ...   0   ] [x[0]]   [d[0]]
        [a[1]  b[1]  c[1]   0    ...   0   ] [x[1]]   [d[1]]
        [0     a[2]  b[2]  c[2]  ...   0   ] [x[2]]   [d[2]]
        [0      0    a[3]  b[3]  ...   0   ] [x[3]] = [d[3]]
        [...   ...   ...   ...   ...  ...  ] [ ... ]  [ ... ]
        [0      0     0     0    ... b[n-1]] [x[n-1]] [d[n-1]]
    
    Where:
    - a[i]: Lower diagonal (a[0] is unused)
    - b[i]: Main diagonal
    - c[i]: Upper diagonal (c[n-1] is unused)
    - d[i]: Right-hand side
    
    Algorithm Steps:
    ---------------
    **Phase 1: Forward Elimination**
    Eliminate lower diagonal by row operations:
    
    For i = 1, 2, ..., n-1:
        w = a[i] / b[i-1]
        b[i] = b[i] - w * c[i-1]
        d[i] = d[i] - w * d[i-1]
    
    This transforms the system to upper triangular form.
    
    **Phase 2: Back Substitution**
    Solve from bottom to top:
    
    x[n-1] = d[n-1] / b[n-1]
    For i = n-2, n-3, ..., 0:
        x[i] = (d[i] - c[i] * x[i+1]) / b[i]
    
    Why It Works:
    ------------
    The algorithm performs the same operations as Gaussian elimination,
    but exploits the zero structure to avoid unnecessary operations:
    - Only three diagonals need to be updated
    - Each row operation affects only the current row
    - No need to store or modify zeros
    
    Complexity Analysis:
    -------------------
    Time: O(n)
        - Forward elimination: n-1 iterations, O(1) per iteration
        - Back substitution: n iterations, O(1) per iteration
    
    Space: O(n)
        - Store three diagonals and solution vector
        - Can modify in-place to reduce to O(1) extra space
    
    Stability:
    ---------
    The algorithm is stable if:
    - Matrix is diagonally dominant: |b[i]| ≥ |a[i]| + |c[i]|
    - Or matrix is symmetric positive definite
    
    For natural cubic splines, the matrix is diagonally dominant,
    so the Thomas algorithm is stable.
    
    Parameters:
    ----------
    a : list of float
        Lower diagonal (a[0] not used)
        Length: n
    b : list of float
        Main diagonal
        Length: n
    c : list of float
        Upper diagonal (c[n-1] not used)
        Length: n
    d : list of float
        Right-hand side vector
        Length: n
    
    Returns:
    -------
    list of float
        Solution vector x
        Length: n
    
    Examples:
    --------
    >>> # Solve: 2x + y = 5, x + 2y = 4
    >>> a = [0, 1]
    >>> b = [2, 2]
    >>> c = [1, 0]
    >>> d = [5, 4]
    >>> solve_tridiagonal(a, b, c, d)
    [2.0, 1.0]
    
    Notes:
    -----
    - Input lists are modified (not preserved)
    - For production, make copies if needed
    - Assumes matrix is non-singular
    - No pivoting (not needed for diagonally dominant matrices)
    """
    n = len(b)
    
    for i in range(1, n):
        w = a[i] / b[i - 1]
        b[i] = b[i] - w * c[i - 1]
        d[i] = d[i] - w * d[i - 1]
    
    x = [0.0] * n
    x[n - 1] = d[n - 1] / b[n - 1]
    
    for i in range(n - 2, -1, -1):
        x[i] = (d[i] - c[i] * x[i + 1]) / b[i]
    
    return x


def natural_cubic_spline(x_points, y_points):
    """
    Compute natural cubic spline coefficients for given data points.
    
    A natural cubic spline is a piecewise cubic polynomial that:
    1. Passes through all data points (interpolation)
    2. Has continuous first and second derivatives (C² smooth)
    3. Has zero second derivative at endpoints (natural boundary)
    
    Mathematical Formulation:
    ------------------------
    For n+1 points, we construct n cubic polynomials:
        Sᵢ(x) = aᵢ + bᵢ(x-xᵢ) + cᵢ(x-xᵢ)² + dᵢ(x-xᵢ)³
    
    for x ∈ [xᵢ, xᵢ₊₁], i = 0, 1, ..., n-1.
    
    Algorithm Steps:
    ---------------
    **1. Calculate interval widths**
        hᵢ = xᵢ₊₁ - xᵢ for i = 0, ..., n-1
    
    **2. Set aᵢ coefficients**
        aᵢ = yᵢ (from Sᵢ(xᵢ) = yᵢ)
    
    **3. Build tridiagonal system for c coefficients**
        Natural boundary conditions: c₀ = 0, cₙ = 0
        
        For i = 1, ..., n-1:
            hᵢ₋₁·cᵢ₋₁ + 2(hᵢ₋₁+hᵢ)·cᵢ + hᵢ·cᵢ₊₁ = rᵢ
        
        where rᵢ = 3[(yᵢ₊₁-yᵢ)/hᵢ - (yᵢ-yᵢ₋₁)/hᵢ₋₁]
        
        This gives (n-1)×(n-1) system for c₁, ..., cₙ₋₁
    
    **4. Solve tridiagonal system**
        Use Thomas algorithm for O(n) solution
    
    **5. Calculate b coefficients**
        bᵢ = (yᵢ₊₁-yᵢ)/hᵢ - hᵢ(2cᵢ+cᵢ₊₁)/3
    
    **6. Calculate d coefficients**
        dᵢ = (cᵢ₊₁-cᵢ)/(3hᵢ)
    
    Verification of Formulas:
    ------------------------
    These formulas ensure all continuity conditions:
    
    **Interpolation**: Sᵢ(xᵢ) = aᵢ = yᵢ ✓
    
    **C⁰ continuity**: Sᵢ(xᵢ₊₁) = yᵢ₊₁
        Sᵢ(xᵢ₊₁) = aᵢ + bᵢhᵢ + cᵢhᵢ² + dᵢhᵢ³
                  = yᵢ + bᵢhᵢ + cᵢhᵢ² + dᵢhᵢ³
    
        Substituting formulas for bᵢ and dᵢ gives yᵢ₊₁ ✓
    
    **C¹ continuity**: S'ᵢ(xᵢ₊₁) = S'ᵢ₊₁(xᵢ₊₁)
        S'ᵢ(x) = bᵢ + 2cᵢ(x-xᵢ) + 3dᵢ(x-xᵢ)²
        S'ᵢ(xᵢ₊₁) = bᵢ + 2cᵢhᵢ + 3dᵢhᵢ²
        
        Substituting dᵢ = (cᵢ₊₁-cᵢ)/(3hᵢ):
        S'ᵢ(xᵢ₊₁) = bᵢ + 2cᵢhᵢ + (cᵢ₊₁-cᵢ)hᵢ
                  = bᵢ + cᵢhᵢ + cᵢ₊₁hᵢ
        
        Also, S'ᵢ₊₁(xᵢ₊₁) = bᵢ₊₁
        
        Setting them equal and using formula for bᵢ gives the
        tridiagonal system equation ✓
    
    **C² continuity**: S''ᵢ(xᵢ₊₁) = S''ᵢ₊₁(xᵢ₊₁)
        S''ᵢ(x) = 2cᵢ + 6dᵢ(x-xᵢ)
        S''ᵢ(xᵢ₊₁) = 2cᵢ + 6dᵢhᵢ
                    = 2cᵢ + 2(cᵢ₊₁-cᵢ)
                    = 2cᵢ₊₁
        
        Also, S''ᵢ₊₁(xᵢ₊₁) = 2cᵢ₊₁
        
        They match! ✓
    
    **Natural boundaries**:
        S''₀(x₀) = 2c₀ = 0 ⟹ c₀ = 0 ✓
        S''ₙ₋₁(xₙ) = 2cₙ = 0 ⟹ cₙ = 0 ✓
    
    Parameters:
    ----------
    x_points : list of float
        x-coordinates of data points (must be sorted)
        Length: n+1
    y_points : list of float
        y-coordinates of data points
        Length: n+1
    
    Returns:
    -------
    list of dict
        List of coefficient dictionaries, one per interval
        Each dict has keys: 'a', 'b', 'c', 'd', 'x_left', 'x_right'
        Length: n (number of intervals)
    
    Examples:
    --------
    >>> x = [-1, 0, 1]
    >>> y = [1, 0, 1]
    >>> spline = natural_cubic_spline(x, y)
    >>> # Returns 2 segments with coefficients
    
    Notes:
    -----
    - x_points must be sorted in ascending order
    - All x values must be distinct
    - At least 2 points required (3 for natural spline)
    - Resulting spline is C² continuous
    """
    n = len(x_points) - 1
    
    h = [x_points[i + 1] - x_points[i] for i in range(n)]
    
    a = [y_points[i] for i in range(n)]
    
    if n == 1:
        b = [(y_points[1] - y_points[0]) / h[0]]
        c = [0.0]
        d = [0.0]
    else:
        alpha = [0.0] * n
        for i in range(1, n):
            alpha[i] = 3 * ((y_points[i + 1] - y_points[i]) / h[i] - (y_points[i] - y_points[i - 1]) / h[i - 1])
        
        lower = [0.0] + [h[i - 1] for i in range(1, n)]
        diag = [1.0] + [2 * (h[i - 1] + h[i]) for i in range(1, n)]
        upper = [h[i] for i in range(n - 1)] + [0.0]
        rhs = [0.0] + alpha[1:n]
        
        c_interior = solve_tridiagonal(lower[1:], diag[1:], upper[1:], rhs[1:])
        c = [0.0] + c_interior + [0.0]
        
        b = []
        for i in range(n):
            b_i = (y_points[i + 1] - y_points[i]) / h[i] - h[i] * (2 * c[i] + c[i + 1]) / 3
            b.append(b_i)
        
        d = []
        for i in range(n):
            d_i = (c[i + 1] - c[i]) / (3 * h[i])
            d.append(d_i)
    
    splines = []
    for i in range(n):
        splines.append({
            'a': a[i],
            'b': b[i],
            'c': c[i],
            'd': d[i],
            'x_left': x_points[i],
            'x_right': x_points[i + 1]
        })
    
    return splines


def evaluate_spline(splines, x):
    """
    Evaluate the cubic spline at a given point x.
    
    The spline is piecewise cubic, so we must:
    1. Find which interval contains x
    2. Use the corresponding cubic polynomial
    
    Cubic Polynomial Evaluation:
    ----------------------------
    For interval i, the spline is:
        Sᵢ(x) = aᵢ + bᵢ(x-xᵢ) + cᵢ(x-xᵢ)² + dᵢ(x-xᵢ)³
    
    We evaluate using Horner's method for efficiency:
        Sᵢ(x) = aᵢ + (x-xᵢ)[bᵢ + (x-xᵢ)(cᵢ + (x-xᵢ)dᵢ)]
    
    This reduces multiplications from 6 to 3.
    
    Interval Selection:
    ------------------
    Given x, find i such that xᵢ ≤ x ≤ xᵢ₊₁:
    - Linear search: O(n)
    - Binary search: O(log n) (if needed for many evaluations)
    
    For our implementation, linear search is sufficient.
    
    Boundary Cases:
    --------------
    - If x < x₀: Use first spline (extrapolation, unreliable)
    - If x > xₙ: Use last spline (extrapolation, unreliable)
    - If x = xᵢ: Use either adjacent spline (continuous)
    
    Parameters:
    ----------
    splines : list of dict
        Spline coefficient dictionaries from natural_cubic_spline
    x : float
        Point at which to evaluate the spline
    
    Returns:
    -------
    float
        Value of the spline S(x)
    
    Examples:
    --------
    >>> splines = natural_cubic_spline([-1, 0, 1], [1, 0, 1])
    >>> evaluate_spline(splines, 0.5)
    0.3125
    
    Notes:
    -----
    - Returns extrapolated value if x outside data range
    - Continuous at all knot points
    - C² smooth everywhere except possibly at boundaries
    """
    for spline in splines:
        if spline['x_left'] <= x <= spline['x_right']:
            dx = x - spline['x_left']
            return spline['a'] + dx * (spline['b'] + dx * (spline['c'] + dx * spline['d']))
    
    if x < splines[0]['x_left']:
        dx = x - splines[0]['x_left']
        return splines[0]['a'] + dx * (splines[0]['b'] + dx * (splines[0]['c'] + dx * splines[0]['d']))
    else:
        dx = x - splines[-1]['x_left']
        return splines[-1]['a'] + dx * (splines[-1]['b'] + dx * (splines[-1]['c'] + dx * splines[-1]['d']))


def main():
    """
    Main function: Demonstrate natural cubic spline interpolation.
    
    Uses concise output as specified:
    - Clear header
    - Spline coefficients for each segment
    - Evaluation at x = 0.5
    """
    print("=" * 60)
    print("Lecture 09 - Natural Cubic Spline")
    print("=" * 60)
    print()
    
    x_points = [-1, 0, 1]
    y_points = [1, 0, 1]
    
    print("Input Points:")
    for i in range(len(x_points)):
        print(f"  ({x_points[i]}, {y_points[i]})")
    print()
    
    splines = natural_cubic_spline(x_points, y_points)
    
    print("Spline Coefficients:")
    print("-" * 60)
    for i, spline in enumerate(splines):
        print(f"Segment {i}: x ∈ [{spline['x_left']}, {spline['x_right']}]")
        print(f"  a = {spline['a']:.10f}")
        print(f"  b = {spline['b']:.10f}")
        print(f"  c = {spline['c']:.10f}")
        print(f"  d = {spline['d']:.10f}")
        print()
    
    x_eval = 0.5
    result = evaluate_spline(splines, x_eval)
    
    print("-" * 60)
    print(f"Final Result: S({x_eval}) = {result:.10f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
