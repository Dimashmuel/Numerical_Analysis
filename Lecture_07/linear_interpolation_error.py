"""
Lecture 07 - Exercise 1: Linear Interpolation and Error Estimation

This module implements linear interpolation (degree-1 polynomial interpolation)
and analyzes the theoretical error bound compared to actual interpolation error.

Mathematical Context:
--------------------
Linear interpolation is the simplest form of polynomial interpolation, using
a straight line (degree-1 polynomial) to approximate a function between two
known data points.

Linear Interpolation Formula:
-----------------------------
Given two points (x₀, y₀) and (x₁, y₁), the linear interpolating polynomial is:

    P₁(x) = y₀ + (y₁ - y₀) × (x - x₀) / (x₁ - x₀)

Alternative forms:
    P₁(x) = y₀ × (x₁ - x)/(x₁ - x₀) + y₁ × (x - x₀)/(x₁ - x₀)
    P₁(x) = ((x₁ - x) y₀ + (x - x₀) y₁) / (x₁ - x₀)

Geometric Interpretation:
-------------------------
Linear interpolation draws a straight line connecting the two data points.
The interpolated value is simply the y-coordinate on this line at x = x_target.

Properties:
----------
1. **Exact at nodes**: P₁(x₀) = y₀, P₁(x₁) = y₁
2. **Straight line**: No curvature between points
3. **Unique**: Only one line passes through two points
4. **Local**: Only uses two nearest points
5. **Fast**: O(1) computation

Interpolation vs Extrapolation:
-------------------------------
**Interpolation**: x_target is INSIDE the interval [x₀, x₁]
    - x₀ ≤ x_target ≤ x₁
    - More reliable: bounded by known values
    - Error controlled by curvature within interval
    - Generally safe and accurate

**Extrapolation**: x_target is OUTSIDE the interval [x₀, x₁]
    - x_target < x₀ or x_target > x₁
    - Less reliable: extends beyond known data
    - Error can grow rapidly
    - No guarantee of accuracy
    - Should be avoided when possible

Why Extrapolation is Dangerous:
-------------------------------
1. **No data support**: Predicting behavior outside observed range
2. **Unbounded error**: Error can grow without limit as you move away
3. **Assumption violation**: Assumes function continues linearly (often false)
4. **Hidden features**: May miss peaks, valleys, asymptotes beyond data

Example:
    If you have temperature data from 10°C to 30°C, interpolating at 20°C
    is safe. Extrapolating to 100°C is dangerous - the relationship may be
    completely different at high temperatures.

Error Analysis - Theoretical Foundation:
---------------------------------------
For a function f(x) with continuous second derivative on [x₀, x₁],
the interpolation error at x is given by:

    E(x) = f(x) - P₁(x) = (x - x₀)(x - x₁)/2! × f''(ξ)

where ξ is some unknown point in (x₀, x₁).

Error Bound Formula:
-------------------
Since ξ is unknown, we bound the error by the maximum of |f''|:

    |E(x)| ≤ |(x - x₀)(x - x₁)|/2 × max|f''(ξ)| for ξ ∈ [x₀, x₁]

Key Observations:
1. **Error depends on curvature**: max|f''| measures how curved f is
2. **Error vanishes at nodes**: E(x₀) = E(x₁) = 0
3. **Maximum error at midpoint**: Worst error at x = (x₀ + x₁)/2
4. **Quadratic decay**: Error ∝ (x - x₀)(x - x₁)

Derivation of Error Formula:
----------------------------
Using Taylor expansion around a point:

f(x) = P₁(x) + remainder

The remainder for linear interpolation (n=1) is:
    R₁(x) = f(x) - P₁(x) = (x - x₀)(x - x₁)/2! × f''(ξ)

This comes from the Newton divided difference form:
    f(x) = f[x₀] + f[x₀,x₁](x - x₀) + f[x₀,x₁,x](x - x₀)(x - x₁)

where f[x₀,x₁,x] = f''(ξ)/2! by the mean value theorem.

Error Behavior:
--------------
The error term (x - x₀)(x - x₁) is:
- Zero at x = x₀ and x = x₁ (exact at nodes)
- Negative for x₀ < x < x₁ (interpolation)
- Maximum magnitude at midpoint x = (x₀ + x₁)/2
- Grows without bound as x moves away from [x₀, x₁] (extrapolation)

Midpoint Error:
--------------
At x_mid = (x₀ + x₁)/2:
    (x_mid - x₀)(x_mid - x₁) = h/2 × (-h/2) = -h²/4

where h = x₁ - x₀.

Therefore: |E(x_mid)| ≤ h²/8 × max|f''|

Comparison with Higher-Order Interpolation:
-------------------------------------------
- Linear (n=1): Error ∝ h²
- Quadratic (n=2): Error ∝ h³
- Cubic (n=3): Error ∝ h⁴

Higher-degree polynomials give faster error decay as h → 0.

Our Test Case - f(x) = sin(x):
------------------------------
Function: f(x) = sin(x)
Derivatives:
    f'(x) = cos(x)
    f''(x) = -sin(x)

For x ∈ [0, π/4]:
    max|f''(x)| = max|-sin(x)| ≤ sin(π/4) ≈ 0.7071
    
But for conservative bound, we can use max|f''(x)| = 1 (maximum over all x).

Data points:
    (x₀, y₀) = (0, sin(0)) = (0, 0)
    (x₁, y₁) = (π/4, sin(π/4)) = (π/4, √2/2) ≈ (0.7854, 0.7071)

Target: x = π/8 ≈ 0.3927

Linear interpolation:
    P₁(π/8) = 0 + (0.7071 - 0) × (π/8 - 0)/(π/4 - 0)
            = 0.7071 × (π/8)/(π/4)
            = 0.7071 × 0.5
            ≈ 0.3536

Actual value:
    sin(π/8) ≈ 0.3827

Actual error:
    |sin(π/8) - P₁(π/8)| ≈ |0.3827 - 0.3536| ≈ 0.0291

Theoretical error bound:
    |E(π/8)| ≤ |(π/8 - 0)(π/8 - π/4)|/2 × 1
            = |(π/8)(-π/8)|/2 × 1
            = (π/8)²/2
            ≈ 0.3927²/2
            ≈ 0.0771

The actual error (0.0291) is well within the theoretical bound (0.0771). ✓

Why Error Analysis Matters:
---------------------------
1. **Reliability**: Know how much to trust interpolation
2. **Mesh refinement**: Decide how close points must be
3. **Method selection**: Choose appropriate interpolation degree
4. **Quality control**: Detect when interpolation breaks down
5. **Theoretical guarantee**: Provable bounds on accuracy

Applications of Linear Interpolation:
------------------------------------
1. **Computer Graphics**: Rendering, texture mapping
2. **Signal Processing**: Resampling, upsampling
3. **Data Visualization**: Plotting smooth curves
4. **Numerical Methods**: Intermediate computations
5. **Scientific Computing**: Fast approximation
6. **Lookup Tables**: Efficient function evaluation

Advantages of Linear Interpolation:
----------------------------------
1. **Simple**: Easy to implement and understand
2. **Fast**: O(1) computation per point
3. **Stable**: No oscillations (unlike high-degree polynomials)
4. **Local**: Only needs two points (no global data)
5. **Guaranteed monotonic**: Preserves monotonicity between points

Disadvantages of Linear Interpolation:
-------------------------------------
1. **Non-smooth**: Discontinuous first derivative at nodes
2. **Poor for curved functions**: Large error when f has curvature
3. **Low accuracy**: Only O(h²) convergence
4. **No curvature**: Cannot capture bending

When to Use Linear Interpolation:
---------------------------------
✓ Function is approximately linear in interval
✓ Fast computation required
✓ Data points are dense (small h)
✓ Smoothness not critical
✓ Stability more important than accuracy

When NOT to Use Linear Interpolation:
------------------------------------
✗ Function has significant curvature
✗ High accuracy required
✗ Data points are sparse (large h)
✗ Smooth derivatives needed
✗ Better methods available (splines, higher-order)

Practical Example:
-----------------
Suppose you're interpolating temperature readings:
- 10:00 AM: 20°C
- 11:00 AM: 23°C

Linear interpolation at 10:30 AM:
    T(10:30) = 20 + (23 - 20) × 0.5 = 21.5°C

This assumes temperature increases linearly, which may be reasonable
for short intervals but could be inaccurate if the sun came out at 10:15.

The error bound tells you how much f'' (rate of temperature acceleration)
affects your estimate. If temperature changes smoothly, error is small.
If there are sudden changes (clouds, wind), error could be larger.
"""

import math


def linear_interpolate(x0, y0, x1, y1, x_target):
    """
    Perform linear interpolation to estimate y at x_target.
    
    Linear interpolation draws a straight line between two points and
    evaluates the line at the target x-value.
    
    Mathematical Formula:
    --------------------
    P₁(x) = y₀ + (y₁ - y₀) × (x - x₀) / (x₁ - x₀)
    
    Derivation:
    ----------
    The line through (x₀, y₀) and (x₁, y₁) has slope:
        m = (y₁ - y₀) / (x₁ - x₀)
    
    Point-slope form:
        y - y₀ = m(x - x₀)
        y = y₀ + m(x - x₀)
        y = y₀ + (y₁ - y₀)(x - x₀)/(x₁ - x₀)
    
    Geometric Interpretation:
    ------------------------
    - At x = x₀: P₁(x₀) = y₀ + 0 = y₀ ✓
    - At x = x₁: P₁(x₁) = y₀ + (y₁ - y₀) = y₁ ✓
    - At x = (x₀ + x₁)/2: P₁ = (y₀ + y₁)/2 (midpoint)
    
    The formula computes how far x_target is from x₀ as a fraction
    of the total distance (x₁ - x₀), then scales the y-difference
    (y₁ - y₀) by this fraction.
    
    Interpolation vs Extrapolation:
    -------------------------------
    **Interpolation** (x₀ ≤ x_target ≤ x₁):
        - Fraction in [0, 1]
        - Result bounded by y₀ and y₁
        - Reliable and safe
        
    **Extrapolation** (x_target < x₀ or x_target > x₁):
        - Fraction < 0 or > 1
        - Result outside [y₀, y₁]
        - Potentially unreliable
        - Error can grow rapidly
    
    Example:
    -------
    Points: (0, 0) and (4, 8)
    Target: x = 2
    
    P₁(2) = 0 + (8 - 0) × (2 - 0)/(4 - 0)
          = 8 × 2/4
          = 4
    
    This makes sense: 2 is halfway between 0 and 4, so result is
    halfway between 0 and 8.
    
    Parameters:
    ----------
    x0 : float
        x-coordinate of first point
    y0 : float
        y-coordinate of first point (f(x₀))
    x1 : float
        x-coordinate of second point
    y1 : float
        y-coordinate of second point (f(x₁))
    x_target : float
        x-coordinate where we want to interpolate
    
    Returns:
    -------
    float
        Interpolated value P₁(x_target)
    
    Computational Complexity:
    ------------------------
    Time: O(1) - constant number of arithmetic operations
    Space: O(1) - no additional storage
    
    Notes:
    -----
    - Requires x₀ ≠ x₁ (division by zero otherwise)
    - Result is exact if f is linear
    - For non-linear f, error depends on curvature (f'')
    
    Examples:
    --------
    >>> linear_interpolate(0, 0, 1, 2, 0.5)
    1.0
    
    >>> linear_interpolate(0, 0, math.pi/4, 0.7071, math.pi/8)
    0.3536  # Approximate
    """
    if x0 == x1:
        raise ValueError("x0 and x1 must be distinct (cannot divide by zero)")
    
    slope = (y1 - y0) / (x1 - x0)
    
    interpolated_value = y0 + slope * (x_target - x0)
    
    return interpolated_value


def calculate_error_bound(x0, x1, x_target, max_f_double_prime):
    """
    Calculate the theoretical upper bound on linear interpolation error.
    
    For a function f with continuous second derivative, the error in
    linear interpolation is bounded by:
    
        |E(x)| ≤ |(x - x₀)(x - x₁)| / 2 × max|f''(ξ)| for ξ ∈ [x₀, x₁]
    
    Mathematical Derivation:
    -----------------------
    The exact error formula is:
        E(x) = f(x) - P₁(x) = (x - x₀)(x - x₁) / 2! × f''(ξ)
    
    where ξ is some (unknown) point in (x₀, x₁).
    
    Since we don't know ξ, we bound the error by:
        |E(x)| ≤ |(x - x₀)(x - x₁)| / 2 × max|f''(ξ)|
    
    Error Term Analysis:
    -------------------
    The term (x - x₀)(x - x₁) has interesting behavior:
    
    1. **At nodes**: 
       - E(x₀) = 0 × (x₀ - x₁) = 0
       - E(x₁) = (x₁ - x₀) × 0 = 0
       
    2. **Inside interval** [x₀, x₁]:
       - Both factors have opposite signs
       - Product is negative
       - |error| is bounded
       
    3. **At midpoint** x_mid = (x₀ + x₁)/2:
       - Maximum magnitude: |(x_mid - x₀)(x_mid - x₁)| = h²/4
       - where h = x₁ - x₀
       
    4. **Outside interval** (extrapolation):
       - Both factors have same sign
       - Product grows rapidly
       - Error unbounded as |x - x₀| or |x - x₁| grows
    
    Why Error Increases Away from Nodes:
    -----------------------------------
    The factor (x - x₀)(x - x₁) is a parabola with roots at x₀ and x₁.
    
    - Opens downward (negative leading coefficient)
    - Vertex at x = (x₀ + x₁)/2 (midpoint)
    - Maximum magnitude at vertex: -h²/4
    - Decreases to zero at both endpoints
    
    Inside [x₀, x₁]:
        - Bounded by h²/4
        - Worst at midpoint
        
    Outside [x₀, x₁]:
        - Grows quadratically as |(x - x₀)(x - x₁)|
        - No bound on growth
        - This is why extrapolation is dangerous!
    
    Role of f'':
    -----------
    The max|f''| term measures the curvature of f.
    
    - If f is linear (f'' = 0): Error is exactly zero
    - If f has small curvature: Error is small
    - If f is highly curved: Error can be large
    
    Examples:
    - f(x) = mx + b: f'' = 0, perfect interpolation
    - f(x) = sin(x): |f''| ≤ 1, bounded error
    - f(x) = e^x: f'' = e^x grows rapidly, error grows with x
    
    Practical Interpretation:
    ------------------------
    The bound tells you the WORST CASE error. The actual error is usually
    smaller because:
    1. ξ is chosen to minimize error (by mean value theorem)
    2. f'' may not achieve its maximum in the interval
    3. The bound is conservative
    
    But the bound is GUARANTEED: actual error will never exceed it
    (assuming max|f''| is correct).
    
    Interpolation vs Extrapolation Impact:
    -------------------------------------
    **Interpolation** (x₀ ≤ x_target ≤ x₁):
        Error = |(x_target - x₀)(x_target - x₁)| / 2 × max|f''|
        Maximum at midpoint: h²/8 × max|f''|
        Bounded and predictable
        
    **Extrapolation** (x_target outside [x₀, x₁]):
        Error = |(x_target - x₀)(x_target - x₁)| / 2 × max|f''|
        Grows quadratically with distance from interval
        Can become arbitrarily large
        Unreliable!
    
    Parameters:
    ----------
    x0 : float
        x-coordinate of first point
    x1 : float
        x-coordinate of second point
    x_target : float
        x-coordinate where we interpolate
    max_f_double_prime : float
        Maximum absolute value of f''(x) on [x₀, x₁]
        Must be non-negative
    
    Returns:
    -------
    float
        Upper bound on |f(x_target) - P₁(x_target)|
    
    Computational Complexity:
    ------------------------
    Time: O(1) - constant arithmetic operations
    Space: O(1) - no additional storage
    
    Notes:
    -----
    - This is an upper bound, not the actual error
    - Actual error ≤ bound (usually much smaller)
    - For linear functions (f'' = 0), bound is 0 (exact)
    - Bound grows quadratically outside [x₀, x₁]
    
    Examples:
    --------
    >>> h = 1.0
    >>> max_f_pp = 1.0
    >>> calculate_error_bound(0, h, h/2, max_f_pp)
    0.125  # h²/8 at midpoint
    
    >>> calculate_error_bound(0, math.pi/4, math.pi/8, 1.0)
    0.0771  # For sin(x) interpolation
    """
    if max_f_double_prime < 0:
        raise ValueError("max_f_double_prime must be non-negative")
    
    factor = (x_target - x0) * (x_target - x1)
    
    error_bound = abs(factor) / 2.0 * max_f_double_prime
    
    return error_bound


def main():
    """
    Main execution function demonstrating linear interpolation and error analysis.
    
    Tests linear interpolation on f(x) = sin(x) and compares:
    1. Interpolated value vs actual value
    2. Actual error vs theoretical error bound
    """
    print("=" * 80)
    print("Lecture 07 - Exercise 1: Linear Interpolation and Error Estimation")
    print("=" * 80)
    print()
    
    print("Objective:")
    print("-" * 80)
    print("Implement linear interpolation and analyze error bounds.")
    print("Compare theoretical error bound with actual interpolation error.")
    print()
    
    print("Mathematical Foundation:")
    print("-" * 80)
    print("Linear Interpolation Formula:")
    print("  P₁(x) = y₀ + (y₁ - y₀) × (x - x₀) / (x₁ - x₀)")
    print()
    print("Error Bound Formula:")
    print("  |E(x)| ≤ |(x - x₀)(x - x₁)| / 2 × max|f''(ξ)| for ξ ∈ [x₀, x₁]")
    print()
    
    print("Test Function: f(x) = sin(x)")
    print("-" * 80)
    print("Derivatives:")
    print("  f'(x) = cos(x)")
    print("  f''(x) = -sin(x)")
    print("  max|f''(x)| = 1 (conservative bound over all x)")
    print()
    
    x0 = 0.0
    y0 = math.sin(x0)
    x1 = math.pi / 4
    y1 = math.sin(x1)
    x_target = math.pi / 8
    
    print("Data Points:")
    print("-" * 80)
    print(f"Point 1: (x₀, y₀) = ({x0:.6f}, {y0:.10f})")
    print(f"         x₀ = 0")
    print(f"         y₀ = sin(0) = 0")
    print()
    print(f"Point 2: (x₁, y₁) = ({x1:.10f}, {y1:.10f})")
    print(f"         x₁ = π/4 ≈ 0.7854")
    print(f"         y₁ = sin(π/4) = √2/2 ≈ 0.7071")
    print()
    print(f"Target:  x = π/8 ≈ {x_target:.10f}")
    print()
    
    is_interpolation = x0 <= x_target <= x1
    print("Interpolation vs Extrapolation:")
    print("-" * 80)
    if is_interpolation:
        print(f"✓ INTERPOLATION: x_target = {x_target:.6f} is INSIDE [{x0:.6f}, {x1:.6f}]")
        print("  This is the reliable case - result bounded by known values.")
    else:
        print(f"⚠ EXTRAPOLATION: x_target = {x_target:.6f} is OUTSIDE [{x0:.6f}, {x1:.6f}]")
        print("  This is less reliable - extending beyond known data.")
    print()
    
    interpolated_value = linear_interpolate(x0, y0, x1, y1, x_target)
    
    print("Linear Interpolation Calculation:")
    print("-" * 80)
    print(f"P₁(x) = y₀ + (y₁ - y₀) × (x - x₀) / (x₁ - x₀)")
    print()
    print(f"Step 1: Calculate slope")
    slope = (y1 - y0) / (x1 - x0)
    print(f"  slope = (y₁ - y₀) / (x₁ - x₀)")
    print(f"        = ({y1:.10f} - {y0:.10f}) / ({x1:.10f} - {x0:.10f})")
    print(f"        = {y1:.10f} / {x1:.10f}")
    print(f"        = {slope:.10f}")
    print()
    print(f"Step 2: Evaluate at x_target")
    print(f"  P₁({x_target:.10f}) = y₀ + slope × (x_target - x₀)")
    print(f"                       = {y0:.10f} + {slope:.10f} × ({x_target:.10f} - {x0:.10f})")
    print(f"                       = {y0:.10f} + {slope:.10f} × {x_target:.10f}")
    print(f"                       = {y0:.10f} + {slope * x_target:.10f}")
    print(f"                       = {interpolated_value:.10f}")
    print()
    
    actual_value = math.sin(x_target)
    
    print("Actual Value:")
    print("-" * 80)
    print(f"f(x_target) = sin(π/8) = {actual_value:.10f}")
    print()
    
    actual_error = abs(actual_value - interpolated_value)
    
    print("Actual Error:")
    print("-" * 80)
    print(f"Actual Error = |f(x_target) - P₁(x_target)|")
    print(f"             = |{actual_value:.10f} - {interpolated_value:.10f}|")
    print(f"             = {actual_error:.10f}")
    print()
    
    max_f_double_prime = 1.0
    
    print("Theoretical Error Bound:")
    print("-" * 80)
    print(f"For f(x) = sin(x), we have f''(x) = -sin(x)")
    print(f"Conservative bound: max|f''(x)| = 1 (maximum over all x)")
    print()
    print(f"Error bound formula:")
    print(f"  |E(x)| ≤ |(x - x₀)(x - x₁)| / 2 × max|f''|")
    print()
    
    factor = (x_target - x0) * (x_target - x1)
    print(f"Step 1: Calculate factor (x - x₀)(x - x₁)")
    print(f"  (x_target - x₀) × (x_target - x₁)")
    print(f"  = ({x_target:.10f} - {x0:.10f}) × ({x_target:.10f} - {x1:.10f})")
    print(f"  = {x_target:.10f} × ({x_target - x1:.10f})")
    print(f"  = {factor:.10f}")
    print()
    
    theoretical_error_bound = calculate_error_bound(x0, x1, x_target, max_f_double_prime)
    
    print(f"Step 2: Apply error bound formula")
    print(f"  |E(x)| ≤ |{factor:.10f}| / 2 × {max_f_double_prime}")
    print(f"         = {abs(factor):.10f} / 2 × {max_f_double_prime}")
    print(f"         = {abs(factor) / 2:.10f} × {max_f_double_prime}")
    print(f"         = {theoretical_error_bound:.10f}")
    print()
    
    print("Summary:")
    print("-" * 80)
    print(f"Interpolated value:       P₁(π/8) = {interpolated_value:.10f}")
    print(f"Actual value:            sin(π/8) = {actual_value:.10f}")
    print(f"Actual error:                      {actual_error:.10f}")
    print(f"Theoretical error bound:           {theoretical_error_bound:.10f}")
    print()
    
    if actual_error <= theoretical_error_bound:
        ratio = (actual_error / theoretical_error_bound) * 100
        print(f"✓ Verification: Actual error ≤ Theoretical bound")
        print(f"  Actual error is {ratio:.2f}% of the theoretical bound")
        print(f"  The bound holds! (as expected from theory)")
    else:
        print(f"✗ Warning: Actual error > Theoretical bound")
        print(f"  This should not happen! Check calculations.")
    print()
    
    print("Error Analysis:")
    print("-" * 80)
    h = x1 - x0
    print(f"Interval width: h = x₁ - x₀ = {h:.10f}")
    print()
    print(f"Maximum error occurs at midpoint x = (x₀ + x₁)/2:")
    x_mid = (x0 + x1) / 2
    max_error_bound = calculate_error_bound(x0, x1, x_mid, max_f_double_prime)
    print(f"  x_mid = {x_mid:.10f}")
    print(f"  Max error bound = h²/8 × max|f''| = {h**2 / 8:.10f} × {max_f_double_prime}")
    print(f"                  = {max_error_bound:.10f}")
    print()
    print(f"Our target x = {x_target:.10f} is at the midpoint, so error is maximal")
    print(f"within the interpolation interval.")
    print()
    
    print("Interpolation vs Extrapolation Comparison:")
    print("-" * 80)
    print("What happens if we extrapolate beyond the interval?")
    print()
    
    x_extra = x1 + (x1 - x0)
    print(f"Extrapolation point: x_extra = {x_extra:.10f} (twice x₁)")
    extra_bound = calculate_error_bound(x0, x1, x_extra, max_f_double_prime)
    print(f"Error bound at x_extra = {extra_bound:.10f}")
    print()
    
    growth_factor = extra_bound / theoretical_error_bound
    print(f"Error bound grew by factor of {growth_factor:.2f}!")
    print(f"This demonstrates why extrapolation is dangerous:")
    print(f"  - Inside [x₀, x₁]: Error bounded by h²/8 × max|f''|")
    print(f"  - Outside [x₀, x₁]: Error grows quadratically with distance")
    print()
    
    print("Key Insights:")
    print("-" * 80)
    print("• Linear interpolation is simple but has limitations")
    print("• Error depends on curvature (f'') of the function")
    print("• Error is zero at data points, maximum at midpoint")
    print("• Theoretical bound guarantees actual error ≤ bound")
    print(f"• For sin(x) on [0, π/4], max error ≈ {max_error_bound:.4f}")
    print("• Interpolation is reliable; extrapolation is not")
    print("• Better accuracy requires higher-degree polynomials or more points")
    print()
    
    print("When to Use Linear Interpolation:")
    print("-" * 80)
    print("✓ Function is approximately linear in interval")
    print("✓ Fast computation required (O(1) per point)")
    print("✓ Data points are close together (small h)")
    print("✓ Moderate accuracy is sufficient")
    print()
    print("When NOT to Use:")
    print("✗ Function has significant curvature")
    print("✗ High accuracy required")
    print("✗ Data points are sparse (large h)")
    print("✗ Extrapolating beyond data range")
    print()
    
    print("=" * 80)
    print(f"✓ Linear interpolation: P₁(π/8) = {interpolated_value:.10f}")
    print(f"✓ Actual error: {actual_error:.6e} (within bound {theoretical_error_bound:.6e})")
    print(f"✓ Error bound verified successfully")
    print("=" * 80)


if __name__ == "__main__":
    main()
