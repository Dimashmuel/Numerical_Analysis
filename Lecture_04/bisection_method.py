"""
Lecture 04 - Exercise 1: Bisection Method with Pre-calculated Iterations

This module implements the Bisection Method, one of the simplest and most robust
root-finding algorithms. Unlike Newton-Raphson, the Bisection Method is guaranteed
to converge (given proper initial conditions) but has slower linear convergence.

Mathematical Context:
--------------------
The Bisection Method is based on the Intermediate Value Theorem (IVT):
If f is continuous on [a, b] and f(a) and f(b) have opposite signs, then there
exists at least one root c ∈ (a, b) such that f(c) = 0.

The Algorithm:
-------------
Starting with an interval [a, b] where f(a) and f(b) have opposite signs:
1. Compute midpoint: m = (a + b) / 2
2. Evaluate f(m)
3. Determine which half contains the root:
   - If f(a) × f(m) < 0: root in [a, m], set b = m
   - Else: root in [m, b], set a = m
4. Repeat until interval is sufficiently small

Convergence Guarantee:
---------------------
The Bisection Method ALWAYS converges (assuming continuity and sign change):
- Each iteration halves the interval
- Error is bounded by interval width
- No dependency on derivative or initial guess quality

This is a major advantage over Newton-Raphson, which:
- May diverge for poor initial guesses
- Requires derivative calculation
- May fail at critical points

Error Analysis:
--------------
After k iterations, the error (distance to root) is bounded by:
    |error| ≤ (b - a) / 2^k

where [a, b] is the initial interval.

To achieve error < tolerance, we need:
    (b - a) / 2^k < tolerance
    2^k > (b - a) / tolerance
    k > log₂((b - a) / tolerance)
    k > (ln(b - a) - ln(tolerance)) / ln(2)

This formula allows us to calculate the EXACT number of iterations needed
BEFORE starting the algorithm - a unique feature of the Bisection Method.

Linear Convergence:
------------------
The Bisection Method has LINEAR convergence with rate 1/2:
    e_{k+1} = e_k / 2

This means the error is multiplied by 1/2 each iteration.

Compare to Newton-Raphson (quadratic convergence):
    e_{k+1} ≈ C × e_k²

Comparison:
----------
Iteration for tolerance 10^(-6):

Bisection (linear):
- Iteration 1: error ≈ 1.0
- Iteration 10: error ≈ 10^(-3)
- Iteration 20: error ≈ 10^(-6)

Newton-Raphson (quadratic):
- Iteration 1: error ≈ 0.1
- Iteration 2: error ≈ 0.01
- Iteration 4: error ≈ 0.0001
- Iteration 6: error ≈ 10^(-8)

Bisection is SLOWER but GUARANTEED to work.

When to Use Bisection:
---------------------
1. Derivative difficult or expensive to compute
2. Function has discontinuities or sharp turns
3. Guaranteed convergence required (safety-critical applications)
4. Initial guess quality uncertain
5. Simple, robust solution preferred over speed

When to Use Newton-Raphson:
---------------------------
1. Derivative readily available
2. Speed critical (fewer iterations needed)
3. Good initial guess available
4. Function well-behaved (smooth, continuous)

Hybrid Approaches:
-----------------
Many practical implementations use:
1. Bisection initially to get close to root
2. Switch to Newton-Raphson for final rapid convergence
This combines robustness (bisection) with speed (Newton-Raphson).

Mathematical Proof of Convergence:
----------------------------------
Theorem: If f is continuous on [a, b] and f(a) × f(b) < 0, then the Bisection
Method converges to a root r ∈ (a, b).

Proof:
1. By IVT, root r exists in [a, b]
2. Each iteration maintains f(a_k) × f(b_k) < 0 (root bracketed)
3. Interval width: (b_k - a_k) = (b_0 - a_0) / 2^k → 0 as k → ∞
4. Both a_k and b_k converge to r
5. By continuity: f(r) = lim f(m_k) = 0

This proof shows the method MUST converge (no failure modes like Newton-Raphson).
"""

import sys
import os
import math
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'Lecture_01'))
from machine_epsilon import calculate_machine_epsilon


def calculate_required_iterations(a, b, tolerance):
    """
    Calculate the minimum number of iterations required for the Bisection Method
    to achieve the desired tolerance.
    
    This is a unique feature of the Bisection Method - we can determine EXACTLY
    how many iterations are needed BEFORE starting the algorithm.
    
    Mathematical Derivation:
    -----------------------
    After k iterations, the interval width is:
        width_k = (b - a) / 2^k
    
    The maximum error (distance from midpoint to root) is:
        error_k = width_k / 2 = (b - a) / 2^(k+1)
    
    To achieve error < tolerance:
        (b - a) / 2^(k+1) < tolerance
        2^(k+1) > (b - a) / tolerance
        k + 1 > log₂((b - a) / tolerance)
        k > log₂((b - a) / tolerance) - 1
    
    Using change of base formula: log₂(x) = ln(x) / ln(2)
        k > [ln(b - a) - ln(tolerance)] / ln(2) - 1
    
    For simplicity, we often use:
        k > [ln(b - a) - ln(tolerance)] / ln(2)
    
    This gives a conservative estimate (possibly one extra iteration).
    
    Example:
    -------
    Initial interval: [1, 3], so width = 2
    Tolerance: 10^(-6)
    
    k > ln(2) / ln(2) - ln(10^(-6)) / ln(2)
    k > 1 - (-13.816) / 0.693
    k > 1 + 19.93
    k ≈ 21 iterations needed
    
    Verification:
    After 21 iterations: 2 / 2^21 ≈ 9.5 × 10^(-7) < 10^(-6) ✓
    
    Parameters:
    ----------
    a : float
        Left endpoint of initial interval
    b : float
        Right endpoint of initial interval
    tolerance : float
        Desired error tolerance
    
    Returns:
    -------
    int
        Minimum number of iterations required
        This is the smallest integer k satisfying the inequality above
    
    Computational Complexity:
    ------------------------
    Time: O(1) - Just a few arithmetic operations and logarithms
    Space: O(1) - No data structures needed
    
    Notes:
    -----
    - This formula is derived from the geometric convergence rate of bisection
    - The result is independent of the function being solved
    - Only depends on: initial interval width and desired tolerance
    - This predictability is a major advantage for real-time systems
    
    Examples:
    --------
    >>> calculate_required_iterations(0, 1, 1e-6)
    20
    >>> calculate_required_iterations(1, 3, 1e-10)
    34
    """
    interval_width = b - a
    
    numerator = math.log(interval_width) - math.log(tolerance)
    denominator = math.log(2)
    
    k_float = numerator / denominator
    
    k = math.ceil(k_float)
    
    return k


def bisection_method(f, a, b, tolerance):
    """
    Find root of equation f(x) = 0 using the Bisection Method.
    
    The Bisection Method repeatedly halves an interval [a, b] where f(a) and f(b)
    have opposite signs, narrowing down the location of the root.
    
    Algorithm Steps:
    ---------------
    1. Verify precondition: f(a) × f(b) < 0 (opposite signs)
    2. Calculate required iterations: k = calculate_required_iterations(a, b, tol)
    3. For each iteration i from 1 to k:
        a. Compute midpoint: m = (a + b) / 2
        b. Evaluate f(m)
        c. Determine which half contains root:
           - If f(a) × f(m) < 0: root in left half [a, m]
             → Update b = m (shrink right endpoint)
           - Else: root in right half [m, b]
             → Update a = m (shrink left endpoint)
    4. Return final midpoint as root approximation
    
    Interval Selection Logic:
    ------------------------
    The key decision at each step:
    
    If f(a) and f(m) have OPPOSITE signs:
        → Root is between a and m
        → Keep a, replace b with m
        → New interval: [a, m]
    
    If f(a) and f(m) have SAME sign:
        → f(m) and f(b) must have opposite signs (by IVT)
        → Root is between m and b
        → Replace a with m, keep b
        → New interval: [m, b]
    
    Example Trace:
    -------------
    f(x) = x² - 2, interval [1, 2], find √2 ≈ 1.414
    
    Iteration 1: [1.000, 2.000]
        m = 1.500, f(1.500) = 0.25 > 0
        f(1) = -1 < 0, f(1.5) > 0 → same signs at left
        Root in [1.5, 2]
    
    Iteration 2: [1.500, 2.000]
        m = 1.750, f(1.750) = 1.0625 > 0
        Root in [1.5, 1.75]
    
    Iteration 3: [1.500, 1.750]
        m = 1.375, f(1.375) = -0.109 < 0
        Root in [1.375, 1.75]
    
    Continue until interval sufficiently small...
    
    Convergence Properties:
    ----------------------
    - GUARANTEED to converge (if precondition met)
    - Linear convergence: error halves each iteration
    - Predictable iteration count (calculated beforehand)
    - No derivative needed
    - Robust to poor initial guesses (as long as sign change exists)
    
    Advantages:
    ----------
    1. Always converges (no divergence risk)
    2. Simple to implement
    3. No derivative needed
    4. Predictable performance
    5. Works for non-smooth functions
    
    Disadvantages:
    -------------
    1. Slow convergence (linear, not quadratic)
    2. Requires sign change (f(a) × f(b) < 0)
    3. Finds only one root per interval
    4. Many function evaluations needed for high precision
    
    Parameters:
    ----------
    f : callable
        Function for which to find root, f(x) = 0
        Must be continuous on [a, b]
    a : float
        Left endpoint of initial interval
    b : float
        Right endpoint of initial interval
        Must satisfy f(a) × f(b) < 0
    tolerance : float
        Desired error tolerance
        Algorithm runs until error < tolerance
    
    Returns:
    -------
    tuple: (root, iterations, history)
        root : float
            Approximate root of f(x) = 0
        iterations : int
            Number of iterations performed (matches calculated k)
        history : list of dict
            Iteration history containing:
            - 'iteration': iteration number
            - 'a': left endpoint
            - 'b': right endpoint
            - 'midpoint': midpoint m
            - 'f_mid': function value f(m)
            - 'interval_width': current interval width
    
    Raises:
    ------
    ValueError
        If f(a) and f(b) have the same sign (no root guaranteed)
    
    Computational Complexity:
    ------------------------
    Time: O(k) where k = log₂((b-a)/tol)
          Each iteration: O(1) operations + one f evaluation
    Space: O(k) for storing iteration history
    
    Typical Iterations for tolerance 10^(-n):
    - n=3: ~10 iterations
    - n=6: ~20 iterations
    - n=9: ~30 iterations
    - n=12: ~40 iterations
    
    Examples:
    --------
    >>> def f(x): return x**2 - 2
    >>> root, iters, hist = bisection_method(f, 1, 2, 1e-6)
    >>> print(f"Root: {root:.6f}, Iterations: {iters}")
    Root: 1.414214, Iterations: 20
    """
    fa = f(a)
    fb = f(b)
    
    if fa * fb >= 0:
        raise ValueError(
            f"Function must have opposite signs at endpoints.\n"
            f"f({a}) = {fa:.6e}\n"
            f"f({b}) = {fb:.6e}\n"
            f"Product f(a) × f(b) = {fa * fb:.6e} ≥ 0\n"
            f"Cannot guarantee root in interval [{a}, {b}]."
        )
    
    k = calculate_required_iterations(a, b, tolerance)
    
    history = []
    
    for iteration in range(1, k + 1):
        midpoint = (a + b) / 2.0
        f_mid = f(midpoint)
        interval_width = b - a
        
        history.append({
            'iteration': iteration,
            'a': a,
            'b': b,
            'midpoint': midpoint,
            'f_mid': f_mid,
            'interval_width': interval_width
        })
        
        fa = f(a)
        
        if fa * f_mid < 0:
            b = midpoint
        else:
            a = midpoint
    
    final_root = (a + b) / 2.0
    
    return final_root, k, history


def f(x):
    """
    Test function: f(x) = x² - 4sin(x)
    
    This function has multiple roots. We're looking for one in [1, 3].
    
    Properties:
    ----------
    - Continuous everywhere (polynomial + sine)
    - Differentiable everywhere
    - f'(x) = 2x - 4cos(x)
    
    Behavior:
    --------
    - f(1) = 1 - 4sin(1) ≈ 1 - 3.37 ≈ -2.37 < 0
    - f(3) = 9 - 4sin(3) ≈ 9 - 0.56 ≈ 8.44 > 0
    - Sign change → root exists in [1, 3] by IVT
    
    Parameters:
    ----------
    x : float
        Input value
    
    Returns:
    -------
    float
        Function value f(x)
    
    Examples:
    --------
    >>> f(0)
    0.0
    >>> f(1)
    -2.3657...
    >>> f(3)
    8.4353...
    """
    return x**2 - 4*math.sin(x)


def main():
    """
    Main execution function to demonstrate the Bisection Method.
    
    Solves f(x) = x² - 4sin(x) = 0 on interval [1, 3]
    """
    print("=" * 80)
    print("Lecture 04 - Exercise 1: Bisection Method with Pre-calculated Iterations")
    print("=" * 80)
    print()
    
    a = 1.0
    b = 3.0
    epsilon = calculate_machine_epsilon()
    
    print("Problem Setup:")
    print("-" * 80)
    print("Function: f(x) = x² - 4sin(x)")
    print(f"Interval: [{a}, {b}]")
    print(f"Tolerance: ε = {epsilon:.2e} (machine epsilon)")
    print()
    
    print("Step 1: Verify Sign Change (Intermediate Value Theorem)")
    print("-" * 80)
    fa = f(a)
    fb = f(b)
    print(f"f({a}) = {fa:.10f}")
    print(f"f({b}) = {fb:.10f}")
    print(f"f(a) × f(b) = {fa * fb:.10f}")
    print()
    
    if fa * fb < 0:
        print("✓ Sign change detected: f(a) and f(b) have opposite signs")
        print("  → By Intermediate Value Theorem, root exists in [1, 3]")
    else:
        print("✗ No sign change: Cannot guarantee root in interval")
        return
    print()
    
    k = calculate_required_iterations(a, b, epsilon)
    
    print("Step 2: Calculate Required Iterations")
    print("-" * 80)
    print("Error formula: error_k ≤ (b - a) / 2^k")
    print()
    print("For error < tolerance:")
    print("  (b - a) / 2^k < tolerance")
    print("  2^k > (b - a) / tolerance")
    print("  k > log₂((b - a) / tolerance)")
    print("  k > [ln(b - a) - ln(tolerance)] / ln(2)")
    print()
    print(f"Calculation:")
    print(f"  Interval width: b - a = {b - a}")
    print(f"  Tolerance: {epsilon:.2e}")
    print(f"  ln({b - a}) = {math.log(b - a):.6f}")
    print(f"  ln({epsilon:.2e}) = {math.log(epsilon):.6f}")
    print(f"  ln(2) = {math.log(2):.6f}")
    print(f"  k > ({math.log(b - a):.6f} - {math.log(epsilon):.6f}) / {math.log(2):.6f}")
    print(f"  k > {(math.log(b - a) - math.log(epsilon)) / math.log(2):.6f}")
    print()
    print(f"✓ Minimum iterations required: k = {k}")
    print()
    
    print("Step 3: Run Bisection Method")
    print("-" * 80)
    
    root, iterations, history = bisection_method(f, a, b, epsilon)
    
    print(f"{'Iter':<6} {'a':<15} {'b':<15} {'Midpoint':<15} {'f(m)':<15} {'Width':<15}")
    print("-" * 80)
    
    for i, record in enumerate(history[:10]):
        print(f"{record['iteration']:<6} "
              f"{record['a']:<15.10f} "
              f"{record['b']:<15.10f} "
              f"{record['midpoint']:<15.10f} "
              f"{record['f_mid']:<15.6e} "
              f"{record['interval_width']:<15.6e}")
    
    if len(history) > 10:
        print(f"... ({len(history) - 10} more iterations)")
        print()
        for record in history[-3:]:
            print(f"{record['iteration']:<6} "
                  f"{record['a']:<15.10f} "
                  f"{record['b']:<15.10f} "
                  f"{record['midpoint']:<15.10f} "
                  f"{record['f_mid']:<15.6e} "
                  f"{record['interval_width']:<15.6e}")
    
    print()
    print(f"✓ Completed {iterations} iterations (as calculated)")
    print()
    
    print("Final Result:")
    print("-" * 80)
    print(f"Approximate root: x = {root:.15f}")
    print(f"Function value: f(x) = {f(root):.6e}")
    print(f"Final interval width: {history[-1]['interval_width']:.6e}")
    print()
    
    print("Verification:")
    print("-" * 80)
    f_root = abs(f(root))
    if f_root < 1e-10:
        print(f"✓ Excellent: |f(root)| = {f_root:.2e} (very close to zero)")
    elif f_root < 1e-6:
        print(f"✓ Good: |f(root)| = {f_root:.2e} (acceptably close to zero)")
    else:
        print(f"⚠ Warning: |f(root)| = {f_root:.2e} (relatively large)")
    print()
    
    print("Convergence Analysis:")
    print("-" * 80)
    print("Linear convergence: error halves each iteration")
    print("Interval width progression:")
    sample_iters = [1, 5, 10, 15, 20, len(history)]
    for i in sample_iters:
        if i <= len(history):
            print(f"  Iteration {history[i-1]['iteration']:2d}: width = {history[i-1]['interval_width']:.6e}")
    print()
    
    print("Bisection vs Newton-Raphson Comparison:")
    print("-" * 80)
    print("Bisection Method:")
    print("  • Convergence: LINEAR (error × 1/2 per iteration)")
    print("  • Iterations: ~50 for machine precision")
    print("  • Advantages: ALWAYS converges, no derivative needed")
    print("  • Disadvantages: Slow, requires sign change")
    print()
    print("Newton-Raphson Method:")
    print("  • Convergence: QUADRATIC (error² per iteration)")
    print("  • Iterations: ~5-10 for machine precision")
    print("  • Advantages: VERY fast near root")
    print("  • Disadvantages: May diverge, needs derivative, initial guess critical")
    print()
    
    print("Key Insights:")
    print("-" * 80)
    print("• Bisection guarantees convergence (given sign change)")
    print("• Iteration count calculated BEFORE starting (unique feature)")
    print("• Linear convergence: predictable but slow")
    print("• No derivative needed: simpler than Newton-Raphson")
    print("• Trade-off: Robustness vs Speed")
    print("• Practical: Use bisection initially, switch to Newton-Raphson near root")
    print()
    
    print("=" * 80)
    print(f"✓ Successfully found root x = {root:.10f} in {iterations} iterations")
    print("=" * 80)


if __name__ == "__main__":
    main()
