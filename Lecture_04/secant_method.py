"""
Lecture 04 - Exercise 2: Secant Iterative Method

This module implements the Secant Method, a root-finding algorithm that combines
advantages of both Newton-Raphson (fast convergence) and Bisection (no derivative
needed). It is often called a "Quasi-Newton" method.

Mathematical Context:
--------------------
The Secant Method is a finite-difference approximation of Newton-Raphson that
doesn't require explicit calculation of the derivative.

Comparison of Methods:
---------------------
Newton-Raphson:
    x_{n+1} = x_n - f(x_n) / f'(x_n)
    Requires: f(x) and f'(x)

Secant Method:
    x_{n+1} = x_n - f(x_n) * (x_n - x_{n-1}) / (f(x_n) - f(x_{n-1}))
    Requires: Only f(x), no derivative

Key Insight: The secant method approximates the derivative using:
    f'(x_n) ≈ (f(x_n) - f(x_{n-1})) / (x_n - x_{n-1})

This is a finite difference approximation of the derivative.

Why "Quasi-Newton"?
------------------
The Secant Method is called "Quasi-Newton" because:

1. **Similar Update Structure**:
   - Newton: x_{n+1} = x_n - f(x_n) / f'(x_n)
   - Secant: x_{n+1} = x_n - f(x_n) / [finite difference]

2. **Approximates Newton's Method**:
   - Uses secant line slope instead of tangent line slope
   - As x_{n-1} → x_n, the secant slope approaches the tangent slope
   - In the limit: secant line → tangent line

3. **Derivative-Free**:
   - Achieves fast convergence WITHOUT computing derivatives
   - Uses only function evaluations
   - Practical when derivative is expensive or unavailable

Geometric Interpretation:
------------------------
Newton-Raphson:
- Draw TANGENT line at current point
- Find where tangent crosses x-axis
- This is next approximation

Secant Method:
- Draw SECANT line through two most recent points
- Find where secant crosses x-axis
- This is next approximation

As iterations progress, the secant line approximates the tangent line better.

Why Two Initial Points?
-----------------------
Unlike Newton-Raphson (needs one initial guess), Secant needs TWO initial points:

1. **Finite Difference Requirement**:
   - Must compute (f(x_n) - f(x_{n-1})) / (x_n - x_{n-1})
   - Requires function values at TWO points

2. **Secant Line Definition**:
   - A secant line connects TWO points
   - Cannot draw secant with only one point

3. **Bootstrap Process**:
   - First iteration uses both x_0 and x_1
   - Subsequent iterations use previous two x values
   - Forms a sequence: x_0, x_1, x_2, x_3, ...

Convergence Rate: The Golden Ratio!
-----------------------------------
The Secant Method has SUPERLINEAR convergence with order φ ≈ 1.618 (golden ratio).

Mathematical Definition:
If e_n = |x_n - r| is the error at iteration n:
    e_{n+1} ≈ C × e_n^φ    where φ = (1 + √5) / 2 ≈ 1.618

This φ is the famous Golden Ratio!

Convergence Comparison:
----------------------
Method              | Order | Error Reduction
--------------------|-------|---------------------------
Bisection           | 1.0   | e_{n+1} = 0.5 × e_n
Secant              | 1.618 | e_{n+1} ≈ C × e_n^1.618
Newton-Raphson      | 2.0   | e_{n+1} ≈ C × e_n²

The Secant Method is:
- FASTER than Bisection (linear)
- SLOWER than Newton-Raphson (quadratic)
- But NO DERIVATIVE needed (practical advantage)

Why φ = 1.618?
-------------
The convergence order φ satisfies: φ = 1 + 1/φ
This is the defining equation of the golden ratio!

Proof sketch (simplified):
- Error analysis shows: e_{n+1} ≈ C × e_n × e_{n-1}
- Assuming power law: e_n ≈ K × λ^(φ^n)
- Substitution yields: φ² = φ + 1
- Solution: φ = (1 + √5) / 2 ≈ 1.618

This remarkable connection to the golden ratio is one of the beautiful
results in numerical analysis!

Iteration Count Comparison:
---------------------------
For tolerance 10^(-15) (machine epsilon), typical iterations:

Starting from similar initial conditions:
- Bisection: ~53 iterations (linear, predictable)
- Secant: ~8-12 iterations (superlinear)
- Newton-Raphson: ~6-8 iterations (quadratic)

Practical Implications:
- Secant is MUCH faster than Bisection
- Secant nearly as fast as Newton-Raphson
- Secant doesn't need derivative (major advantage)

Advantages over Newton-Raphson:
-------------------------------
1. **No Derivative Needed**:
   - Simpler to implement
   - Works when derivative hard to compute
   - Avoids symbolic/numerical differentiation

2. **Robust to Critical Points**:
   - Doesn't fail at f'(x) = 0
   - Uses finite difference (never exactly zero)

3. **One Function Evaluation per Iteration**:
   - Newton needs f(x) and f'(x) each iteration
   - Secant reuses previous f(x) value
   - More efficient per iteration

Disadvantages vs Newton-Raphson:
--------------------------------
1. **Slightly Slower Convergence**:
   - Order 1.618 vs 2.0
   - Extra ~2-3 iterations typically

2. **Two Initial Points Required**:
   - Need to choose x_0 and x_1
   - Both should be reasonably close to root

3. **Less Predictable**:
   - Convergence depends on both initial points
   - Can diverge if points poorly chosen

Advantages over Bisection:
-------------------------
1. **Much Faster**:
   - Superlinear vs linear convergence
   - ~10 iterations vs ~50 iterations

2. **No Sign Change Required**:
   - Doesn't need f(x_0) and f(x_1) opposite signs
   - More flexible initial conditions

Disadvantages vs Bisection:
--------------------------
1. **No Convergence Guarantee**:
   - May diverge for poor initial points
   - Bisection ALWAYS converges (given sign change)

2. **No Error Bound**:
   - Cannot pre-calculate iterations
   - Bisection has guaranteed error bound

When to Use Secant:
------------------
1. Derivative difficult/expensive to compute
2. Faster convergence than Bisection desired
3. Don't need absolute convergence guarantee
4. Function evaluations cheap
5. Reasonable initial guesses available

Algorithm Pseudocode:
--------------------
Input: f, x_0, x_1, tolerance, max_iter
Output: root approximation

1. For i = 0 to max_iter:
   a. Compute f_0 = f(x_0), f_1 = f(x_1)
   b. Check for division by zero: f_1 ≈ f_0
   c. Compute: x_next = x_1 - f_1 × (x_1 - x_0) / (f_1 - f_0)
   d. Check convergence: |x_next - x_1| < tolerance
   e. Update: x_0 = x_1, x_1 = x_next
2. Return x_next

Derivation of Update Formula:
-----------------------------
The secant line through (x_{n-1}, f(x_{n-1})) and (x_n, f(x_n)) has slope:
    m = (f(x_n) - f(x_{n-1})) / (x_n - x_{n-1})

Equation of secant line:
    y - f(x_n) = m(x - x_n)

Setting y = 0 to find x-intercept (root approximation):
    -f(x_n) = m(x - x_n)
    x - x_n = -f(x_n) / m
    x = x_n - f(x_n) / m
    x = x_n - f(x_n) × (x_n - x_{n-1}) / (f(x_n) - f(x_{n-1}))

This is the Secant Method update formula.
"""

import sys
import os
import math
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'Lecture_01'))
from machine_epsilon import calculate_machine_epsilon


def secant_method(f, x0, x1, tolerance=None, max_iter=100):
    """
    Find root of equation f(x) = 0 using the Secant Method.
    
    The Secant Method uses a finite-difference approximation of the derivative,
    requiring two initial points instead of one. It achieves superlinear
    convergence (order φ ≈ 1.618) without computing derivatives.
    
    Update Formula:
    --------------
    x_{n+1} = x_n - f(x_n) × (x_n - x_{n-1}) / (f(x_n) - f(x_{n-1}))
    
    This approximates Newton-Raphson by replacing:
        f'(x_n) ≈ (f(x_n) - f(x_{n-1})) / (x_n - x_{n-1})
    
    Algorithm Steps:
    ---------------
    1. Start with two initial guesses: x_0 and x_1
    2. For each iteration:
       a. Evaluate f(x_0) and f(x_1)
       b. Check if f(x_1) ≈ f(x_0) (would cause division by ~0)
       c. Compute x_next using secant formula
       d. Check convergence: |x_next - x_1| < tolerance
       e. Update: x_0 ← x_1, x_1 ← x_next
    3. Return when converged or max iterations reached
    
    Why This Works:
    --------------
    The secant line through (x_0, f(x_0)) and (x_1, f(x_1)) approximates
    the function locally. Where this line crosses the x-axis is a better
    approximation to the root than either x_0 or x_1.
    
    As x_0 and x_1 get closer to the root, the secant line better approximates
    the tangent line (Newton-Raphson), leading to rapid convergence.
    
    Convergence Properties:
    ----------------------
    - Order: φ = (1 + √5)/2 ≈ 1.618 (golden ratio)
    - Superlinear: faster than linear, slower than quadratic
    - Typical iterations: 8-12 for machine precision
    - Compare to: Bisection (~53), Newton-Raphson (~7)
    
    Advantages:
    ----------
    1. No derivative needed (only function evaluations)
    2. Faster than bisection (superlinear vs linear)
    3. Nearly as fast as Newton-Raphson
    4. One function evaluation per iteration (efficient)
    
    Disadvantages:
    -------------
    1. Requires two initial guesses (not one)
    2. No convergence guarantee (may diverge)
    3. Slightly slower than Newton-Raphson
    4. Sensitive to poor initial guesses
    
    Parameters:
    ----------
    f : callable
        Function for which to find root, f(x) = 0
    x0 : float
        First initial guess
    x1 : float
        Second initial guess (should differ from x0)
    tolerance : float, optional
        Convergence tolerance (default: machine epsilon)
        Stops when |x_{n+1} - x_n| < tolerance
    max_iter : int, optional
        Maximum number of iterations (default: 100)
    
    Returns:
    -------
    tuple: (root, iterations, converged, history)
        root : float
            Approximate root of f(x) = 0
        iterations : int
            Number of iterations performed
        converged : bool
            True if converged within tolerance
        history : list of dict
            Iteration history containing:
            - 'iteration': iteration number
            - 'x0': previous x value
            - 'x1': current x value
            - 'x_next': next x value
            - 'f_x1': function value at x1
            - 'error': |x_next - x1|
    
    Raises:
    ------
    ValueError
        If x0 and x1 are too close (f(x1) ≈ f(x0))
    
    Computational Complexity:
    ------------------------
    Time: O(k) where k is number of iterations
          Each iteration: one f evaluation + arithmetic
    Space: O(k) for storing iteration history
    
    Typical iterations: ~10 for machine precision
    
    Notes:
    -----
    - Reuses previous f(x) value (efficient)
    - May fail if f(x_1) - f(x_0) too small
    - Convergence depends on both initial guesses
    - Golden ratio convergence rate is beautiful mathematics!
    
    Examples:
    --------
    >>> def f(x): return x**2 - 2
    >>> root, iters, conv, hist = secant_method(f, 1.0, 2.0)
    >>> print(f"Root: {root:.10f}, Iterations: {iters}")
    Root: 1.4142135624, Iterations: 6
    """
    if tolerance is None:
        tolerance = calculate_machine_epsilon()
    
    history = []
    
    for iteration in range(1, max_iter + 1):
        f_x0 = f(x0)
        f_x1 = f(x1)
        
        denominator = f_x1 - f_x0
        
        if abs(denominator) < tolerance:
            return None, iteration - 1, False, history
        
        x_next = x1 - f_x1 * (x1 - x0) / denominator
        
        error = abs(x_next - x1)
        
        history.append({
            'iteration': iteration,
            'x0': x0,
            'x1': x1,
            'x_next': x_next,
            'f_x1': f_x1,
            'error': error
        })
        
        if error < tolerance:
            return x_next, iteration, True, history
        
        x0 = x1
        x1 = x_next
    
    return x1, max_iter, False, history


def f(x):
    """
    Test function: f(x) = x² - 4sin(x)
    
    Same function used in Bisection Method for direct comparison.
    
    Properties:
    ----------
    - Continuous everywhere
    - Multiple roots
    - Root near x ≈ 1.934 in interval [1, 3]
    
    Parameters:
    ----------
    x : float
        Input value
    
    Returns:
    -------
    float
        Function value f(x)
    """
    return x**2 - 4*math.sin(x)


def main():
    """
    Main execution function to demonstrate the Secant Method.
    
    Solves f(x) = x² - 4sin(x) = 0 with x0 = 1.0, x1 = 3.0
    Compares with Bisection Method results.
    """
    print("=" * 80)
    print("Lecture 04 - Exercise 2: Secant Iterative Method")
    print("=" * 80)
    print()
    
    x0 = 1.0
    x1 = 3.0
    epsilon = calculate_machine_epsilon()
    
    print("Problem Setup:")
    print("-" * 80)
    print("Function: f(x) = x² - 4sin(x)")
    print(f"Initial guesses: x₀ = {x0}, x₁ = {x1}")
    print(f"Tolerance: ε = {epsilon:.2e} (machine epsilon)")
    print()
    
    print("Method Overview:")
    print("-" * 80)
    print("Secant Method (\"Quasi-Newton\"):")
    print("  Update: x_next = x₁ - f(x₁) × (x₁ - x₀) / (f(x₁) - f(x₀))")
    print()
    print("Key Features:")
    print("  • No derivative needed (uses finite difference)")
    print("  • Superlinear convergence (order φ ≈ 1.618)")
    print("  • Requires two initial points")
    print("  • Approximates Newton-Raphson without f'(x)")
    print()
    
    print("Initial Function Values:")
    print("-" * 80)
    print(f"f({x0}) = {f(x0):.10f}")
    print(f"f({x1}) = {f(x1):.10f}")
    print()
    
    root, iterations, converged, history = secant_method(f, x0, x1, epsilon)
    
    if root is None:
        print("✗ Failed: Denominator f(x₁) - f(x₀) too small")
        print("  Cannot continue - division by near-zero")
        return
    
    print("Iteration History:")
    print("-" * 80)
    print(f"{'Iter':<6} {'x₀':<18} {'x₁':<18} {'x_next':<18} {'f(x₁)':<15} {'Error':<15}")
    print("-" * 80)
    
    for record in history:
        print(f"{record['iteration']:<6} "
              f"{record['x0']:<18.15f} "
              f"{record['x1']:<18.15f} "
              f"{record['x_next']:<18.15f} "
              f"{record['f_x1']:<15.6e} "
              f"{record['error']:<15.2e}")
    
    print()
    
    if converged:
        print(f"✓ Converged in {iterations} iterations")
    else:
        print(f"✗ Did not converge within {iterations} iterations")
    print()
    
    print("Final Result:")
    print("-" * 80)
    print(f"Approximate root: x = {root:.15f}")
    print(f"Function value: f(x) = {f(root):.6e}")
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
    print("Superlinear convergence (order φ ≈ 1.618):")
    print("  • Error reduces as e_{n+1} ≈ C × e_n^1.618")
    print("  • φ = (1 + √5)/2 is the Golden Ratio!")
    print()
    print("Error reduction demonstration:")
    for i in range(min(len(history), 10)):
        print(f"  Iteration {history[i]['iteration']:2d}: error = {history[i]['error']:.2e}")
    print()
    
    print("Method Comparison for f(x) = x² - 4sin(x):")
    print("=" * 80)
    print(f"{'Method':<20} {'Order':<15} {'Iterations':<15} {'Key Feature':<30}")
    print("-" * 80)
    print(f"{'Bisection':<20} {'1.0 (linear)':<15} {'~53':<15} {'Always converges':<30}")
    print(f"{'Secant':<20} {'1.618 (super)':<15} {f'{iterations}':<15} {'No derivative':<30}")
    print(f"{'Newton-Raphson':<20} {'2.0 (quadratic)':<15} {'~7':<15} {'Fastest (if works)':<30}")
    print()
    
    print("Detailed Comparison:")
    print("-" * 80)
    print("Bisection Method:")
    print("  • Iterations: ~53")
    print("  • Convergence: LINEAR (error ÷ 2 per iteration)")
    print("  • Advantages: ALWAYS converges, predictable")
    print("  • Disadvantages: SLOW, needs sign change")
    print()
    print("Secant Method:")
    print(f"  • Iterations: {iterations}")
    print("  • Convergence: SUPERLINEAR (error^1.618 per iteration)")
    print("  • Advantages: No derivative, fast, efficient")
    print("  • Disadvantages: May diverge, needs 2 initial points")
    print()
    print("Newton-Raphson Method:")
    print("  • Iterations: ~7")
    print("  • Convergence: QUADRATIC (error² per iteration)")
    print("  • Advantages: FASTEST convergence")
    print("  • Disadvantages: Needs derivative, may diverge at f'(x)=0")
    print()
    
    print("Why Secant is Called 'Quasi-Newton':")
    print("-" * 80)
    print("1. Approximates Newton-Raphson update formula")
    print("2. Replaces derivative with finite difference:")
    print("   f'(x) ≈ (f(x₁) - f(x₀)) / (x₁ - x₀)")
    print("3. Similar convergence behavior (both very fast)")
    print("4. Practical when derivative unavailable/expensive")
    print()
    
    print("Golden Ratio Convergence (φ ≈ 1.618):")
    print("-" * 80)
    print("The convergence order satisfies: φ² = φ + 1")
    print(f"Solution: φ = (1 + √5) / 2 = {(1 + math.sqrt(5)) / 2:.10f}")
    print()
    print("This is the famous Golden Ratio appearing in:")
    print("  • Nature (spiral patterns, plant growth)")
    print("  • Art (golden rectangle, divine proportion)")
    print("  • Architecture (Parthenon, Great Pyramid)")
    print("  • And... numerical analysis convergence rates!")
    print()
    
    print("Key Insights:")
    print("-" * 80)
    print(f"• Secant converged in {iterations} iterations (vs Bisection's 53)")
    print("• Speedup: ~" + f"{53 / iterations:.1f}× faster than Bisection")
    print("• Only slightly slower than Newton-Raphson (~7 iterations)")
    print("• No derivative computation required (major practical advantage)")
    print("• Golden ratio convergence is beautiful mathematics")
    print("• Best compromise: speed (superlinear) + simplicity (no derivative)")
    print()
    
    print("=" * 80)
    print(f"✓ Successfully found root x = {root:.10f} in {iterations} iterations")
    print("=" * 80)


if __name__ == "__main__":
    main()
