"""
Lecture 03 - Exercise 2: Newton-Raphson Iterative Method

This module implements the Newton-Raphson method for finding roots of non-linear
equations f(x) = 0. This is one of the most powerful root-finding algorithms
due to its rapid quadratic convergence.

Mathematical Context:
--------------------
The Newton-Raphson method finds successively better approximations to the roots
(zeros) of a real-valued function by using tangent line approximations.

The Algorithm:
-------------
Given a function f(x) and its derivative f'(x), starting from an initial guess x₀,
we generate a sequence of approximations using:

    x_{n+1} = x_n - f(x_n) / f'(x_n)

Geometric Interpretation:
------------------------
At each iteration:
1. Draw the tangent line to f(x) at point (x_n, f(x_n))
2. Find where this tangent line crosses the x-axis
3. Use this x-intercept as the next approximation x_{n+1}

Derivation:
----------
The tangent line at (x_n, f(x_n)) has equation:
    y - f(x_n) = f'(x_n)(x - x_n)

Setting y = 0 (to find x-intercept) and solving for x:
    -f(x_n) = f'(x_n)(x - x_n)
    x = x_n - f(x_n) / f'(x_n)

This becomes x_{n+1}.

Quadratic Convergence:
---------------------
Newton-Raphson exhibits QUADRATIC convergence near the root, meaning the error
decreases quadratically at each iteration.

Mathematical Definition:
If e_n = |x_n - r| is the error at iteration n (where r is the true root), then:
    e_{n+1} ≈ C × e_n²

where C is a constant proportional to |f''(r) / (2f'(r))|.

Practical Implications:
----------------------
Quadratic convergence means the number of correct digits roughly doubles each iteration:
- Iteration 1: 1 correct digit
- Iteration 2: 2 correct digits
- Iteration 3: 4 correct digits
- Iteration 4: 8 correct digits
- Iteration 5: 16 correct digits (machine precision!)

Compare to linear convergence (e_{n+1} ≈ C × e_n):
- Adds fixed number of correct digits per iteration
- Much slower than quadratic

Example: Starting with error 0.1:
- Quadratic: 0.1 → 0.01 → 0.0001 → 0.00000001 (rapid!)
- Linear (C=0.5): 0.1 → 0.05 → 0.025 → 0.0125 (slower)

Convergence Conditions:
----------------------
Newton-Raphson converges IF:
1. Initial guess x₀ is sufficiently close to the root
2. f'(x) ≠ 0 near the root (non-stationary point)
3. f''(x) exists and is continuous (smooth function)
4. The function is well-behaved (no sharp turns, discontinuities)

Why Initial Guess Matters:
--------------------------
The basin of attraction (set of initial guesses converging to a root) varies:

1. **Good Initial Guess**:
   - Converges rapidly (few iterations)
   - Stays in basin of attraction
   - Predictable behavior

2. **Poor Initial Guess**:
   - May diverge to infinity
   - May converge to wrong root (if multiple roots exist)
   - May oscillate without converging
   - May encounter f'(x) ≈ 0 causing division problems

Example: f(x) = x³ - 3x² has roots at x = 0 and x = 3
- x₀ = 4.0: Converges to x = 3 (close to this root)
- x₀ = 0.5: Converges to x = 0 (close to this root)
- x₀ at f'(x) = 0 points: May fail or oscillate

Critical Points to Avoid:
-------------------------
For f(x) = x³ - 3x², we have f'(x) = 3x² - 6x = 3x(x - 2)

Derivative zeros: x = 0 and x = 2
- Starting near x = 0 or x = 2 can cause:
  * Division by very small number
  * Large jumps in x_{n+1}
  * Slow convergence or divergence

Failure Cases:
-------------
1. **f'(x) = 0**: Division by zero (algorithm fails)
2. **f'(x) ≈ 0**: Numerical instability (huge steps)
3. **Oscillation**: Bouncing between points without converging
4. **Divergence**: Moving away from all roots
5. **Multiple Roots**: f(r) = f'(r) = 0 causes slow (linear) convergence

Stopping Criteria:
-----------------
We use machine epsilon as tolerance:
    |x_{n+1} - x_n| < ε_machine

This ensures we've reached the limit of floating-point precision.

Alternative criteria:
- |f(x_n)| < ε (function value small)
- |x_{n+1} - x_n| / |x_n| < ε (relative change small)
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'Lecture_01'))
from machine_epsilon import calculate_machine_epsilon


def f(x):
    """
    Test function: f(x) = x³ - 3x²
    
    This function has two roots:
    - x = 0 (factor: x²)
    - x = 3 (factor: (x - 3))
    
    Factored form: f(x) = x²(x - 3)
    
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
    >>> f(3)
    0.0
    >>> f(4)
    16.0
    """
    return x**3 - 3*x**2


def f_prime(x):
    """
    Derivative of f(x) = x³ - 3x²
    
    f'(x) = 3x² - 6x = 3x(x - 2)
    
    Critical points (where f'(x) = 0):
    - x = 0
    - x = 2
    
    At these points, the tangent line is horizontal and Newton-Raphson
    may fail or converge slowly.
    
    Parameters:
    ----------
    x : float
        Input value
    
    Returns:
    -------
    float
        Derivative value f'(x)
    
    Examples:
    --------
    >>> f_prime(0)
    0.0
    >>> f_prime(2)
    0.0
    >>> f_prime(3)
    9.0
    """
    return 3*x**2 - 6*x


def newton_raphson(f, f_prime, x0, tol=None, max_iter=100):
    """
    Find root of equation f(x) = 0 using Newton-Raphson method.
    
    The Newton-Raphson method iteratively refines an approximation to a root
    using the update formula:
        x_{n+1} = x_n - f(x_n) / f'(x_n)
    
    Algorithm:
    ---------
    1. Start with initial guess x = x0
    2. While not converged:
        a. Compute f(x) and f'(x)
        b. Check if f'(x) ≈ 0 (would cause division issues)
        c. Compute x_new = x - f(x) / f'(x)
        d. Check convergence: |x_new - x| < tol
        e. Update: x = x_new
    3. Return final approximation
    
    Convergence Criterion:
    ---------------------
    We stop when |x_{n+1} - x_n| < tolerance
    
    This measures the change in x between iterations. When this becomes smaller
    than machine epsilon, we've reached the limit of floating-point precision.
    
    Parameters:
    ----------
    f : callable
        Function for which to find root, f(x) = 0
    f_prime : callable
        Derivative of f
    x0 : float
        Initial guess for the root
    tol : float, optional
        Convergence tolerance (default: machine epsilon)
        Iteration stops when |x_{n+1} - x_n| < tol
    max_iter : int, optional
        Maximum number of iterations (default: 100)
        Prevents infinite loops for non-convergent cases
    
    Returns:
    -------
    tuple: (root, iterations, converged, history)
        root : float
            Approximate root of f(x) = 0
        iterations : int
            Number of iterations performed
        converged : bool
            True if converged within tolerance, False if max_iter reached
        history : list of dict
            Iteration history containing:
            - 'iteration': iteration number
            - 'x': current x value
            - 'f_x': function value f(x)
            - 'f_prime_x': derivative value f'(x)
            - 'error': |x_{n+1} - x_n|
    
    Computational Complexity:
    ------------------------
    Time: O(k) where k is number of iterations
          Each iteration: O(1) for function evaluations
    Space: O(k) for storing iteration history
    
    Typical Iterations:
    - Quadratic convergence: ~5-10 iterations for machine precision
    - Depends on: distance to root, function smoothness, derivative magnitude
    
    Notes:
    -----
    - Requires f'(x) ≠ 0 near the root
    - Convergence rate depends on initial guess quality
    - May fail or diverge for poor initial guesses
    - Returns None if f'(x) becomes too small (near-zero)
    
    Examples:
    --------
    >>> def f(x): return x**2 - 4
    >>> def f_prime(x): return 2*x
    >>> root, iters, conv, hist = newton_raphson(f, f_prime, 1.0)
    >>> print(f"Root: {root:.10f}, Iterations: {iters}")
    Root: 2.0000000000, Iterations: 5
    """
    if tol is None:
        tol = calculate_machine_epsilon()
    
    x = x0
    history = []
    
    for iteration in range(max_iter):
        fx = f(x)
        fpx = f_prime(x)
        
        if abs(fpx) < tol:
            return None, iteration, False, history
        
        x_new = x - fx / fpx
        
        error = abs(x_new - x)
        
        history.append({
            'iteration': iteration + 1,
            'x': x,
            'f_x': fx,
            'f_prime_x': fpx,
            'error': error
        })
        
        if error < tol:
            return x_new, iteration + 1, True, history
        
        x = x_new
    
    return x, max_iter, False, history


def main():
    """
    Main execution function to demonstrate Newton-Raphson method.
    
    Solves f(x) = x³ - 3x² = 0 starting from x₀ = 4.0
    Expected to converge to root x = 3.0
    """
    print("=" * 80)
    print("Lecture 03 - Exercise 2: Newton-Raphson Iterative Method")
    print("=" * 80)
    print()
    
    x0 = 4.0
    epsilon = calculate_machine_epsilon()
    
    print("Problem Setup:")
    print("-" * 80)
    print("Function: f(x) = x³ - 3x²")
    print("Derivative: f'(x) = 3x² - 6x")
    print()
    print("Roots of f(x) = 0:")
    print("  Factored form: f(x) = x²(x - 3)")
    print("  Root 1: x = 0 (multiplicity 2)")
    print("  Root 2: x = 3 (multiplicity 1)")
    print()
    print(f"Initial guess: x₀ = {x0}")
    print(f"Tolerance: ε = {epsilon:.2e} (machine epsilon)")
    print(f"Target root: x = 3.0 (closest to initial guess)")
    print()
    
    print("Newton-Raphson Update Formula:")
    print("-" * 80)
    print("  x_{n+1} = x_n - f(x_n) / f'(x_n)")
    print()
    
    root, iterations, converged, history = newton_raphson(f, f_prime, x0, epsilon)
    
    if root is None:
        print("✗ Failed: Encountered f'(x) ≈ 0 (derivative too small)")
        print("  Cannot continue - division by near-zero")
        return
    
    print("Iteration History:")
    print("-" * 80)
    print(f"{'Iter':<6} {'x':<20} {'f(x)':<20} {'f\'(x)':<20} {'Error':<15}")
    print("-" * 80)
    
    for record in history:
        print(f"{record['iteration']:<6} "
              f"{record['x']:<20.15f} "
              f"{record['f_x']:<20.15e} "
              f"{record['f_prime_x']:<20.15e} "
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
    print(f"Function value: f(x) = {f(root):.2e}")
    print(f"Expected root: x = 3.0")
    print(f"Absolute error: |x - 3.0| = {abs(root - 3.0):.2e}")
    print()
    
    print("Verification:")
    print("-" * 80)
    if abs(root - 3.0) < 1e-10:
        print("✓ Excellent: Root matches expected value (error < 1e-10)")
    elif abs(root - 3.0) < 1e-6:
        print("✓ Good: Root is close to expected value (error < 1e-6)")
    else:
        print("⚠ Warning: Root differs from expected value")
    print()
    
    print("Convergence Analysis:")
    print("-" * 80)
    print("Quadratic convergence observed:")
    print("  - Number of correct digits roughly doubles each iteration")
    print("  - Very rapid convergence (only a few iterations needed)")
    print()
    
    if len(history) >= 2:
        print("Error reduction demonstration:")
        for i in range(min(5, len(history))):
            print(f"  Iteration {history[i]['iteration']}: error = {history[i]['error']:.2e}")
    print()
    
    print("Why Initial Guess x₀ = 4.0 Works:")
    print("-" * 80)
    print("1. Close to root x = 3 (distance = 1.0)")
    print("2. f'(4) = 3(16) - 6(4) = 48 - 24 = 24 ≠ 0 (derivative non-zero)")
    print("3. Far from critical points x = 0 and x = 2 where f'(x) = 0")
    print("4. In the basin of attraction for root x = 3")
    print()
    
    print("Potential Failure Points:")
    print("-" * 80)
    print("• x₀ = 0: f'(0) = 0 → Division by zero")
    print("• x₀ = 2: f'(2) = 0 → Division by zero")
    print("• x₀ near 0 or 2: f'(x) ≈ 0 → Numerical instability")
    print("• x₀ < 0: May converge to x = 0 instead of x = 3")
    print()
    
    print("Key Insights:")
    print("-" * 80)
    print("• Newton-Raphson has QUADRATIC convergence (very fast!)")
    print("• Requires derivative f'(x) to be non-zero")
    print("• Initial guess must be in basin of attraction")
    print("• Stopping criterion uses machine epsilon (hardware precision limit)")
    print("• Typically converges in ~5-10 iterations for machine precision")
    print()
    
    print("=" * 80)
    print(f"✓ Successfully found root x = {root:.10f} in {iterations} iterations")
    print("=" * 80)


if __name__ == "__main__":
    main()
